"""Train the current PhishGuard character-n-gram model.

Default evaluation is registrable-domain disjoint (no eTLD+1 shared across
train/validation/test). An optional date column enables a strict temporal AND
domain-disjoint split; groups straddling the time boundaries are excluded.

Examples:
  python train_model.py --data malicious_phish.csv --output-dir .
  python train_model.py --data dated_urls.csv --date-column collected_at --split-mode temporal_domain

Training never visits submitted URLs. The scanner never fetches submitted URLs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (
    accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix, f1_score,
    matthews_corrcoef, precision_score, recall_score, roc_auc_score,
)

from domain_utils import registrable_domain
from feature_engineering import FEATURE_NAMES, registrable_domain_for_url


def _load_data(paths: list[str], date_column: str | None = None,
               url_column: str = "url", label_column: str = "type",
               positive_label: str = "phishing", negative_label: str = "benign") -> tuple[pd.DataFrame, dict]:
    frames: list[pd.DataFrame] = []
    raw_rows = 0
    for path in paths:
        frame = pd.read_csv(path)
        missing = [c for c in (url_column, label_column) if c not in frame.columns]
        if missing:
            raise ValueError(f"{path} is missing required columns: {missing}")
        if date_column and date_column not in frame.columns:
            raise ValueError(f"--date-column '{date_column}' was not found in {path}.")
        keep = [url_column, label_column] + ([date_column] if date_column else [])
        part = frame[keep].copy()
        part = part.rename(columns={url_column: "url", label_column: "source_label"})
        raw_rows += len(part)
        frames.append(part)
    raw = pd.concat(frames, ignore_index=True)
    raw["url"] = raw["url"].astype("string").str.strip()
    raw["source_label"] = raw["source_label"].astype("string").str.strip().str.lower()
    raw = raw.dropna(subset=["url", "source_label"])
    raw = raw[raw["url"] != ""].copy()
    pos, neg = positive_label.strip().lower(), negative_label.strip().lower()
    raw = raw[raw["source_label"].isin([pos, neg])].copy()
    if raw.empty:
        raise ValueError(f"No rows found for labels {negative_label!r} and {positive_label!r}.")
    raw["label"] = (raw["source_label"] == pos).astype(np.int8)

    # Exact strings with contradictory labels are removed before deduplication.
    conflicts = raw.groupby("url", sort=False)["label"].nunique()
    ambiguous = set(conflicts[conflicts > 1].index.tolist())
    clean = raw[~raw["url"].isin(ambiguous)].copy()
    duplicates = int(clean["url"].duplicated(keep="first").sum())
    clean = clean.drop_duplicates("url", keep="first").reset_index(drop=True)
    counts = {"benign": int((clean.label == 0).sum()), "phishing": int((clean.label == 1).sum())}
    if min(counts.values()) == 0:
        raise ValueError("Both benign and phishing labels must remain after cleaning.")
    meta = {
        "raw_dataset_rows": int(raw_rows),
        "source_files": [Path(p).name for p in paths],
        "url_column": url_column,
        "label_column": label_column,
        "positive_label": positive_label,
        "negative_label": negative_label,
        "binary_rows_before_conflict_handling": int(len(raw)),
        "ambiguous_url_strings_removed": int(len(ambiguous)),
        "duplicate_rows_removed_after_conflict_removal": duplicates,
        "unique_binary_rows": int(len(clean)),
        "class_counts": counts,
    }
    return clean, meta


def _group_split(y: np.ndarray, groups: np.ndarray, random_state: int = 2027):
    """Greedy class-balanced 64/16/20 split with zero registrable-domain overlap."""
    group_frame = pd.DataFrame({"group": groups, "label": y})
    stats = group_frame.groupby("group", sort=False)["label"].agg(size="size", phishing="sum")
    counts = np.column_stack([
        stats["size"].to_numpy(dtype=np.float64) - stats["phishing"].to_numpy(dtype=np.float64),
        stats["phishing"].to_numpy(dtype=np.float64),
    ])
    ratios = np.asarray([0.64, 0.16, 0.20], dtype=np.float64)
    totals = counts.sum(axis=0)
    targets = ratios[:, None] * totals[None, :]
    rng = np.random.default_rng(random_state)
    order = np.lexsort((rng.random(len(counts)), -np.max(counts / np.maximum(totals, 1), axis=1)))
    current = np.zeros_like(targets)
    assignment = np.empty(len(counts), dtype=np.int8)
    denominator = np.maximum(targets, 1.0)
    for group_idx in order:
        c = counts[group_idx]
        errors = []
        for split_idx in range(3):
            old = np.square((current[split_idx] - targets[split_idx]) / denominator[split_idx]).sum()
            new = np.square((current[split_idx] + c - targets[split_idx]) / denominator[split_idx]).sum()
            errors.append(new - old)
        chosen = int(np.argmin(errors))
        assignment[group_idx] = chosen
        current[chosen] += c
    group_map = dict(zip(stats.index.to_numpy(), assignment))
    row_split = np.fromiter((group_map[g] for g in groups), dtype=np.int8, count=len(groups))
    indices = [np.flatnonzero(row_split == k) for k in range(3)]
    group_sets = [set(groups[idx]) for idx in indices]
    overlaps = [len(group_sets[0] & group_sets[1]), len(group_sets[0] & group_sets[2]), len(group_sets[1] & group_sets[2])]
    if any(overlaps):
        raise RuntimeError(f"Registrable-domain overlap detected: {overlaps}")
    diag = {
        "split_method": "Greedy class-balanced 64/16/20 split by registrable domain (PSL eTLD+1)",
        "train_domain_groups": len(group_sets[0]), "validation_domain_groups": len(group_sets[1]),
        "test_domain_groups": len(group_sets[2]),
        "domain_overlap_train_validation": overlaps[0],
        "domain_overlap_train_test": overlaps[1],
        "domain_overlap_validation_test": overlaps[2],
        "actual_class_counts_by_split": {
            name: {"benign": int((y[idx] == 0).sum()), "phishing": int((y[idx] == 1).sum())}
            for name, idx in zip(("train", "validation", "test"), indices)
        },
    }
    return (*indices, diag)


def _temporal_domain_split(frame: pd.DataFrame, date_column: str):
    """Strictly chronological split; exclude registrable domains straddling cutoffs."""
    dates = pd.to_datetime(frame[date_column], errors="coerce", utc=True)
    if dates.isna().any():
        raise ValueError(f"{int(dates.isna().sum())} rows have missing/invalid timestamps in {date_column!r}.")
    groups = np.asarray([registrable_domain_for_url(u) for u in frame.url.astype(str)], dtype=object)
    t1, t2 = dates.quantile(0.60), dates.quantile(0.80)
    ranges = pd.DataFrame({"group": groups, "date": dates}).groupby("group").date.agg(["min", "max"])
    train_groups = set(ranges.index[ranges["max"] <= t1])
    val_groups = set(ranges.index[(ranges["min"] > t1) & (ranges["max"] <= t2)])
    test_groups = set(ranges.index[ranges["min"] > t2])
    assigned = train_groups | val_groups | test_groups
    dropped_groups = set(ranges.index) - assigned
    train_idx = np.flatnonzero(np.isin(groups, list(train_groups)))
    val_idx = np.flatnonzero(np.isin(groups, list(val_groups)))
    test_idx = np.flatnonzero(np.isin(groups, list(test_groups)))
    if min(map(len, (train_idx, val_idx, test_idx))) == 0:
        raise ValueError("Temporal-domain split produced an empty partition; inspect date distribution.")
    for name, idx in zip(("train", "validation", "test"), (train_idx, val_idx, test_idx)):
        if len(np.unique(frame.iloc[idx].label.to_numpy())) < 2:
            raise ValueError(f"Temporal-domain {name} partition does not contain both classes after boundary exclusions.")
    overlap = [len(train_groups & val_groups), len(train_groups & test_groups), len(val_groups & test_groups)]
    if any(overlap):
        raise RuntimeError("Domain overlap remains in temporal-domain split.")
    return train_idx, val_idx, test_idx, {
        "split_method": "strict temporal + registrable-domain-disjoint split; boundary-straddling domains excluded",
        "time_cutoff_train_validation": str(t1), "time_cutoff_validation_test": str(t2),
        "train_time_start": str(dates.iloc[train_idx].min()), "train_time_end": str(dates.iloc[train_idx].max()),
        "validation_time_start": str(dates.iloc[val_idx].min()), "validation_time_end": str(dates.iloc[val_idx].max()),
        "test_time_start": str(dates.iloc[test_idx].min()), "test_time_end": str(dates.iloc[test_idx].max()),
        "excluded_straddling_domain_groups": len(dropped_groups),
        "class_counts_by_split": {
            name: {"benign": int((frame.iloc[idx].label == 0).sum()), "phishing": int((frame.iloc[idx].label == 1).sum())}
            for name, idx in zip(("train", "validation", "test"), (train_idx, val_idx, test_idx))
        },
        "domain_overlap_train_validation": 0, "domain_overlap_train_test": 0, "domain_overlap_validation_test": 0,
    }


def _thresholds(y_val: np.ndarray, scores: np.ndarray) -> tuple[dict, dict]:
    rows = []
    for threshold in np.arange(0.05, 0.951, 0.005):
        pred = scores >= threshold
        p = precision_score(y_val, pred, zero_division=0)
        r = recall_score(y_val, pred, zero_division=0)
        f = f1_score(y_val, pred, zero_division=0)
        rows.append({"threshold": float(threshold), "precision": float(p), "recall": float(r), "f1": float(f)})
    best = max(rows, key=lambda x: (x["f1"], min(x["precision"], x["recall"])))
    hp = max((x for x in rows if x["precision"] >= 0.90), key=lambda x: (x["recall"], x["f1"]), default=None)
    hr = max((x for x in rows if x["recall"] >= 0.90), key=lambda x: (x["precision"], x["f1"]), default=None)
    return {
        "balanced": best["threshold"], "high_precision": None if hp is None else hp["threshold"],
        "high_recall": None if hr is None else hr["threshold"],
    }, {"balanced": best, "high_precision": hp, "high_recall": hr}


def _metrics(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    pred = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold), "accuracy": float(accuracy_score(y_true, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "specificity": float(tn / (tn + fp)) if tn + fp else 0.0,
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "pr_auc_average_precision": float(average_precision_score(y_true, scores)),
        "matthews_correlation_coefficient": float(matthews_corrcoef(y_true, pred)),
        "brier_score_uncalibrated": float(brier_score_loss(y_true, scores)),
        "confusion_matrix_labels": ["benign", "phishing"],
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(y_true, pred, labels=[0, 1], target_names=["benign", "phishing"], output_dict=True, zero_division=0),
    }


def _dataset_bias(urls: np.ndarray, y: np.ndarray, indices: np.ndarray) -> dict:
    from urllib.parse import urlsplit
    www_labels, root_labels = [], []
    for idx in indices:
        raw = str(urls[idx])
        candidate = raw if "://" in raw else "//" + raw
        try:
            parsed = urlsplit(candidate)
            host = (parsed.hostname or "").lower()
        except ValueError:
            parsed, host = None, ""
        if host.startswith("www."):
            www_labels.append(int(y[idx]))
        if parsed is not None and parsed.scheme.lower() == "https" and parsed.path in ("", "/") and not parsed.query:
            root_labels.append(int(y[idx]))
    def stats(arr):
        count = len(arr); positive = int(sum(arr))
        return {"count": count, "benign_count": count - positive, "phishing_count": positive,
                "phishing_rate": None if count == 0 else positive / count}
    return {"www_host_urls": stats(www_labels), "https_root_urls_without_path_or_query": stats(root_labels)}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", nargs="+", required=True, help="CSV source(s)")
    parser.add_argument("--output-dir", default=".")
    parser.add_argument("--url-column", default="url")
    parser.add_argument("--label-column", default="type")
    parser.add_argument("--positive-label", default="phishing")
    parser.add_argument("--negative-label", default="benign")
    parser.add_argument("--date-column", default=None)
    parser.add_argument("--split-mode", choices=["domain", "temporal_domain"], default="domain")
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--n-features", type=int, default=2**18)
    args = parser.parse_args()
    if args.split_mode == "temporal_domain" and not args.date_column:
        parser.error("--split-mode temporal_domain requires --date-column.")
    out = Path(args.output_dir).resolve(); out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    frame, meta = _load_data(args.data, args.date_column, args.url_column, args.label_column, args.positive_label, args.negative_label)
    urls = frame.url.astype(str).to_numpy()
    y = frame.label.to_numpy(dtype=np.int8)
    groups = np.asarray([registrable_domain_for_url(u) for u in urls], dtype=object)
    if args.split_mode == "temporal_domain":
        train_idx, val_idx, test_idx, split_diag = _temporal_domain_split(frame, args.date_column)
        split_diag["domain_groups"] = {
            "train": len(set(groups[train_idx])), "validation": len(set(groups[val_idx])), "test": len(set(groups[test_idx]))
        }
    else:
        train_idx, val_idx, test_idx, split_diag = _group_split(y, groups, args.seed)

    vectorizer = HashingVectorizer(
        analyzer="char", ngram_range=(3, 4), n_features=args.n_features,
        alternate_sign=False, norm="l2", lowercase=True, dtype=np.float32,
    )
    print(f"Transforming {len(train_idx):,} training, {len(val_idx):,} validation and {len(test_idx):,} test URLs...", flush=True)
    x_train = vectorizer.transform(urls[train_idx].tolist())
    x_val = vectorizer.transform(urls[val_idx].tolist())
    x_test = vectorizer.transform(urls[test_idx].tolist())
    print("Training character n-gram classifier...", flush=True)
    model = SGDClassifier(
        loss="log_loss", alpha=1e-5, penalty="l2", max_iter=args.epochs, tol=1e-4,
        class_weight={0: 1.0, 1: 2.0}, random_state=args.seed, n_jobs=3, average=True,
    )
    model.fit(x_train, y[train_idx])
    val_scores = model.predict_proba(x_val)[:, 1]
    thresholds, diagnostics = _thresholds(y[val_idx], val_scores)
    test_scores = model.predict_proba(x_test)[:, 1]
    balanced_threshold = thresholds["balanced"]
    result = _metrics(y[test_idx], test_scores, balanced_threshold)
    operating_points = {"balanced": result}
    for name in ("high_precision", "high_recall"):
        if thresholds[name] is not None:
            operating_points[name] = _metrics(y[test_idx], test_scores, thresholds[name])

    bias = _dataset_bias(urls, y, train_idx)
    meta.update({
        "model_profile": f"hashed_char_ngram_sgd_{args.split_mode}_seed{args.seed}",
        "model": "HashingVectorizer character 3-4 grams + SGDClassifier(log_loss)",
        "feature_count": len(FEATURE_NAMES), "feature_names": FEATURE_NAMES,
        "model_input": f"raw URL character n-grams hashed into {args.n_features:,} dimensions",
        "hashing_vectorizer": {"analyzer": "char", "ngram_range": [3, 4], "n_features": args.n_features, "alternate_sign": False, "norm": "l2"},
        "classifier": {"loss": "log_loss", "alpha": 1e-5, "penalty": "l2", "max_iter_requested": args.epochs,
                       "n_iter_actual": int(model.n_iter_), "class_weight": {"0": 1.0, "1": 2.0}, "average": True},
        "training_rows": int(len(train_idx)), "validation_rows": int(len(val_idx)), "test_rows": int(len(test_idx)),
        "split_method": split_diag.get("split_method", args.split_mode), "split_seed": args.seed,
        "split_diagnostics": split_diag, "dataset_bias_diagnostics": bias,
        "temporal_evaluation": "Performed with strict date and domain separation." if args.split_mode == "temporal_domain" else "Unavailable: default source may not contain trustworthy timestamps.",
        "external_evaluation": "Not performed by this script. Use external_evaluate.py with an independent labelled raw-URL dataset.",
        "notes": "This is a character n-gram implementation variant, not the paper's RF+XGBoost+DT stacking model. Hashing avoids vocabulary leakage. Test partition is not used for threshold selection.",
        "python_version": platform.python_version(), "scikit_learn_version": sklearn.__version__,
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    })
    bundle = {
        "model_type": "hashed_char_ngram_sgd", "model": model, "vectorizer": vectorizer,
        "feature_names": FEATURE_NAMES, "threshold": balanced_threshold,
        "thresholds": thresholds, "threshold_validation_diagnostics": diagnostics,
        "model_name": f"Character-level URL n-gram SGD (3–4 grams; {args.n_features:,} hashed features)",
        "dataset_scope": "Binary benign=0 vs phishing=1; other labels excluded",
        "probability_calibrated": False, "training_metadata": meta,
    }
    model_path = out / "model.joblib"
    joblib.dump(bundle, model_path, compress=2)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (out / "model.sha256").write_text(f"{sha}  model.joblib\n", encoding="utf-8")

    evaluation = {
        "metrics": result, "operating_points": operating_points,
        "validation_threshold_diagnostics": diagnostics,
        "validation_thresholds": thresholds,
        "test_rows": int(len(test_idx)),
        "test_class_counts": {"benign": int((y[test_idx] == 0).sum()), "phishing": int((y[test_idx] == 1).sum())},
        "split_diagnostics": split_diag,
        "evaluation_protocol": "Thresholds selected on validation data only. Test evaluated once. Grouped by registrable domain; temporal only when explicitly enabled and timestamps are provided.",
        "model_sha256": sha,
    }
    (out / "evaluation.json").write_text(json.dumps(evaluation, indent=2), encoding="utf-8")
    (out / "training_report.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "classification_report"}, indent=2), flush=True)
    print(f"Model saved: {model_path} ({model_path.stat().st_size:,} bytes); sha256={sha}; elapsed={time.time()-started:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
