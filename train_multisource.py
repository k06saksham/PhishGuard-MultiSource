"""Train PhishGuard on Kaggle Malicious URLs + UCI PhiUSIIL using URL text only.

Example:
  python train_multisource.py --kaggle malicious_phish.csv --phiusiil PhiUSIIL_Phishing_URL_Dataset.csv --output-dir .

Label convention in the output: benign=0, phishing=1.
UCI PhiUSIIL's official convention is label=1 legitimate and label=0 phishing;
this script reverses it. Page-derived/precomputed PhiUSIIL columns are ignored.
"""
from __future__ import annotations
import argparse, hashlib, json, re, time
from pathlib import Path
from urllib.parse import urlsplit

import idna
import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, balanced_accuracy_score,
    brier_score_loss, classification_report, confusion_matrix, f1_score, matthews_corrcoef,
    precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

from domain_utils import registrable_domain
from feature_engineering import FEATURE_NAMES

HOST_PATTERN = re.compile(r"^(?:[A-Za-z][A-Za-z0-9+.-]*://)?(?:[^/?#@]*@)?(\[[^\]]+\]|[^/:?#]+)")
SEED = 3109
SOURCE_MASS = {"kaggle_malicious_urls": 0.90, "uci_phiusiil": 0.10}


def load_sources(kaggle_path: Path, phiusiil_path: Path) -> tuple[pd.DataFrame, dict]:
    kaggle = pd.read_csv(kaggle_path, usecols=["url", "type"])
    kaggle["url"] = kaggle["url"].astype("string").str.strip()
    kaggle["type"] = kaggle["type"].astype("string").str.strip().str.lower()
    kaggle = kaggle.dropna(subset=["url", "type"])
    kaggle = kaggle[kaggle["url"] != ""]
    kaggle = kaggle[kaggle["type"].isin(["benign", "phishing"])].copy()
    kaggle["label"] = (kaggle["type"] == "phishing").astype(np.int8)
    kaggle["source"] = "kaggle_malicious_urls"
    kaggle = kaggle[["url", "label", "source"]]

    phi = pd.read_csv(phiusiil_path, usecols=["URL", "label"])
    phi["URL"] = phi["URL"].astype("string").str.strip()
    phi["label"] = pd.to_numeric(phi["label"], errors="coerce")
    phi = phi.dropna(subset=["URL", "label"])
    phi = phi[(phi["URL"] != "") & phi["label"].isin([0, 1])].copy()
    # Official UCI mapping: 0=phishing, 1=legitimate.
    phi["label"] = (phi["label"] == 0).astype(np.int8)
    phi["source"] = "uci_phiusiil"
    phi = phi.rename(columns={"URL": "url"})[["url", "label", "source"]]

    combined = pd.concat([kaggle, phi], ignore_index=True)
    combined["url"] = combined["url"].astype(str).str.strip()
    combined = combined[combined["url"] != ""].copy()
    conflicts = combined.groupby("url", sort=False)["label"].nunique()
    conflict_urls = set(conflicts[conflicts > 1].index)
    combined = combined[~combined["url"].isin(conflict_urls)].copy()
    duplicates = int(combined["url"].duplicated().sum())
    combined = combined.drop_duplicates("url", keep="first").reset_index(drop=True)
    if combined["label"].nunique() != 2:
        raise ValueError("Both benign and phishing labels must remain after cleaning.")
    metadata = {
        "kaggle_rows_after_binary_filter": int(len(kaggle)),
        "phiusiil_rows_after_label_mapping": int(len(phi)),
        "contradictory_exact_url_strings_removed": int(len(conflict_urls)),
        "duplicate_exact_url_rows_removed": duplicates,
        "unique_combined_urls": int(len(combined)),
        "class_counts": {"benign": int((combined.label == 0).sum()), "phishing": int((combined.label == 1).sum())},
        "source_counts": {k: int(v) for k, v in combined.source.value_counts().to_dict().items()},
    }
    return combined, metadata


def get_registrable_domains(urls: np.ndarray) -> np.ndarray:
    hosts = []
    for raw in urls:
        value = str(raw)
        match = HOST_PATTERN.match(value)
        host = (match.group(1) if match else "").strip().lower().strip("[]")
        if host:
            try:
                host = idna.encode(host, uts46=True, std3_rules=True).decode("ascii").lower().rstrip(".")
            except idna.IDNAError:
                host = host.rstrip(".")
        hosts.append(host)
    hosts_arr = np.asarray(hosts, dtype=object)
    unique_hosts = pd.unique(hosts_arr)
    mapping = {h: registrable_domain(h) for h in unique_hosts}
    groups = np.asarray([mapping[h] for h in hosts_arr], dtype=object)
    for i in np.flatnonzero(groups == ""):
        groups[i] = f"__invalid_row_{i}"
    return groups


def grouped_split(labels: np.ndarray, groups: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    stats = pd.DataFrame({"domain": groups, "label": labels}).groupby("domain", sort=False).label.agg(size="size", phishing="sum")
    domain_ids = stats.index.to_numpy(dtype=object)
    strata = np.where(stats.phishing.to_numpy() == 0, "benign_only",
        np.where(stats.phishing.to_numpy() == stats["size"].to_numpy(), "phishing_only", "mixed"))
    train_domains, temp_domains, _, temp_strata = train_test_split(
        domain_ids, strata, test_size=.36, random_state=SEED, stratify=strata)
    val_domains, test_domains, _, _ = train_test_split(
        temp_domains, temp_strata, test_size=5/9, random_state=SEED+1, stratify=temp_strata)
    assignment = {g: 0 for g in train_domains}
    assignment.update({g: 1 for g in val_domains})
    assignment.update({g: 2 for g in test_domains})
    row_split = np.fromiter((assignment[g] for g in groups), dtype=np.int8, count=len(groups))
    train_idx = np.flatnonzero(row_split == 0)
    val_idx = np.flatnonzero(row_split == 1)
    test_idx = np.flatnonzero(row_split == 2)
    sets = [set(train_domains), set(val_domains), set(test_domains)]
    overlaps = [len(sets[0] & sets[1]), len(sets[0] & sets[2]), len(sets[1] & sets[2])]
    if any(overlaps):
        raise RuntimeError(f"Domain leakage detected: {overlaps}")
    diag = {
        "split_method": "Stratified 64/16/20 split by registrable-domain groups across both sources",
        "split_seed": SEED,
        "train_domain_groups": len(train_domains),
        "validation_domain_groups": len(val_domains),
        "test_domain_groups": len(test_domains),
        "domain_overlap_train_validation": overlaps[0],
        "domain_overlap_train_test": overlaps[1],
        "domain_overlap_validation_test": overlaps[2],
        "train_rows": int(len(train_idx)), "validation_rows": int(len(val_idx)), "test_rows": int(len(test_idx)),
    }
    return train_idx, val_idx, test_idx, (diag, row_split)


def metric_report(y_true: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    predicted = scores >= threshold
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "rows": int(len(y_true)), "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, predicted)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predicted)),
        "precision": float(precision_score(y_true, predicted, zero_division=0)),
        "recall": float(recall_score(y_true, predicted, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "f1": float(f1_score(y_true, predicted, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
        "average_precision": float(average_precision_score(y_true, scores)),
        "mcc": float(matthews_corrcoef(y_true, predicted)),
        "brier_score_uncalibrated": float(brier_score_loss(y_true, scores)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "classification_report": classification_report(y_true, predicted, labels=[0, 1],
            target_names=["benign", "phishing"], output_dict=True, zero_division=0),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kaggle", required=True, type=Path)
    parser.add_argument("--phiusiil", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()

    frame, dataset_meta = load_sources(args.kaggle, args.phiusiil)
    urls = frame.url.to_numpy(dtype=object)
    labels = frame.label.to_numpy(dtype=np.int8)
    sources = frame.source.to_numpy(dtype=object)
    groups = get_registrable_domains(urls)
    train_idx, val_idx, test_idx, split_data = grouped_split(labels, groups)
    split_diag, row_split = split_data

    train_sources = sources[train_idx]
    source_counts = {s: int((train_sources == s).sum()) for s in np.unique(train_sources)}
    source_weights = {s: SOURCE_MASS[s] / n for s, n in source_counts.items()}
    sample_weights = np.asarray([source_weights[s] for s in train_sources], dtype=np.float64)
    sample_weights *= len(train_idx) / sample_weights.sum()

    vectorizer = HashingVectorizer(analyzer="char", ngram_range=(3, 4), n_features=2**18,
        alternate_sign=False, norm="l2", lowercase=True, dtype=np.float32)
    x_train = vectorizer.transform(urls[train_idx].tolist())
    x_val = vectorizer.transform(urls[val_idx].tolist())
    x_test = vectorizer.transform(urls[test_idx].tolist())
    model = SGDClassifier(loss="log_loss", alpha=1e-5, penalty="l2", max_iter=12, tol=1e-3,
        class_weight=None, random_state=SEED, n_jobs=1, average=True)
    model.fit(x_train, labels[train_idx], sample_weight=sample_weights)

    val_scores = model.predict_proba(x_val)[:, 1]
    candidates = []
    for threshold in np.arange(.02, .981, .005):
        pred = val_scores >= threshold
        p = precision_score(labels[val_idx], pred, zero_division=0)
        r = recall_score(labels[val_idx], pred, zero_division=0)
        f = f1_score(labels[val_idx], pred, zero_division=0)
        candidates.append({"threshold": float(threshold), "precision": float(p), "recall": float(r),
                           "f1": float(f), "minimum_precision_recall": float(min(p, r))})
    balanced = max(candidates, key=lambda x: (x["f1"], x["minimum_precision_recall"]))
    high_p = max((x for x in candidates if x["precision"] >= .90), key=lambda x: (x["recall"], x["f1"]), default=None)
    high_r = max((x for x in candidates if x["recall"] >= .90), key=lambda x: (x["precision"], x["f1"]), default=None)

    test_scores = model.predict_proba(x_test)[:, 1]
    overall = metric_report(labels[test_idx], test_scores, balanced["threshold"])
    operating = {"balanced_f1": overall}
    if high_p:
        operating["validation_precision_at_least_90pct"] = metric_report(labels[test_idx], test_scores, high_p["threshold"])
    if high_r:
        operating["validation_recall_at_least_90pct"] = metric_report(labels[test_idx], test_scores, high_r["threshold"])
    per_source = {}
    for source in np.unique(sources[test_idx]):
        mask = sources[test_idx] == source
        per_source[str(source)] = metric_report(labels[test_idx][mask], test_scores[mask], balanced["threshold"])

    # Compute the model's actual training-set URL pattern diagnostics for scanner abstention warnings.
    www_labels, root_labels = [], []
    for raw, lab in zip(urls[train_idx], labels[train_idx]):
        candidate = str(raw) if "://" in str(raw) else "//" + str(raw)
        try:
            parsed = urlsplit(candidate); host = (parsed.hostname or "").lower()
        except Exception:
            continue
        if host.startswith("www."): www_labels.append(int(lab))
        if parsed.scheme.lower() == "https" and parsed.path in ("", "/") and not parsed.query:
            root_labels.append(int(lab))
    def bias_stats(values):
        n = len(values); positive = sum(values)
        return {"count": int(n), "benign_count": int(n-positive), "phishing_count": int(positive),
                "phishing_rate": float(positive/n) if n else None}
    bias = {"www_host_urls": bias_stats(www_labels),
            "https_root_urls_without_path_or_query": bias_stats(root_labels)}

    source_split = {str(src): {name: int(((sources == src) & (row_split == idx)).sum())
        for idx, name in enumerate(["train", "validation", "test"])} for src in np.unique(sources)}
    split_diag["source_row_counts"] = source_split
    metadata = {
        "model_profile": "multi_source_char_ngram_domain_disjoint",
        "training_rows": int(len(train_idx)), "validation_rows": int(len(val_idx)), "test_rows": int(len(test_idx)),
        "source_datasets": ["Kaggle Malicious URLs (benign/phishing subset)", "UCI PhiUSIIL raw URL + label only"],
        "source_label_mapping": {"Kaggle": "type=benign -> 0; type=phishing -> 1", "UCI PhiUSIIL": "label=1 legitimate -> 0; label=0 phishing -> 1"},
        "source_weighting": SOURCE_MASS, "split_diagnostics": split_diag, "dataset_bias_diagnostics": bias,
        "feature_count": len(FEATURE_NAMES), "feature_names": FEATURE_NAMES,
        "model_input": "Raw URL text only; character 3-4 grams hashed into 262,144 dimensions.",
        "vectorizer": {"analyzer": "char", "ngram_range": [3, 4], "n_features": 2**18, "alternate_sign": False, "norm": "l2"},
        "classifier": {"loss": "log_loss", "alpha": 1e-5, "penalty": "l2", "max_iter_requested": 12,
                       "n_iter_actual": int(model.n_iter_), "class_weight": None, "average": True},
        "threshold_policy": "Thresholds selected on validation domains only; held-out test was not used for threshold selection.",
        "temporal_evaluation": "Unavailable: source CSVs do not contain reliable per-URL observation timestamps.",
        "external_evaluation": "A third independent source is still required; both listed sources contribute to model training.",
        "dataset_cleaning": dataset_meta,
        "notes": "Not an exact reproduction of the paper's RF+XGBoost+DT stacking model. 27 URL profile fields are diagnostic only; classifier uses raw URL character n-grams.",
    }
    bundle = {
        "model_type": "hashed_char_ngram_sgd", "model": model, "vectorizer": vectorizer,
        "feature_names": FEATURE_NAMES, "threshold": balanced["threshold"],
        "thresholds": {"balanced": balanced["threshold"], "high_precision": high_p["threshold"] if high_p else None,
                      "high_recall": high_r["threshold"] if high_r else None},
        "threshold_validation_diagnostics": {"balanced_f1": balanced, "high_precision": high_p, "high_recall": high_r},
        "model_name": "Multi-source URL character n-gram SGD (3-4 grams; Kaggle + UCI PhiUSIIL)",
        "dataset_scope": "Raw URL only; UCI page-derived features excluded; phishing=1, benign=0.",
        "probability_calibrated": False, "training_metadata": metadata,
    }
    output = args.output_dir
    model_path = output / "model.joblib"
    joblib.dump(bundle, model_path, compress=2)
    sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
    (output / "model.sha256").write_text(sha + "  model.joblib\n", encoding="utf-8")
    report = {
        "metrics": overall, "operating_points": operating, "metrics_by_source": per_source,
        "validation_selected_thresholds": {"balanced": balanced, "high_precision": high_p, "high_recall": high_r},
        "split_diagnostics": split_diag, "dataset_summary": dataset_meta,
        "model_sha256": sha, "model_name": bundle["model_name"], "probabilities_calibrated": False,
        "evaluation_protocol": "No test-set tuning. Fresh held-out domain split across both data sources; no registrable domain crosses partitions. Thresholds selected on validation only. Not temporal or third-source external validation.",
    }
    (output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (output / "training_report.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps({"model": str(model_path), "sha256": sha, "test_metrics": {k: v for k, v in overall.items() if k != "classification_report"},
                      "test_metrics_by_source": {s: {k: v for k, v in m.items() if k != "classification_report"} for s, m in per_source.items()},
                      "training_seconds": round(time.time()-started, 2)}, indent=2))


if __name__ == "__main__":
    main()
