"""Evaluate the frozen model against an independent raw-URL CSV (no retuning).

Example UCI PhiUSIIL labels: 0=phishing, 1=legitimate:
  python external_evaluate.py --data PhiUSIIL.csv --url-column URL --label-column label --positive-label 0 --negative-label 1 --training-data malicious_phish.csv

Example URL-Phish labels: 1=phishing, 0=benign:
  python external_evaluate.py --data Dataset.csv --url-column url --label-column label --positive-label 1 --negative-label 0 --training-data malicious_phish.csv
"""
from __future__ import annotations
import argparse, hashlib, json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, balanced_accuracy_score, classification_report, confusion_matrix, f1_score, matthews_corrcoef, precision_score, recall_score, roc_auc_score
from feature_engineering import registrable_domain_for_url


def load_external(path, url_col, label_col, pos_label, neg_label):
    df = pd.read_csv(path, usecols=[url_col, label_col])
    df = df.dropna(subset=[url_col, label_col]).copy()
    df[url_col] = df[url_col].astype(str).str.strip()
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()
    pos, neg = str(pos_label).strip().lower(), str(neg_label).strip().lower()
    df = df[df[url_col] != ""]
    df = df[df[label_col].isin([pos, neg])].copy()
    df["y"] = (df[label_col] == pos).astype(np.int8)
    conflicts = df.groupby(url_col)["y"].nunique()
    ambiguous = set(conflicts[conflicts > 1].index)
    df = df[~df[url_col].isin(ambiguous)].drop_duplicates(url_col).reset_index(drop=True)
    if df.y.nunique() != 2:
        raise ValueError("External data must contain both positive and negative classes after cleaning.")
    return df, len(ambiguous)


def metric(y, p, threshold):
    pred = p >= threshold
    cm = confusion_matrix(y, pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "threshold": float(threshold), "rows": int(len(y)),
        "accuracy": float(accuracy_score(y, pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "specificity": float(tn / max(1, tn + fp)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y, p)),
        "average_precision": float(average_precision_score(y, p)),
        "mcc": float(matthews_corrcoef(y, pred)),
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "class_report": classification_report(y, pred, labels=[0, 1], target_names=["benign", "phishing"], output_dict=True, zero_division=0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--data', required=True)
    ap.add_argument('--url-column', required=True)
    ap.add_argument('--label-column', required=True)
    ap.add_argument('--positive-label', required=True)
    ap.add_argument('--negative-label', required=True)
    ap.add_argument('--training-data', default=None, help='Optional original training CSV to calculate eTLD+1 overlap.')
    ap.add_argument('--output', default='external_evaluation.json')
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    model_path = here / 'model.joblib'
    hash_path = here / 'model.sha256'
    if not model_path.exists() or not hash_path.exists():
        raise FileNotFoundError('model.joblib and model.sha256 are required.')
    expected = hash_path.read_text(encoding='utf-8').strip().split()[0]
    actual = hashlib.sha256(model_path.read_bytes()).hexdigest()
    if expected != actual:
        raise ValueError('Model SHA-256 mismatch; refusing to evaluate an unverified artifact.')
    bundle = joblib.load(model_path)  # nosec B301 - local trusted artifact; SHA-256 checked immediately above
    df, conflicts = load_external(args.data, args.url_column, args.label_column, args.positive_label, args.negative_label)
    urls = df[args.url_column].astype(str).to_numpy()
    y = df.y.to_numpy(np.int8)
    vectorizer = bundle['vectorizer']; model = bundle['model']
    # Bound memory for large independent datasets.
    scores = np.empty(len(urls), dtype=np.float32)
    batch = 10_000
    for start in range(0, len(urls), batch):
        stop = min(len(urls), start + batch)
        scores[start:stop] = model.predict_proba(vectorizer.transform(urls[start:stop].tolist()))[:, 1]
    th = float(bundle['threshold'])
    result = {
        'source_file': Path(args.data).name,
        'labels': {'positive_phishing': args.positive_label, 'negative_benign': args.negative_label},
        'clean_rows': len(df), 'ambiguous_url_strings_removed': conflicts,
        'positive_count': int((y == 1).sum()), 'negative_count': int((y == 0).sum()),
        'model_sha256': hashlib.sha256((here / 'model.joblib').read_bytes()).hexdigest(),
        'threshold': th,
        'all_external_urls': metric(y, scores, th),
        'domain_overlap': None,
        'non_overlapping_domains_only': None,
        'warning': 'External data may differ in time period, collection method and label definition. This script does not tune model or threshold on external labels.',
    }
    if args.training_data:
        train = pd.read_csv(args.training_data, usecols=['url', 'type']).dropna()
        train = train[train.type.astype(str).str.lower().isin(['benign', 'phishing'])]
        train_domains = {registrable_domain_for_url(str(u)) for u in train.url.astype(str)}
        ext_domains = np.asarray([registrable_domain_for_url(u) for u in urls], dtype=object)
        mask = np.asarray([d not in train_domains for d in ext_domains], dtype=bool)
        overlap_domains = len(set(ext_domains) & train_domains)
        result['domain_overlap'] = {
            'unique_external_domains': int(len(set(ext_domains))),
            'unique_domains_also_in_training_source': int(overlap_domains),
            'rows_on_domains_not_in_training_source': int(mask.sum()),
        }
        if mask.sum() and len(np.unique(y[mask])) == 2:
            result['non_overlapping_domains_only'] = metric(y[mask], scores[mask], th)
        else:
            result['non_overlapping_domains_only'] = {'error': 'Not enough non-overlapping rows with both classes.'}
    Path(args.output).write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k not in ('all_external_urls', 'non_overlapping_domains_only')}, indent=2))
    print('ALL', {k:v for k,v in result['all_external_urls'].items() if k != 'class_report'})
    print('NON_OVERLAP', result['non_overlapping_domains_only'] if isinstance(result['non_overlapping_domains_only'], dict) and 'error' in result['non_overlapping_domains_only'] else ({k:v for k,v in result['non_overlapping_domains_only'].items() if k != 'class_report'} if result['non_overlapping_domains_only'] else None))

if __name__ == '__main__':
    main()
