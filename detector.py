"""PhishGuard inference: URL-only ML + deterministic indicators + optional feed matches.

The scanner never fetches or resolves submitted URLs. Threat-intelligence feeds
are downloaded separately by the operator and queried locally at scan time.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from collections import Counter

import joblib
import numpy as np
from sklearn.utils import murmurhash3_32

from feature_engineering import (
    FEATURE_NAMES, PHISHING_KEYWORDS, _hostname, _is_ipv4,
    extract_features, validate_url_input,
)
from threat_intel import lookup_exact_url, get_feed_status

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "model.joblib"
MODEL_HASH_PATH = BASE_DIR / "model.sha256"
CONFIG_PATH = BASE_DIR / "rule_config.json"


def load_rule_config() -> dict:
    try:
        cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read rule configuration: {exc}") from exc
    cfg.setdefault("brand_keywords", [])
    cfg.setdefault("phishing_keywords", list(PHISHING_KEYWORDS))
    cfg.setdefault("high_risk_tlds", [".xyz", ".top", ".click", ".work"])
    # A static allowlist never bypasses model analysis or certifies a URL safe.
    return cfg


def _stage1(raw_url: str, features: dict, host: str, cfg: dict) -> list[str]:
    """Collect indicators for review; do not force a model verdict."""
    hits: list[str] = []
    if _is_ipv4(host):
        hits.append("The hostname is an IPv4 address rather than a conventional domain name.")
    if features["has_at"]:
        hits.append("The URL contains '@', which can visually obscure the destination host.")
    brand_terms = [str(x).strip().lower() for x in cfg.get("brand_keywords", []) if str(x).strip()]
    phishing_terms = [str(x).strip().lower() for x in cfg.get("phishing_keywords", []) if str(x).strip()]
    brand_hit = next((term for term in brand_terms if term in host.lower()), None)
    phish_hit = next((term for term in phishing_terms if term in raw_url.lower()), None)
    if brand_hit and phish_hit:
        hits.append(f"Brand-like term '{brand_hit}' and phishing-related term '{phish_hit}' occur together.")
    if features["OI"] >= 0.60:
        hits.append(f"Obfuscation Index is elevated ({features['OI']:.2f}; screening threshold 0.60).")
    tld_hit = next((str(tld).lower() for tld in cfg.get("high_risk_tlds", [])
                    if host.lower().endswith(str(tld).lower())), None)
    if tld_hit and phish_hit:
        hits.append(f"Configured high-risk TLD '{tld_hit}' appears with a phishing-related term.")
    if features.get("has_punycode", 0):
        hits.append("The hostname contains Punycode labels; inspect the internationalized domain carefully.")
    if features.get("has_non_ascii_host", 0):
        hits.append("The submitted hostname contains non-ASCII characters; check for IDN lookalikes.")
    return hits


def _risk_level(score: float) -> str:
    if score >= 75:
        return "HIGH MODEL SIGNAL — VERIFY"
    if score >= 50:
        return "ELEVATED MODEL SIGNAL — VERIFY"
    if score >= 25:
        return "GUARDED — VERIFY DESTINATION"
    return "LOW MODEL SIGNAL — NOT A SAFETY CERTIFICATE"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model_bundle() -> dict:
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.joblib is missing. Train the model using train_model.py.")
    if not MODEL_HASH_PATH.exists():
        raise ValueError("model.sha256 is missing; refusing to load an unverified model artifact.")
    expected = MODEL_HASH_PATH.read_text(encoding="utf-8").strip().split()[0]
    actual = _sha256(MODEL_PATH)
    if not expected or actual.lower() != expected.lower():
        raise ValueError("model.joblib SHA-256 check failed. Restore the trusted model and matching checksum.")
    # joblib uses pickle internally: load only artifacts from this trusted project build.
    bundle = joblib.load(MODEL_PATH)  # nosec B301 - trusted bundled artifact; SHA-256 checked immediately above
    if not isinstance(bundle, dict):
        raise ValueError("Model artifact has an invalid structure.")
    if bundle.get("feature_names") != FEATURE_NAMES:
        raise ValueError("URL feature schema does not match the current extractor.")
    if bundle.get("model_type") != "hashed_char_ngram_sgd":
        raise ValueError("Unsupported model type in model bundle.")
    if not hasattr(bundle.get("model"), "predict_proba") or bundle.get("vectorizer") is None:
        raise ValueError("The model bundle is missing its character vectorizer or classifier.")
    vectorizer = bundle["vectorizer"]
    model = bundle["model"]
    if not hasattr(vectorizer, "transform") or getattr(vectorizer, "analyzer", None) != "char":
        raise ValueError("The model vectorizer is invalid or is not character-based.")
    if tuple(getattr(vectorizer, "ngram_range", ())) != (3, 4):
        raise ValueError("The model vectorizer n-gram range does not match this application.")
    if not np.array_equal(np.asarray(getattr(model, "classes_", [])), np.asarray([0, 1])):
        raise ValueError("The classifier label order is not benign=0, phishing=1.")
    if np.asarray(getattr(model, "coef_", [])).shape != (1, int(vectorizer.n_features)):
        raise ValueError("Classifier coefficient dimensions do not match the vectorizer.")
    if not (0.0 < float(bundle.get("threshold", 0.0)) < 1.0):
        raise ValueError("The saved decision threshold is invalid.")
    return bundle


def _char_ngram_contributions(vectorizer, model, raw_url: str, limit: int = 10) -> list[dict]:
    """Return local linear contributions grouped by visible URL character n-grams.

    The vectorizer uses feature hashing, so unrelated n-grams can collide in a
    bucket. We allocate each bucket's exact coefficient contribution among the
    visible n-grams according to their occurrence counts. This is an additive
    decomposition of the linear margin, not causal proof.
    """
    analyzer = vectorizer.build_analyzer()
    ngrams = analyzer(raw_url)
    if not ngrams:
        return []
    gram_counts: Counter[tuple[int, str]] = Counter(
        (abs(murmurhash3_32(gram, seed=0)) % int(vectorizer.n_features), gram)
        for gram in ngrams
    )
    bucket_counts: Counter[int] = Counter()
    for (bucket, _gram), count in gram_counts.items():
        bucket_counts[bucket] += count
    norm = math.sqrt(sum(count * count for count in bucket_counts.values())) or 1.0
    coefficients = np.asarray(model.coef_).reshape(-1)
    rows = []
    for (bucket, gram), count in gram_counts.items():
        bucket_contribution = float(coefficients[bucket] * bucket_counts[bucket] / norm)
        contribution = bucket_contribution * (count / bucket_counts[bucket])
        rows.append({
            "feature": f"'{gram}'",
            "value": gram,
            "contribution": float(contribution),
            "direction": "raises phishing model score" if contribution > 0 else "lowers phishing model score",
        })
    rows.sort(key=lambda row: abs(row["contribution"]), reverse=True)
    return rows[:limit]


def _dataset_coverage_warnings(url: str, host: str, features: dict, bundle: dict) -> list[str]:
    bias = bundle.get("training_metadata", {}).get("dataset_bias_diagnostics", {})
    warnings: list[str] = []
    www_stats = bias.get("www_host_urls", {})
    www_rate = www_stats.get("phishing_rate")
    www_count = int(www_stats.get("count", 0) or 0)
    if host.lower().startswith("www.") and www_count >= 100 and isinstance(www_rate, (int, float)) and www_rate >= 0.60:
        warnings.append(
            "Limited reliability for www-prefixed hosts: the training split contains "
            f"{www_count:,} such URLs, of which {www_rate:.1%} are labelled phishing. "
            "This label skew can produce false alarms on ordinary www sites."
        )
    path = features.get("path_depth", 0)
    query_len = features.get("query_length", 0)
    is_homepage_only = float(path) == 0 and float(query_len) == 0
    root_stats = bias.get("https_root_urls_without_path_or_query", {})
    root_count = int(root_stats.get("count", 0) or 0)
    root_benign = int(root_stats.get("benign_count", 0) or 0)
    if is_homepage_only:
        warnings.append(
            "Homepage-only URL: there is little path/query evidence. The supplied dataset does not "
            "adequately represent legitimate homepage URLs."
        )
    if is_homepage_only and features.get("has_https", 0) == 1 and root_count >= 50 and root_benign == 0:
        warnings.append(
            f"The training split contains {root_count:,} HTTPS homepage-only URLs and zero benign examples. "
            "The model score for this URL pattern is unsupported."
        )
    return warnings


def scan_url(raw_url: str, bundle: dict | None = None, decision_policy: str = "balanced") -> dict:
    ok, error, host = validate_url_input(raw_url)
    if not ok:
        return {"valid": False, "error": error}
    url = raw_url.strip()
    features = extract_features(url)
    stage1_hits = _stage1(url, features, host, load_rule_config())
    bundle = bundle or load_model_bundle()
    policy_thresholds = bundle.get("thresholds", {})
    if decision_policy not in {"balanced", "high_precision", "high_recall"}:
        return {"valid": False, "error": "Unknown detection policy."}
    threshold = policy_thresholds.get(decision_policy, bundle.get("threshold", 0.5))
    if threshold is None:
        return {"valid": False, "error": f"The {decision_policy} operating point was not available during validation."}
    threshold = float(threshold)
    vector = bundle["vectorizer"].transform([url])
    model = bundle["model"]
    model_score = float(model.predict_proba(vector)[0, 1])
    predicted_phishing = model_score >= threshold

    confidence_warnings = _dataset_coverage_warnings(url, host, features, bundle)
    feed_match = lookup_exact_url(url)
    feed_status = get_feed_status()

    if feed_match:
        if feed_match.get("stale"):
            classification = "PREVIOUSLY LISTED PHISHING URL — VERIFY CURRENT STATUS"
            recommendation = (
                "This exact URL appears in a locally cached phishing feed, but the feed is stale. "
                "Treat it as high risk and verify with a current trusted source; do not enter credentials."
            )
        else:
            classification = "KNOWN PHISHING FEED MATCH — DO NOT OPEN"
            recommendation = (
                "This exact URL matches a locally cached phishing-intelligence feed. Do not open it or "
                "enter credentials, OTPs, payment details or personal information."
            )
    elif confidence_warnings:
        classification = "INCONCLUSIVE — MANUAL VERIFICATION REQUIRED"
        recommendation = (
            "The model score is unreliable for this URL pattern because the training data has a documented "
            "coverage or label-distribution problem. Do not treat this result as confirmed phishing or as safe. "
            "Verify the registrable domain through an independent trusted security source."
        )
    elif predicted_phishing and decision_policy == "high_recall":
        classification = "SCREENING ALERT — REVIEW REQUIRED"
        recommendation = (
            "The recall-focused policy is designed to catch more possible phishing URLs and therefore creates "
            "more false alarms. Review the URL carefully before interacting."
        )
    elif predicted_phishing and decision_policy == "high_precision":
        classification = "PHISHING MODEL SIGNAL — VERIFY"
        recommendation = (
            "The precision-oriented threshold was selected on validation data, but precision may change on new "
            "domains. Treat this as a model signal, not proof. Independently verify before interacting."
        )
    elif predicted_phishing:
        classification = "PHISHING-LIKE MODEL SIGNAL — VERIFY"
        recommendation = (
            "The model detected character patterns associated with phishing in its training data. Avoid opening "
            "the link or entering passwords, OTPs, payment details or personal information until independently verified."
        )
    elif stage1_hits:
        classification = "REVIEW RECOMMENDED — SCREENING INDICATORS"
        recommendation = (
            "The model did not cross the selected threshold, but URL indicators need review. This does not prove safety."
        )
    else:
        classification = "NOT FLAGGED BY THE MODEL — NOT A SAFETY CERTIFICATE"
        recommendation = (
            "The model did not flag this URL. This is not proof that the website is safe; verify the domain independently."
        )

    local_explanation = _char_ngram_contributions(bundle["vectorizer"], model, url)
    return {
        "valid": True,
        "stage": "Stage 1 screening evidence + Stage 2 character n-gram ML" if stage1_hits else "Stage 2 character n-gram ML",
        "classification": classification,
        "model_score": round(model_score, 6),
        "model_score_percent": round(model_score * 100.0, 1),
        "score_is_calibrated_probability": False,
        "threshold": threshold,
        "decision_policy": decision_policy,
        "risk_level": "LOW CONFIDENCE — REVIEW REQUIRED" if confidence_warnings else _risk_level(model_score * 100.0),
        "confidence_warnings": confidence_warnings,
        "prediction_reliability": "limited_by_training_data_coverage" if confidence_warnings else "model_signal_only",
        "rule_hits": stage1_hits,
        "threat_feed_match": feed_match,
        "threat_feed_status": feed_status,
        "recommendation": recommendation,
        "host": host,
        "features": features,
        "local_explanation": local_explanation,
        "global_feature_importance": [],
        "model_used": True,
        "model_name": bundle.get("model_name", "PhishGuard character n-gram model"),
    }
