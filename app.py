from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from detector import load_model_bundle, scan_url
from feature_engineering import FEATURE_NAMES
from rate_limiter import ProcessRateLimiter
from threat_intel import get_feed_status

BASE = Path(__file__).resolve().parent
MAX_SCANS_PER_MINUTE = 20  # per-session limit; process limiter below adds a second local guard

st.set_page_config(page_title="PhishGuard | URL Threat Scanner", page_icon="🛡️", layout="wide")
st.markdown("""
<style>
  html, body, [class*="css"] { font-family: system-ui, -apple-system, Segoe UI, sans-serif; }
  .stApp { background: radial-gradient(circle at 12% 0%, #172d48 0%, #0b1220 38%, #080d17 100%); color: #ecf3ff; }
  h1, h2, h3 { font-family: system-ui, sans-serif; }
  .hero { padding: 1.25rem 1.4rem; border: 1px solid #263d5c; border-radius: 18px; background: linear-gradient(120deg, rgba(25,48,76,.92), rgba(14,25,43,.92)); margin-bottom: 1.2rem; }
  .eyebrow { color: #72d4c4; font-size: .78rem; font-weight: 700; letter-spacing: .16em; text-transform: uppercase; }
  .hero h1 { margin: .25rem 0 .2rem; font-size: 2.3rem; color: #f4f8ff; }
  .hero p { color: #b6c5d8; margin: 0; }
  .result { padding: 1rem 1.1rem; border-radius: 15px; border: 1px solid #314760; background: rgba(15,29,47,.9); min-height: 120px; }
  .small-muted { color: #9fb2c9; font-size: .86rem; }
  .stTextInput input { background: #101c2d; color: #eef5ff; border: 1px solid #38516e; }
  .stButton > button { border-radius: 10px; font-weight: 700; min-height: 2.8rem; }
  section[data-testid="stSidebar"] { background: #0c1726; }
  div[data-testid="stExpander"] { border: 1px solid #253a56; border-radius: 12px; }
  footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_bundle():
    return load_model_bundle()


@st.cache_resource(show_spinner=False)
def get_process_limiter():
    return ProcessRateLimiter(limit=120, window_seconds=60)


st.markdown("""
<div class="hero">
  <div class="eyebrow">Pre-interaction cybersecurity</div>
  <h1>🛡️ PhishGuard</h1>
  <p>Multi-source character-level phishing URL screening with local n-gram contributions and transparent screening indicators.</p>
</div>
""", unsafe_allow_html=True)

model_path = BASE / "model.joblib"
if not model_path.exists():
    st.error("The trained model artifact is missing. Run train_model.py and keep model.joblib beside app.py.")
    st.stop()
try:
    bundle = get_bundle()
except Exception:
    st.error("The trusted model artifact could not be loaded or its integrity check failed. Check deployment logs.")
    st.stop()

threshold = float(bundle.get("threshold", 0.5))
meta = bundle.get("training_metadata", {})
status_cols = st.columns(4)
status_cols[0].metric("Detection pipeline", "2 stages")
status_cols[1].metric("URL profile fields", str(len(FEATURE_NAMES)))
status_cols[2].metric("Default threshold", f"{threshold:.3f}")
status_cols[3].metric("Model", "Char 3–4 grams")

# Offline model metrics and protocol. Metrics are not live guarantees.
evaluation_path = BASE / "evaluation.json"
if evaluation_path.exists():
    try:
        evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
        metrics = evaluation.get("metrics", {})
        with st.expander("Offline evaluation — held-out domain test", expanded=False):
            mcols = st.columns(5)
            mcols[0].metric("Accuracy", f"{metrics.get('accuracy', 0) * 100:.2f}%")
            mcols[1].metric("Phishing precision", f"{metrics.get('precision', 0) * 100:.2f}%")
            mcols[2].metric("Phishing recall", f"{metrics.get('recall', 0) * 100:.2f}%")
            mcols[3].metric("Phishing F1", f"{metrics.get('f1', 0) * 100:.2f}%")
            mcols[4].metric("ROC-AUC", f"{metrics.get('roc_auc', 0):.4f}")
            split_diag = evaluation.get("split_diagnostics", evaluation.get("dataset", {}).get("split_diagnostics", {}))
            if split_diag:
                st.caption(
                    "Domain-grouped split · overlap train/validation: "
                    f"{split_diag.get('domain_overlap_train_validation')} · train/test: "
                    f"{split_diag.get('domain_overlap_train_test')} · validation/test: "
                    f"{split_diag.get('domain_overlap_validation_test')}"
                )
            st.caption("These are offline benchmark results on unseen registrable domains across two source families. Both sources contribute to training; this is not a third-source external test. The per-URL score is uncalibrated and must not be read as a probability that a site is compromised.")
            if metrics.get("confusion_matrix"):
                st.caption("Confusion matrix (actual rows: benign, phishing; predicted columns: benign, phishing)")
                st.dataframe(pd.DataFrame(metrics["confusion_matrix"], index=["Actual benign", "Actual phishing"], columns=["Predicted benign", "Predicted phishing"]), use_container_width=True)
            by_source = evaluation.get("metrics_by_source", {})
            if by_source:
                st.markdown("**Held-out metrics by dataset source**")
                source_rows = []
                for source_name, source_metrics in by_source.items():
                    source_rows.append({
                        "Source": source_name,
                        "URLs": source_metrics.get("rows"),
                        "Accuracy": source_metrics.get("accuracy"),
                        "Precision": source_metrics.get("precision"),
                        "Recall": source_metrics.get("recall"),
                        "F1": source_metrics.get("f1"),
                        "ROC-AUC": source_metrics.get("roc_auc"),
                    })
                st.dataframe(pd.DataFrame(source_rows).set_index("Source").style.format({
                    "Accuracy": "{:.1%}", "Precision": "{:.1%}", "Recall": "{:.1%}", "F1": "{:.1%}", "ROC-AUC": "{:.4f}"
                }), use_container_width=True)
                st.caption("Both source families contributed training and validation records; this is a domain-disjoint internal test split, not a third-source external test.")
            operating = evaluation.get("operating_points", {})
            if operating:
                with st.expander("Threshold trade-offs on the same held-out test"):
                    st.caption("Thresholds were chosen using validation domains only. Precision/recall targets selected on validation did not hold on this unseen-domain test.")
                    policy_rows = []
                    for name, point in operating.items():
                        policy_rows.append({"Policy": name, "Threshold": point.get("threshold"), "Precision": point.get("precision"), "Recall": point.get("recall"), "F1": point.get("f1")})
                    st.dataframe(pd.DataFrame(policy_rows), use_container_width=True, hide_index=True)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        st.warning("The offline evaluation report could not be read.")

st.subheader("Scan a URL")
st.caption("The scanner analyses URL text only. It does not open the submitted URL, resolve DNS, or fetch webpage content.")
with st.form("scan_form", clear_on_submit=False):
    url_input = st.text_input("URL or domain", placeholder="https://example.com/login", label_visibility="collapsed")
    decision_policy = st.selectbox(
        "Detection policy",
        options=["balanced", "high_precision", "high_recall"],
        format_func=lambda value: {"balanced": "Balanced (default)", "high_precision": "Validation precision-target policy", "high_recall": "Validation recall-target policy"}[value],
        help="These thresholds target validation-set operating points only. The precision-target and recall-target policies did not maintain their target metrics on the held-out domain test; review the test report before relying on either.",
    )
    scan_clicked = st.form_submit_button("🔍 Analyse URL", type="primary", use_container_width=True)

if "history" not in st.session_state:
    st.session_state.history = []
if "scan_timestamps" not in st.session_state:
    st.session_state.scan_timestamps = []

if scan_clicked:
    now = time.monotonic()
    st.session_state.scan_timestamps = [t for t in st.session_state.scan_timestamps if now - t < 60]
    allowed_process, retry_after = get_process_limiter().allow("global")
    if len(st.session_state.scan_timestamps) >= MAX_SCANS_PER_MINUTE:
        st.error(f"Session scan limit reached ({MAX_SCANS_PER_MINUTE} scans per minute). Wait before scanning again.")
    elif not allowed_process:
        st.error(f"Application process is temporarily rate-limited. Retry in about {retry_after} seconds.")
    else:
        st.session_state.scan_timestamps.append(now)
        with st.spinner("Extracting URL features and running detection..."):
            try:
                scan_result = scan_url(url_input, bundle=bundle, decision_policy=decision_policy)
            except Exception:
                st.error("The scan could not be completed. Check the deployment logs for details.")
                scan_result = None
        if scan_result is not None and not scan_result.get("valid"):
            st.error(scan_result.get("error", "Invalid URL."))
        elif scan_result is not None:
            st.session_state.last_result = scan_result
            st.session_state.history.insert(0, {
                "time": datetime.now().strftime("%H:%M:%S"),
                "host": scan_result.get("host", ""),
                "classification": scan_result.get("classification", ""),
                "model_score": scan_result.get("model_score_percent", None),
                "stage": scan_result.get("stage", ""),
            })
            st.session_state.history = st.session_state.history[:20]

result = st.session_state.get("last_result")
if result:
    st.markdown("### Scan result")
    c1, c2, c3 = st.columns([1.4, 1, 1])
    with c1:
        st.markdown(f'<div class="result"><div class="small-muted">Classification</div><h2>{result["classification"]}</h2><div class="small-muted">{result["stage"]}</div></div>', unsafe_allow_html=True)
    with c2:
        st.markdown(f'<div class="result"><div class="small-muted">Model signal score</div><h2>{result["model_score_percent"]:.1f}/100</h2><div class="small-muted">{result["risk_level"]}</div></div>', unsafe_allow_html=True)
    with c3:
        st.markdown(f'<div class="result"><div class="small-muted">Decision threshold</div><h2>{result["threshold"]:.3f}</h2><div class="small-muted">Uncalibrated model score</div></div>', unsafe_allow_html=True)

    st.info(result["recommendation"])
    if result.get("confidence_warnings"):
        st.error("Dataset coverage warning — this scan is inconclusive")
        for warning in result["confidence_warnings"]:
            st.warning(warning)
    if result.get("rule_hits"):
        st.markdown("**Stage-1 screening evidence**")
        st.caption("These are indicators for review. They do not independently prove phishing or safety.")
        for hit in result["rule_hits"]:
            st.warning(hit)

    local_explanation = result.get("local_explanation", [])
    if local_explanation:
        st.markdown("**Why the model scored this URL this way**")
        st.caption("Character 3–4-gram contributions on the linear model margin. Positive values push toward phishing; negative values push away. Hash collisions can occur, so these are local indicators, not causal proof.")
        exp_df = pd.DataFrame(local_explanation).rename(columns={
            "feature": "Feature", "value": "Observed value",
            "contribution": "Model contribution", "direction": "Direction",
        })
        st.dataframe(exp_df, use_container_width=True, hide_index=True)

    with st.expander("URL structural context profile (not direct classifier inputs)"):
        feature_rows = [{"Feature": name, "Observed value": result["features"][name]} for name in FEATURE_NAMES]
        st.dataframe(pd.DataFrame(feature_rows), use_container_width=True, hide_index=True)

with st.expander("How the detector works"):
    st.markdown("""
    **Stage 1 — deterministic screening evidence:** checks IPv4 hosts, `@`, obfuscation patterns, configured brand/phishing term combinations, configured high-risk TLD combinations, and IDN/Punycode indicators. Rules do not bypass the classifier or certify a URL as safe.

    **Stage 2 — character n-gram classifier:** a HashingVectorizer transforms the raw URL into character 3–4-grams (262,144 hashed dimensions); an SGD logistic-loss classifier estimates a phishing score. The 27 structural fields shown below are diagnostic context and are not direct classifier inputs in this build. This is an implementation variant, not an exact reproduction of the paper's RF + XGBoost + Decision Tree stacking classifier.

    **Dataset-coverage guardrail:** homepage-only URLs and www-prefixed hosts may be marked inconclusive because the supplied static dataset is strongly skewed for those patterns. The raw model score is still shown for transparency, but the app does not present it as a reliable verdict.

    **Model score:** the 0–100 display is the model's uncalibrated output multiplied by 100. It is not a calibrated probability of compromise. A low score does not prove that a website is safe.
    """)

with st.expander("Model, data and limitations"):
    st.write(f"**Model:** {bundle.get('model_name', 'Character n-gram model')}")
    st.write(f"**Diagnostic structural context fields (not classifier inputs):** {len(bundle.get('feature_names', []))}; classifier input is raw URL 3–4-character n-grams hashed to 262,144 dimensions.")
    st.write(f"**Training rows:** {meta.get('training_rows', 'unknown'):,}" if isinstance(meta.get("training_rows"), int) else "**Training rows:** unknown")
    st.write("The task is benign versus phishing. Defacement and malware rows are excluded. Training sources: " + ", ".join(meta.get("source_datasets", [])))
    st.write("The supplied source files have no reliable per-URL timestamps, so temporal evaluation could not be performed. Third-source generalization and live-campaign performance remain unverified. Do not interpret offline scores as protection guarantees.")
    feed = get_feed_status()
    if feed.get("available"):
        st.write(f"**Local exact-URL feed cache:** {feed.get('entries', 0):,} entries; stale: {feed.get('stale')}; age (hours): {feed.get('age_hours')}")
    else:
        st.write("**Local threat feed:** not configured. The scanner works without a feed.")
    st.caption("Feeds are updated manually by the operator. User-submitted URLs are never sent to feed providers or fetched by this application.")
    st.caption("The built-in request limiter is per process. A reverse proxy/WAF or hosted rate-limiting service is required for global multi-instance enforcement.")
    bias = meta.get("dataset_bias_diagnostics", {})
    if bias:
        www = bias.get("www_host_urls", {})
        root = bias.get("https_root_urls_without_path_or_query", {})
        st.warning(
            f"Training-set skew: {www.get('count', 0):,} www-host URLs, "
            f"{www.get('phishing_rate', 0):.1%} labelled phishing; "
            f"{root.get('benign_count', 0)} benign among {root.get('count', 0):,} "
            "HTTPS homepage-only URLs. Runtime scans in these regions are marked inconclusive."
        )

st.subheader("Recent scans")
if st.session_state.history:
    st.dataframe(pd.DataFrame(st.session_state.history), use_container_width=True, hide_index=True)
else:
    st.caption("No scans in this session yet.")

st.markdown(
    "<p class='small-muted'>Research prototype · URL text only · no automatic URL fetching · "
    "session and process-local rate limits are not distributed abuse protection · not a replacement for browser security controls.</p>",
    unsafe_allow_html=True,
)
