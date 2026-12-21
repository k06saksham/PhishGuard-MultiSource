# PhishGuard updated build — 21 December 2026

## Included improvements

- Character-level URL classifier trained and evaluated with a registrable-domain-disjoint train/validation/test protocol.
- Validation-only threshold selection; no test-set tuning.
- Expanded URL parsing and diagnostics for PSL-based domain depth, IPv4/IPv6, IDN/Punycode, ports and malformed input.
- Inconclusive guardrails for known `www.` and homepage label-distribution bias.
- Per-URL hashed character n-gram model contribution display.
- Exact-canonical-URL-only local threat feed integration with freshness checks.
- Bounded feed downloads/decompression and atomic cache replacement; empty updates cannot overwrite a working cache.
- Session and process-local rate limiting; Docker image runs as non-root; Streamlit CORS/XSRF settings enabled.
- External evaluation utility, date + domain-disjoint training mode, model integrity/release checks and GitHub Actions CI.
- 31 local automated tests pass.

## Current measured model results

- Accuracy: 92.09%
- Phishing precision: 75.00%
- Phishing recall: 84.20%
- Phishing F1: 79.33%
- ROC-AUC: 0.9709

These are results on the supplied dataset's held-out domain-disjoint partition. They are not temporal or external-source results and are not a production guarantee.

## Still dependent on additional data or deployment access

- A trustworthy timestamped dataset is needed for temporal evaluation.
- Independently labelled raw-URL data is needed for external validation and potentially additional training.
- Browser UI/Docker runtime and public hosting must be verified in a machine/account with Streamlit/Docker and hosting access.
- A distributed WAF/proxy rate limiter is required for multi-instance public hosting.
- DNS/WHOIS/TLS/page-content reputation is not implemented; automatic URL fetching remains intentionally disabled for safety.

## Reproduction

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
python verify_release.py
```


## Multi-source retraining update

- Added UCI PhiUSIIL as a second training source using raw URL and label only; page-derived fields are excluded.
- Corrected UCI label mapping (0=phishing, 1=legitimate) into the app convention (phishing=1).
- Trained a new character n-gram model with a fresh registrable-domain-disjoint split across both sources.
- Added per-source test metrics to evaluation report and dashboard to expose source-specific differences.
- Current held-out metrics: accuracy 93.81%, precision 88.10%, recall 87.58%, F1 87.84%, ROC-AUC 0.9671.
- These metrics are not a temporal or third-source evaluation; the model remains a research prototype.
