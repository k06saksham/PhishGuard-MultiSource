# PhishGuard — multi-source phishing URL screening prototype

PhishGuard screens the text of a URL before a user opens it. It does **not** visit submitted URLs, resolve DNS, fetch page content, or send user-entered URLs to an external provider.

> **Use limitation:** Research and educational prototype only. It is not a browser protection product and must not be treated as a guarantee that a URL is safe.

## Current model

- `HashingVectorizer` over raw URL character 3–4 grams (262,144 hashed dimensions).
- `SGDClassifier(loss="log_loss")` with source-weighted training.
- Positive class is phishing (`1`); benign is (`0`).
- 27 structural URL fields are computed for diagnostic context and rule evidence; they are **not** direct classifier inputs in this model version.
- UCI PhiUSIIL's precomputed page/website features are deliberately ignored. Only its raw `URL` and `label` columns enter the training pipeline.
- Local character n-gram contribution display is an additive explanation of the linear model margin; feature hashing can cause collisions, so it is not causal proof.

This is an implementation variant, not an exact reproduction of the research paper's Random Forest + XGBoost + Decision Tree stacking model.

## Data sources and label handling

1. **Kaggle Malicious URLs**: retain only `type=benign` and `type=phishing`; `benign -> 0`, `phishing -> 1`. Defacement and malware are outside the current binary task.
2. **UCI PhiUSIIL Phishing URL (Website)**: use only `URL` and `label`. The official UCI mapping is `1=legitimate`, `0=phishing`; it is reversed to `benign=0`, `phishing=1` for the application. The other 54 derived URL/page fields are excluded.
3. Remove exact URL strings that have conflicting labels across sources, then deduplicate identical URL strings.
4. Assign registrable-domain groups across train, validation and test so that a domain cannot cross partitions.

Dataset attribution: Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)*. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545. UCI dataset license: CC BY 4.0; retain attribution when redistributing or adapting the dataset.

## Current evaluation

Fresh domain-disjoint evaluation on the combined two-source corpus. The test partition contains 146,501 URLs and no registrable domains shared with training or validation. Threshold selection used validation data only; the test labels were not used to select thresholds.

| Metric | Combined held-out test |
|---|---:|
| Accuracy | **93.81%** |
| Phishing precision | **88.10%** |
| Phishing recall | **87.58%** |
| Phishing F1 | **87.84%** |
| ROC-AUC | **0.9671** |
| Average precision | **0.9350** |
| Balanced accuracy | 91.76% |
| Specificity | 95.94% |
| MCC | 0.8369 |

Confusion matrix (actual rows = benign, phishing; predicted columns = benign, phishing):

```text
                 predicted benign   predicted phishing
actual benign          104,656              4,426
actual phishing          4,646             32,773
```

### Results by source

| Held-out source subset | Rows | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Kaggle Malicious URLs | 100,560 | 77.90% | 80.68% | 79.26% | 0.9546 |
| UCI PhiUSIIL | 45,941 | 98.68% | 94.17% | 96.37% | 0.9797 |

The two source families both contribute training and validation rows. This is a **combined-source, domain-disjoint internal test**, not a completely untouched third-source test. Source-specific differences remain substantial, especially on the Kaggle subset. Overall metrics must not be used to hide those differences.

The previous Kaggle-only artifact was separately tested on the full PhiUSIIL corpus before retraining and failed to transfer (ROC-AUC approximately 0.127, with almost all rows classified as phishing). That baseline diagnostic is retained as `previous_kaggle_only_phiusiil_failure.json`; it is not the current model's performance.

## Run locally

Python 3.13 and the pinned package versions in `requirements.txt` are recommended.

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The application verifies the SHA-256 of `model.joblib` against `model.sha256` before loading. Keep both files together. `joblib` is pickle-based: load only artifacts from a trusted project build.

## Retrain from both datasets

Download the Kaggle CSV and the UCI PhiUSIIL CSV separately. Do not place them in the public deployment repository.

```bash
python train_multisource.py \
  --kaggle malicious_phish.csv \
  --phiusiil PhiUSIIL_Phishing_URL_Dataset.csv \
  --output-dir .
```

The script uses the Kaggle `url,type` columns and the UCI `URL,label` columns, maps labels to a common phishing-positive convention, removes contradictory exact URL labels, deduplicates exact strings, performs registrable-domain grouped splitting, trains the URL-only character model, selects thresholds on validation domains, and writes `model.joblib`, `model.sha256`, `evaluation.json`, and `training_report.json`.

The supplied datasets do not provide reliable per-URL observation timestamps. Do not invent timestamps or describe this as a temporal evaluation.

## External evaluation

Use a third, independently collected raw-URL dataset for a true external-source evaluation. Do **not** re-run the full PhiUSIIL corpus as an independent external test after using part of it for training. The `external_evaluate.py` tool can evaluate a frozen model on another raw-URL dataset and report domain overlap when the original training CSV is provided.

## Security and known limitations

- The scanner parses and analyses URL text only; it never fetches the destination. This prevents the scanner from acting as an arbitrary URL fetcher, but it also means DNS, TLS, redirect-chain, domain-age, HTML, DOM, logo and visual evidence are unavailable.
- The displayed model score is **uncalibrated**. It is a model signal, not a calibrated probability that a site is compromised.
- Homepage-only URLs are marked inconclusive because URL text alone provides limited evidence. The dataset is still not fully representative of current web traffic.
- The benchmark sources have different collection procedures and label distributions. Domain-disjoint splitting reduces same-domain leakage but does not eliminate source or collection bias.
- No reliable timestamp is available for chronological evaluation. No third-source or live-campaign generalization has been established.
- The 90% precision/recall validation operating points are not guarantees on the held-out test or on real traffic.
- The process-local rate limiter is not a distributed rate limit. A public multi-instance deployment needs a reverse proxy/WAF or hosted shared rate-limiting service.
- The Streamlit UI and cloud deployment must be tested in the target hosting account. A successful local unit-test run is not proof of production readiness.

## Test and release checks

```bash
python -m compileall -q .
python -m unittest discover -s tests -v
python verify_release.py
```

This project remains a research prototype, not a replacement for browser Safe Browsing, endpoint protection or a managed security service.

## Deployment

### Streamlit Community Cloud

1. Push the project directory to GitHub. Do not upload source CSVs, `.env`, secrets or threat-feed caches.
2. Create an app using `app.py` as the entry point and Python 3.13.
3. Confirm `model.joblib`, `model.sha256`, `environment.json` and `public_suffix_list.dat` are included.
4. Test sample URLs and inspect cloud logs after deployment.

### Docker

```bash
docker build -t phishguard:local .
docker run --rm -p 8501:8501 phishguard:local
```

Open `http://localhost:8501`. Place a WAF or reverse proxy in front of public traffic and configure a shared rate limit. The Docker configuration is included, but this build has not been deployed from this environment.
