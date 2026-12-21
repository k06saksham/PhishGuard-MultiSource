# PhishGuard model card

## Model identity

- Estimator: `HashingVectorizer` over URL character 3–4 grams (262,144 hashed dimensions) + `SGDClassifier(loss="log_loss")`.
- Positive class: phishing (`1`); negative class: benign (`0`).
- Default decision threshold: **0.34**, selected by phishing F1 on validation registrable domains only.
- Validation-selected alternate thresholds: precision-oriented `0.32`; recall-oriented `0.345`. These are not guaranteed to retain their validation targets on test or live traffic.
- Model output is uncalibrated. It is not a real-world probability of compromise.
- 27 structural URL fields are shown in the application as diagnostic context; the classifier itself consumes raw URL character n-grams.

## Training data

Two source datasets were combined using raw URL strings only:

1. Kaggle Malicious URLs: binary subset `benign` and `phishing` from `url,type`.
2. UCI PhiUSIIL: raw `URL` and `label` columns only. UCI official mapping is `1=legitimate`, `0=phishing`; mapped to `benign=0`, `phishing=1`. All page-derived and precomputed columns were ignored.

After removing exact URL strings with contradictory labels and deduplicating exact URL strings, the combined corpus contained 757,477 unique URLs: 562,924 benign and 194,553 phishing. Six contradictory URL strings and 520 duplicate rows were removed.

The final grouped split contains 497,750 training URLs, 113,226 validation URLs and 146,501 test URLs. Registrable-domain groups are disjoint: train/validation=0, train/test=0 and validation/test=0.

Source weighting used 90% of total training weight for Kaggle and 10% for UCI, preserving each source's class distribution within its contribution. This choice was selected from validation-only development experiments.

## Held-out test results

Threshold: 0.34. The test partition was not used for model or threshold selection.

| Metric | Result |
|---|---:|
| Accuracy | 93.81% |
| Balanced accuracy | 91.76% |
| Phishing precision | 88.10% |
| Phishing recall | 87.58% |
| Phishing F1 | 87.84% |
| Specificity | 95.94% |
| ROC-AUC | 0.9671 |
| Average precision | 0.9350 |
| MCC | 0.8369 |
| Brier score (uncalibrated scores) | 0.0541 |

Confusion matrix (actual rows benign/phishing; predicted columns benign/phishing):

```text
                 predicted benign   predicted phishing
actual benign          104,656              4,426
actual phishing          4,646             32,773
```

### Source-specific held-out metrics

| Source | Rows | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|
| Kaggle | 100,560 | 92.33% | 77.90% | 80.68% | 79.26% | 0.9546 |
| UCI PhiUSIIL | 45,941 | 97.04% | 98.68% | 94.17% | 96.37% | 0.9797 |

These are domain-disjoint held-out subsets from two source families that both contribute to the model's training corpus. They are not a third-source external evaluation. The source-specific gap demonstrates remaining dataset/collection differences.

## Operating point diagnostics

The validation-selected precision-target and recall-target thresholds achieved their target on validation, but did not guarantee those levels on the test partition. The `evaluation.json` file records test results at the selected alternate thresholds. Use the balanced-F1 operating point by default unless a deployment policy is explicitly evaluated for its real-world cost trade-offs.

## Known limitations

- No per-URL timestamps are available; temporal evaluation cannot be performed from these source files.
- No third-source external evaluation has been performed on this multi-source model.
- Dataset labels and collection processes differ; domain-disjoint evaluation does not eliminate all source bias or label noise.
- URL-only inputs cannot reveal DNS reputation, domain registration age, TLS/certificate reputation, redirects, HTML/DOM, logos or page behavior.
- The classifier is not the research paper's RF+XGBoost+DT stacking model. It is an implementation variant selected for runtime and validation performance.
- The risk score is uncalibrated and must not be interpreted as the probability that a site is malicious or compromised.
- A URL not flagged by the model is not certified safe.

## Intended use

Educational, research and software-engineering demonstration of URL-string phishing screening. Not suitable as a sole security control, browser protection product or production security decision system.

## Dataset citation

Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)*. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545. License: CC BY 4.0.
