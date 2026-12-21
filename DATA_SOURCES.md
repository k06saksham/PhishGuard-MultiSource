# Data and threat-intelligence sources

## Training sources in the current model

### Kaggle Malicious URLs Dataset

- Source: https://www.kaggle.com/datasets/sid321axn/malicious-urls-dataset
- Required fields: `url`, `type`.
- Current binary scope: `benign` and `phishing` only. Defacement and malware are excluded.
- Mapping: `benign=0`, `phishing=1`.
- Use the dataset according to Kaggle's dataset terms and retain the source attribution.

### UCI PhiUSIIL Phishing URL (Website)

- Repository: https://archive.ics.uci.edu/dataset/967/phiusil-phishing-url-dataset
- 235,795 source rows. The official repository reports 134,850 legitimate and 100,945 phishing URLs.
- Required fields for this URL-only model: raw `URL` and `label` only.
- Official label mapping: `1=legitimate`, `0=phishing`; PhishGuard reverses this so `benign=0`, `phishing=1`.
- Precomputed page/website features are not used by PhishGuard.
- License: CC BY 4.0. Attribute the source and retain the license when adapting or redistributing the dataset.

Citation: Prasad, A. & Chandra, S. (2024). *PhiUSIIL Phishing URL (Website)*. UCI Machine Learning Repository. https://doi.org/10.1016/j.cose.2023.103545.

## Independent evaluation candidates not yet used for model training

### URL-Phish (Mendeley Data)

- Repository: https://data.mendeley.com/datasets/65z9twcx3r/1
- Described as 111,660 URLs: 100,000 benign and 11,660 phishing.
- Check the exact downloaded version's labels, columns, terms and source overlap before evaluation.

## Live exact-URL feed candidates

### PhishTank

- Developer documentation: https://phishtank.org/developer_info.php
- Provider feed may require an application key. Check the current terms and feed schema before use.
- PhishGuard's updater stores exact canonical URLs, not domain-wide verdicts.

### OpenPhish Community Feed

- Feed information: https://openphish.com/phishing_feeds.html
- Access and update frequency are subject to provider terms. Community access may be restricted to personal/academic/non-commercial use.
- Do not redistribute feed data unless provider terms permit it.

## Evaluation cautions

- Both Kaggle and PhiUSIIL are now training sources. The held-out test remains registrable-domain-disjoint, but it is not a third-source evaluation.
- Do not describe the entire PhiUSIIL dataset as an external test after using part of it for training/validation.
- Different datasets have different collection strategies, label definitions, time windows and class priors.
- The original CSVs do not provide reliable per-URL observation timestamps; do not fabricate timestamps for temporal evaluation.
- Do not tune thresholds on an external test set and report the same set as an unbiased test.
