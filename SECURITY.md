# Security notes and threat model

PhishGuard is a URL-string screening research prototype. It is not a hardened security gateway.

## Protected assets

- Integrity of the model and feature/explanation code.
- Confidentiality of URLs submitted by users.
- Availability of the Streamlit app.
- Integrity and freshness of the local phishing feed cache.

## Trust boundaries

- User input is untrusted text.
- The model bundle is a trusted deployment artifact; `joblib` is pickle-based and must never be loaded from user uploads or untrusted repositories.
- Threat feeds are fetched only by an operator-run command and stored locally. Scanning does not transmit submitted URLs to providers.
- The app process and host are trusted; this prototype has no distributed rate-limiter or authentication boundary.

## Implemented controls

- URL input length is bounded; control characters, whitespace, backslashes, unsupported schemes, malformed host labels and invalid ports are rejected.
- IDNs are normalized with UTS #46 / STD3 processing; IPv4 and IPv6 are parsed without network access.
- The scanner does not issue HTTP requests, DNS queries, WHOIS queries, TLS connections or redirects to user-supplied URLs. This avoids the common SSRF path where a scanner fetches private/internal destinations.
- Exact URL threat-feed matches are canonicalized locally; a domain-only match is not treated as a URL match.
- Threat feed age is tracked; stale hits are identified as stale.
- SHA-256 is checked before model loading. This protects against accidental artifact mismatch, not a hostile actor who can replace both the model and checksum.
- Session and process-local rate limits are implemented.
- Dataset-bias patterns are surfaced as inconclusive instead of being presented as reliable model verdicts.

## Important residual risks

1. **Model limitations / false results:** A low model score is not proof of safety. A high score is not proof of phishing. The held-out domain benchmark still has significant false positives and false negatives.
2. **Dataset bias:** Homepage-only URLs and `www.` URLs have strong label skew. The app uses a warning/inconclusive guardrail, but more balanced labelled data is necessary.
3. **Feed supply chain:** The feed updater downloads provider data. Run it only on an administrator-controlled machine, review provider terms, store only required exact URL indicators, and protect the cache from modification.
4. **Availability:** The in-memory limiter is per app process. Multiple replicas do not share counters. Put a WAF/reverse proxy/API gateway in front of public deployments.
5. **Privacy:** The app retains recent scan history in the current Streamlit session. Do not add persistent URL logging without a retention and privacy policy. Query strings can contain credentials/tokens; treat submitted URLs as potentially sensitive.
6. **Supply chain:** Pin dependencies, run `pip-audit`, review updates and keep the model/library versions compatible. The CI job is a guardrail, not a guarantee of no vulnerabilities.
7. **Deployment:** HTTPS, secrets management, access control to administration, log retention, backups and rollback must be configured at the hosting layer.

## Safe-use requirements

- Do not add automatic page fetching to the scanner without a separately isolated fetch service with strict egress controls, DNS rebinding defenses, redirect limits, IP range blocks, response-size/time limits and sandboxing.
- Never expose `PHISHTANK_APP_KEY` or other secrets in a repository or UI.
- Do not commit `threat_feed.json`, raw datasets, user URL histories or secrets.
- Do not use a stale feed hit as a live guarantee; do not use model output as a final security decision.
- Treat the local n-gram explanation as model-specific feature evidence. Hash collisions can cause multiple visible n-grams to share a coefficient bucket.

## Reporting

For a suspected vulnerability, preserve a minimal reproduction and report it privately to the project maintainer. Do not upload live malicious URLs to public issue trackers without defanging them.
