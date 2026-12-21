"""Release gate: verify artifact integrity, schema and a few inference invariants."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sklearn, pandas, numpy, joblib, idna

from detector import load_model_bundle, scan_url
from feature_engineering import FEATURE_NAMES

ROOT = Path(__file__).resolve().parent


def main() -> int:
    bundle = load_model_bundle()
    if bundle.get("feature_names") != FEATURE_NAMES:
        raise SystemExit("Feature schema mismatch.")
    evaluation_path = ROOT / "evaluation.json"
    if not evaluation_path.exists():
        raise SystemExit("evaluation.json is missing.")
    evaluation = json.loads(evaluation_path.read_text(encoding="utf-8"))
    expected_hash = evaluation.get("model_sha256")
    actual_hash = hashlib.sha256((ROOT / "model.joblib").read_bytes()).hexdigest()
    if expected_hash and expected_hash != actual_hash:
        raise SystemExit("evaluation.json model SHA-256 does not match model.joblib.")
    if "no test-set tuning" not in evaluation.get("evaluation_protocol", "").lower():
        raise SystemExit("Evaluation protocol is missing the no-test-tuning declaration.")
    if evaluation.get("split_diagnostics", {}).get("domain_overlap_train_test") != 0:
        raise SystemExit("Training and test registrable domains overlap.")
    env_path = ROOT / "environment.json"
    if not env_path.exists():
        raise SystemExit("environment.json is missing.")
    env = json.loads(env_path.read_text(encoding="utf-8"))
    installed = {
        "scikit_learn": sklearn.__version__, "pandas": pandas.__version__,
        "numpy": numpy.__version__, "joblib": joblib.__version__, "idna": idna.__version__,
    }
    for package, expected_version in installed.items():
        if env.get(package) != expected_version:
            raise SystemExit(f"Runtime mismatch for {package}: expected {env.get(package)}, found {expected_version}.")
    invalid = scan_url("javascript:alert(1)", bundle=bundle)
    if invalid.get("valid"):
        raise SystemExit("Unsafe scheme was accepted.")
    valid = scan_url("https://example.com", bundle=bundle)
    if not valid.get("valid") or not valid.get("confidence_warnings"):
        raise SystemExit("Homepage coverage warning is missing.")
    print(f"Release checks passed. model_sha256={actual_hash}; model={bundle.get('model_name')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
