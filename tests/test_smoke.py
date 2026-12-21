"""Fast, offline tests for parsing, domain handling, feeds and inference."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.utils import murmurhash3_32

import threat_intel
import detector
from detector import _char_ngram_contributions, load_model_bundle, scan_url
from domain_utils import registrable_domain, subdomain_depth
from feature_engineering import FEATURE_NAMES, extract_features, validate_url_input
from rate_limiter import ProcessRateLimiter
from update_threat_feeds import _download_bounded, write_snapshot
from train_model import _group_split, _temporal_domain_split
import pandas as pd


class URLParsingTests(unittest.TestCase):
    def test_feature_schema_is_extended_and_finite(self):
        features = extract_features("https://login.example.co.uk/secure?next=%2Faccount&x=1")
        self.assertEqual(list(features), FEATURE_NAMES)
        self.assertEqual(len(features), 27)
        self.assertTrue(all(np.isfinite(value) for value in features.values()))

    def test_public_suffix_aware_domain_depth(self):
        self.assertEqual(registrable_domain("login.shop.example.co.uk"), "example.co.uk")
        self.assertEqual(subdomain_depth("login.shop.example.co.uk"), 2)
        self.assertEqual(subdomain_depth("example.co.uk"), 0)

    def test_javascript_and_data_schemes_rejected(self):
        for value in ("javascript:alert(1)", "data:text/html,hello", "file:///etc/passwd"):
            with self.subTest(value=value):
                self.assertFalse(validate_url_input(value)[0])

    def test_bad_ports_rejected(self):
        self.assertFalse(validate_url_input("https://example.com:99999/")[0])
        self.assertFalse(validate_url_input("https://example.com:abc/")[0])

    def test_backslash_whitespace_and_control_characters_rejected(self):
        for value in ("https:\\evil.example", "https://evil example.com", "https://evil.com/\nabc"):
            with self.subTest(value=value):
                self.assertFalse(validate_url_input(value)[0])

    def test_invalid_host_label_rejected(self):
        self.assertFalse(validate_url_input("https://-evil.example/")[0])

    def test_userinfo_does_not_change_parsed_destination_host(self):
        ok, _, host = validate_url_input("https://trusted.example@evil.example/login")
        self.assertTrue(ok)
        self.assertEqual(host, "evil.example")

    def test_url_length_is_bounded(self):
        self.assertFalse(validate_url_input("https://example.com/" + "a" * 4100)[0])

    def test_ipv6_literal_supported_without_network_access(self):
        ok, _, host = validate_url_input("https://[2001:db8::1]:443/login")
        self.assertTrue(ok)
        self.assertEqual(host, "2001:db8::1")

    def test_punycode_host_supported(self):
        ok, _, host = validate_url_input("https://xn--pple-43d.example/login")
        self.assertTrue(ok)
        self.assertTrue(host.startswith("xn--"))

    def test_unicode_idn_is_normalized_to_punycode(self):
        ok, _, host = validate_url_input("https://пример.рф/login")
        self.assertTrue(ok)
        self.assertTrue(host.startswith("xn--"))


class ThreatFeedTests(unittest.TestCase):
    def test_canonical_exact_url_match_and_no_domain_wide_match(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed_path = Path(tmp) / "threat_feed.json"
            feed_path.write_text(json.dumps({
                "fetched_at": "2099-01-01T00:00:00+00:00",
                "sources": ["test"],
                "entries": {"https://bad.example/login": {"sources": ["test"]}},
            }))
            with patch.object(threat_intel, "FEED_PATH", feed_path):
                self.assertIsNotNone(threat_intel.lookup_exact_url("https://BAD.example/login#fragment"))
                self.assertIsNone(threat_intel.lookup_exact_url("https://bad.example/account"))
                self.assertIsNone(threat_intel.lookup_exact_url("https://sub.bad.example/login"))

    def test_default_port_and_case_normalized(self):
        self.assertEqual(threat_intel.canonical_url("HTTPS://Example.COM:443/login#x"), "https://example.com/login")

    def test_feed_staleness_is_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            feed_path = Path(tmp) / "threat_feed.json"
            feed_path.write_text(json.dumps({"fetched_at": "2000-01-01T00:00:00Z", "entries": {"a": {}}}))
            with patch.object(threat_intel, "FEED_PATH", feed_path):
                self.assertTrue(threat_intel.get_feed_status()["stale"])


class FeedUpdaterTests(unittest.TestCase):
    class _Response:
        def __init__(self, chunks, headers=None, status_error=None):
            self._chunks = chunks
            self.headers = headers or {}
            self.status_error = status_error

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def raise_for_status(self):
            if self.status_error:
                raise self.status_error

        def iter_content(self, chunk_size):
            yield from self._chunks

    class _Session:
        def __init__(self, response):
            self.response = response
            self.kwargs = None

        def get(self, url, **kwargs):
            self.kwargs = kwargs
            return self.response

    def test_download_bounded_accepts_small_feed(self):
        session = self._Session(self._Response([b"abc", b"def"], {"Content-Length": "6"}))
        self.assertEqual(_download_bounded(session, "https://feed.example", max_bytes=10, timeout=(1, 2)), b"abcdef")
        self.assertTrue(session.kwargs["stream"])

    def test_download_bounded_rejects_oversized_declared_content(self):
        session = self._Session(self._Response([], {"Content-Length": "11"}))
        with self.assertRaises(ValueError):
            _download_bounded(session, "https://feed.example", max_bytes=10, timeout=(1, 2))

    def test_download_bounded_rejects_chunked_oversize(self):
        session = self._Session(self._Response([b"12345", b"67890", b"x"]))
        with self.assertRaises(ValueError):
            _download_bounded(session, "https://feed.example", max_bytes=10, timeout=(1, 2))

    def test_empty_feed_snapshot_is_rejected(self):
        with self.assertRaises(ValueError):
            write_snapshot({}, ["test"])


class RateLimitTests(unittest.TestCase):
    def test_process_limiter_blocks_after_limit(self):
        limiter = ProcessRateLimiter(limit=2, window_seconds=60)
        self.assertTrue(limiter.allow("test")[0])
        self.assertTrue(limiter.allow("test")[0])
        allowed, retry = limiter.allow("test")
        self.assertFalse(allowed)
        self.assertGreater(retry, 0)


class SplitTests(unittest.TestCase):
    def test_group_split_has_no_domain_overlap(self):
        groups = np.array([f"domain-{i//2}.com" for i in range(600)], dtype=object)
        y = np.array(([0, 1] * 300), dtype=np.int8)
        tr, va, te, diag = _group_split(y, groups, 7)
        sets = [set(groups[idx]) for idx in (tr, va, te)]
        self.assertFalse(sets[0] & sets[1])
        self.assertFalse(sets[0] & sets[2])
        self.assertFalse(sets[1] & sets[2])
        self.assertEqual(diag["domain_overlap_train_test"], 0)

    def test_temporal_domain_split_rejects_missing_dates(self):
        frame = pd.DataFrame({"url": [f"https://d{i}.com/a" for i in range(10)], "label": [0, 1] * 5, "collected": [None] * 10})
        with self.assertRaises(ValueError):
            _temporal_domain_split(frame, "collected")

    def test_temporal_domain_split_separates_dates_and_domains(self):
        rows = []
        for i in range(90):
            rows.append({"url": f"https://host{i}.com/login", "label": i % 2, "collected": f"2025-{1 + i // 30:02d}-{1 + (i % 28):02d}T00:00:00Z"})
        frame = pd.DataFrame(rows)
        tr, va, te, diag = _temporal_domain_split(frame, "collected")
        self.assertEqual(diag["domain_overlap_train_validation"], 0)
        self.assertEqual(diag["domain_overlap_train_test"], 0)
        self.assertEqual(diag["domain_overlap_validation_test"], 0)
        self.assertLess(pd.to_datetime(frame.iloc[tr].collected).max(), pd.to_datetime(frame.iloc[va].collected).min())
        self.assertLess(pd.to_datetime(frame.iloc[va].collected).max(), pd.to_datetime(frame.iloc[te].collected).min())


class ModelInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bundle = load_model_bundle()

    def test_model_integrity_mismatch_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            model_path = Path(tmp) / "model.joblib"
            hash_path = Path(tmp) / "model.sha256"
            model_path.write_bytes(b"not-a-model")
            hash_path.write_text("0" * 64, encoding="utf-8")
            with patch.object(detector, "MODEL_PATH", model_path), patch.object(detector, "MODEL_HASH_PATH", hash_path):
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    detector.load_model_bundle()

    def test_correct_character_model_bundle(self):
        self.assertEqual(self.bundle.get("model_type"), "hashed_char_ngram_sgd")
        self.assertEqual(self.bundle.get("feature_names"), FEATURE_NAMES)
        self.assertTrue(hasattr(self.bundle["model"], "predict_proba"))
        self.assertEqual(self.bundle["vectorizer"].ngram_range, (3, 4))

    def test_scan_produces_character_ngram_contributions(self):
        result = scan_url("https://secure-login-example.xyz/verify", bundle=self.bundle)
        self.assertTrue(result["valid"])
        self.assertTrue(result["model_used"])
        self.assertTrue(0 <= result["model_score"] <= 1)
        self.assertTrue(result["local_explanation"])
        self.assertIn("contribution", result["local_explanation"][0])

    def test_all_ngram_contributions_sum_to_linear_margin(self):
        from detector import _char_ngram_contributions
        url = "https://secure-login-example.xyz/verify?session=abc123"
        vector = self.bundle["vectorizer"].transform([url])
        margin = float(self.bundle["model"].decision_function(vector)[0])
        intercept = float(self.bundle["model"].intercept_[0])
        explanation = _char_ngram_contributions(self.bundle["vectorizer"], self.bundle["model"], url, limit=10000)
        total = sum(row["contribution"] for row in explanation)
        self.assertAlmostEqual(total, margin - intercept, places=5)

    def test_invalid_scheme_rejected(self):
        self.assertFalse(scan_url("javascript:alert(1)", bundle=self.bundle)["valid"])

    def test_homepage_patterns_marked_inconclusive(self):
        for url in ("https://example.com", "http://example.org", "https://www.google.com"):
            with self.subTest(url=url):
                result = scan_url(url, bundle=self.bundle)
                self.assertTrue(result["valid"])
                self.assertTrue(result["classification"].startswith("INCONCLUSIVE"))
                self.assertFalse(result["score_is_calibrated_probability"])

    def test_www_path_pattern_no_longer_has_legacy_kaggle_skew_warning(self):
        result = scan_url("https://www.google.com/search?q=python", bundle=self.bundle)
        self.assertFalse(any("www-prefixed" in item for item in result["confidence_warnings"]))

    def test_model_signal_is_not_claimed_as_confirmed_phishing(self):
        result = scan_url("https://secure-login-example.xyz/verify", bundle=self.bundle)
        self.assertNotIn("CONFIRMED PHISHING", result["classification"])
        self.assertIn("VERIFY", result["classification"])

    def test_high_recall_policy_is_available(self):
        result = scan_url("https://secure-login-example.xyz/verify", bundle=self.bundle, decision_policy="high_recall")
        self.assertTrue(result["valid"])
        self.assertEqual(result["decision_policy"], "high_recall")
        self.assertEqual(result["threshold"], self.bundle["thresholds"]["high_recall"])
        self.assertGreater(result["threshold"], 0.0)
        self.assertLess(result["threshold"], 1.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
