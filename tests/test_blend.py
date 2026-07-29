import hashlib
import pickle
import unittest
from pathlib import Path

from mib import blend
from mib.blend import DEFAULT_BLEND_PATH, blended_posterior, load_blend


class BlendArtifactLoadTests(unittest.TestCase):
    """Loading must fail loudly on anything except honest absence.

    A cross-version scikit-learn unpickle WARNS rather than errors and still
    returns plausible probabilities. A substituted artifact loads perfectly. Both
    failure modes are invisible in the score, so they have to be turned into
    exceptions at the load site or they ship.
    """

    def test_absent_artifact_returns_none(self):
        self.assertIsNone(load_blend(Path("/nonexistent/blend.pkl")))

    def test_digest_mismatch_refuses_to_deserialise(self):
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        with self.assertRaises(RuntimeError) as caught:
            load_blend(DEFAULT_BLEND_PATH, expected_sha256="00" * 32)
        self.assertIn("refusing to deserialise", str(caught.exception))

    def test_correct_digest_loads(self):
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        digest = hashlib.sha256(DEFAULT_BLEND_PATH.read_bytes()).hexdigest()
        artifact = load_blend(DEFAULT_BLEND_PATH, expected_sha256=digest)
        self.assertIsNotNone(artifact)
        self.assertEqual(artifact["blend_weight"], 0.4)

    def test_sklearn_version_mismatch_raises(self):
        """The quietest possible failure: a model that loads and predicts wrong."""
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        artifact = load_blend(DEFAULT_BLEND_PATH)
        artifact["sklearn_version"] = "0.0.0-not-a-real-version"
        tampered = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        path = tampered / "blend.pkl"
        path.write_bytes(pickle.dumps(artifact, protocol=5))
        with self.assertRaises(RuntimeError) as caught:
            load_blend(path)
        self.assertIn("fitted under", str(caught.exception))

    def test_missing_key_raises(self):
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        artifact = load_blend(DEFAULT_BLEND_PATH)
        del artifact["feature_names"]
        tmp = Path(self.enterContext(__import__("tempfile").TemporaryDirectory()))
        path = tmp / "blend.pkl"
        path.write_bytes(pickle.dumps(artifact, protocol=5))
        with self.assertRaises(RuntimeError):
            load_blend(path)


class BlendedPosteriorTests(unittest.TestCase):
    def test_no_artifact_is_exactly_weight_zero(self):
        """The no-artifact path must be the deterministic posterior, unmodified.

        This is what lets the artifact be absent from the tree without changing
        a single prediction — and it is verified end to end by replaying the
        corpus with and without the file and requiring byte identity.
        """
        posterior = {"APPROVED": 0.2, "DENIED": 0.5, "NEEDS_REVIEW": 0.3}
        self.assertIs(blended_posterior(None, posterior, {}), posterior)

    def test_blend_is_convex_and_normalised(self):
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        artifact = load_blend(DEFAULT_BLEND_PATH)
        posterior = {"APPROVED": 0.2, "DENIED": 0.5, "NEEDS_REVIEW": 0.3}
        out = blended_posterior(artifact, posterior, {})
        self.assertAlmostEqual(sum(out.values()), 1.0, places=9)
        for value in out.values():
            self.assertGreaterEqual(value, 0.0)
            self.assertLessEqual(value, 1.0)


class FeatureTrustBoundaryTests(unittest.TestCase):
    def test_no_identifying_or_quarantined_feature_names(self):
        """A model given a case id, filename, or injected text is a leak.

        `quarantined` and `injection` are permitted as BOOLEAN damage signals —
        "this packet carried hidden text" is legitimate evidence quality. What
        must never appear is the quarantined CONTENT itself, or anything keyed
        to which file this was.
        """
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        names = load_blend(DEFAULT_BLEND_PATH)["feature_names"]
        for banned in ("case_id", "caseid", "filename", "path", "stem", "index"):
            for name in names:
                self.assertNotIn(banned, name.lower(), f"leaky feature: {name}")
        self.assertIn("quarantined", names)
        self.assertIn("injection", names)

    def test_feature_names_are_sorted_and_unique(self):
        """Vector order is positional; an unsorted or duplicated name silently
        misaligns every column between training and inference."""
        if not DEFAULT_BLEND_PATH.exists():
            self.skipTest("artifact not installed")
        names = load_blend(DEFAULT_BLEND_PATH)["feature_names"]
        self.assertEqual(names, sorted(names))
        self.assertEqual(len(names), len(set(names)))


if __name__ == "__main__":
    unittest.main()
