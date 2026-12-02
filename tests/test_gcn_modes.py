import unittest
from pathlib import Path
import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from abide_gcn.model import ConnectomeGCN


class ConnectomeGCNModeTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.nodes = torch.randn(2, 4, 5)
        self.positive = torch.rand(2, 4, 4)
        self.negative = torch.rand(2, 4, 4)
        self.covariates = torch.randn(2, 3)

    def test_signed_is_default(self):
        model = ConnectomeGCN(hidden_dim=8).eval()
        self.assertEqual(model.graph_mode, "signed")

    def test_disabled_channel_does_not_affect_output(self):
        cases = (
            ("none", "positive"),
            ("none", "negative"),
            ("positive_only", "negative"),
            ("negative_only", "positive"),
        )
        for mode, channel in cases:
            with self.subTest(mode=mode, channel=channel):
                model = ConnectomeGCN(hidden_dim=8, graph_mode=mode).eval()
                changed_positive = self.positive + 10
                changed_negative = self.negative + 10
                if channel == "positive":
                    changed_negative = self.negative
                else:
                    changed_positive = self.positive
                expected = model(
                    self.nodes, self.positive, self.negative, self.covariates
                )
                actual = model(
                    self.nodes,
                    changed_positive,
                    changed_negative,
                    self.covariates,
                )
                torch.testing.assert_close(actual, expected)

    def test_invalid_mode_fails_during_construction(self):
        with self.assertRaises(ValueError):
            ConnectomeGCN(graph_mode="unknown")


if __name__ == "__main__":
    unittest.main()
