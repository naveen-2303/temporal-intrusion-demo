import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from forecast.experiment import metrics, run
from forecast.prepare import (
    GROUPS,
    KEY,
    TARGET,
    prepare,
    snapshot,
    split,
    synthetic,
    validate,
)

CFG = dict(json.loads(Path("configs/demo.json").read_text()), trees=5)


class TestForecast(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = synthetic(42)
        cls.w = prepare(cls.raw, "B")

    def test_shapes_and_firewall(self):
        self.assertEqual([len(v) for v in GROUPS.values()], [4, 18, 24, 38])
        self.assertEqual([len(x) for x in split(self.w, CFG)], [93, 31, 31])
        self.assertTrue(
            set(GROUPS["combined"]).isdisjoint(
                {
                    TARGET,
                    "Label",
                    "Original Label",
                    "attack_flow_count",
                    "is_attack_window",
                    KEY,
                }
            )
        )
        self.assertEqual(len(set(GROUPS["combined"])), 38)

    def test_graph(self):
        x = pd.DataFrame(
            {
                "Src IP": ["a", "a", "b", "c"],
                "Dst IP": ["b", "b", "a", "c"],
                "Protocol": [1] * 4,
            }
        )
        r = snapshot(x)
        self.assertEqual(
            [
                r["graph_" + k]
                for k in [
                    "edge_count",
                    "node_count",
                    "max_edge_flow_count",
                    "reciprocal_edge_fraction",
                ]
            ],
            [3, 3, 2, 1],
        )
        x = pd.DataFrame(
            {"Src IP": ["a"] * 10, "Dst IP": list(range(10)), "Protocol": [1] * 10}
        )
        self.assertEqual(snapshot(x)["graph_high_out_degree_nodes"], 1)

    def test_midnight_and_gap(self):
        x = self.raw.head(5).copy()
        x.Timestamp = pd.to_datetime(
            [
                "2024-01-01 23:55",
                "2024-01-02 00:00",
                "2024-01-02 00:10",
                "2024-01-02 00:15",
                "2024-01-02 00:20",
            ]
        )
        y = prepare(x, "A")
        self.assertEqual(len(y), 2)
        self.assertEqual(y.delta_graph_edge_count.iloc[0], 0)

    def test_policy_changes_only_target(self):
        a = prepare(self.raw, "A")
        self.assertTrue((a[TARGET] != self.w[TARGET]).any())
        pd.testing.assert_frame_equal(
            a.drop(columns=TARGET), self.w.drop(columns=TARGET)
        )

    def test_future_and_input_order(self):
        x = self.raw.sample(frac=1, random_state=9).copy()
        x.loc[x.Timestamp.dt.day == 5, "Src IP"] = "different"
        pd.testing.assert_frame_equal(prepare(x, "B").iloc[:124], self.w.iloc[:124])

    def test_validation_fails_closed(self):
        for col, value in [
            (KEY, self.w[KEY][1]),
            ("next_window_start", self.w[KEY][0]),
            (TARGET, 2),
            ("flow_count", np.inf),
        ]:
            x = self.w.copy()
            if col == "flow_count":
                x[col] = x[col].astype(float)
            x.loc[0, col] = value
            with self.assertRaises(ValueError):
                validate(x)

    def test_empty_split(self):
        with self.assertRaises(ValueError):
            split(self.w, dict(CFG, validation_end="2024-01-03"))

    def test_test_labels_cannot_change_selection(self):
        x = self.w.copy()
        x.loc[x[KEY].dt.day == 5, TARGET] = 1 - x.loc[x[KEY].dt.day == 5, TARGET]
        a, p = run(self.w, CFG)
        b, q = run(x, CFG)
        self.assertEqual(a["validation"], b["validation"])
        self.assertEqual(a["selected"], b["selected"])
        pd.testing.assert_frame_equal(p.drop(columns=TARGET), q.drop(columns=TARGET))

    def test_positive_baseline(self):
        m = metrics([0, 1, 1], [1, 1, 1], 0.5)
        self.assertEqual((m["balanced_accuracy"], m["mcc"], m["f1"]), (0.5, 0, 0.8))

    def test_cli_from_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self.raw.to_csv(root / "flows.csv", index=False)
            (root / "cfg.json").write_text(json.dumps(dict(CFG, source="flows")))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "forecast",
                    "--config",
                    root / "cfg.json",
                    "--input",
                    root / "flows.csv",
                    "--out",
                    root / "run",
                ],
                check=True,
                capture_output=True,
            )
            self.assertEqual(len(pd.read_csv(root / "run/predictions.csv")), 31)
