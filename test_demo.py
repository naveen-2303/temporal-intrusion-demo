import unittest

import pandas as pd
import torch

from features import features
from model import FeatureMLP


def events(edges):
    return pd.DataFrame(edges, columns=["time", "source", "destination"])


class DemoTests(unittest.TestCase):
    def test_unlabeled_input(self):
        data = events([("2020-01-01", "A", "X")])
        pd.testing.assert_frame_equal(features(data), features(data.assign(label=1, _source_day="d")))

    def test_stable_arrival_order(self):
        data = events([("2020-01-02", s, "X") for s in "abcdefghijklmnopqrst"]
                      + [("2020-01-01", "a", "X")])
        out = features(data)
        self.assertEqual(out.src_prior_flows.tolist(), [0, 1] + [0] * 19)
        self.assertEqual(out.seconds_since_prev_dst.iloc[2], 0)

    def test_direction(self):
        data = events([("2020-01-01", "A", "B"), ("2020-01-02", "B", "A"),
                       ("2020-01-03", "A", "B")])
        self.assertEqual(features(data).pair_prior_flows.tolist(), [0, 0, 1])

    def test_invalid_rows_do_not_increment_counts(self):
        data = events([("2020-01-01", None, "X"), ("2020-01-01", "A", None),
                       ("invalid", "A", "X"), ("2020-01-02", "A", "X")])
        pd.testing.assert_frame_equal(features(data), features(data.tail(1)))

    def test_future_invariance(self):
        data = events([("2020-01-02", "A", "X"), ("2020-01-01", "A", "X"),
                       ("2020-01-03", "A", "X")])
        pd.testing.assert_frame_equal(features(data.iloc[:2]), features(data).iloc[:2])

    def test_empty_history(self):
        self.assertEqual(features(events([])).shape, (0, 5))

    def test_singleton_batch(self):
        with torch.no_grad():
            self.assertEqual(FeatureMLP(5).eval()(torch.zeros(1, 5)).shape, (1,))


if __name__ == "__main__":
    unittest.main()
