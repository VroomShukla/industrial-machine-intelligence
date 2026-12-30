import math
import unittest

from machine_intelligence import stats


class StatisticsTests(unittest.TestCase):
    def test_quantile_linear_interpolation(self):
        values = [1.0, 2.0, 3.0, 4.0]
        self.assertEqual(stats.quantile(values, 0.0), 1.0)
        self.assertEqual(stats.quantile(values, 0.25), 1.75)
        self.assertEqual(stats.quantile(values, 0.5), 2.5)
        self.assertEqual(stats.quantile(values, 0.75), 3.25)
        self.assertEqual(stats.quantile(values, 1.0), 4.0)
        self.assertEqual(stats.quantile([7.0], 0.9), 7.0)

    def test_describe_matches_hand_calculation(self):
        result = stats.describe([1.0, 2.0, 3.0, 4.0])
        self.assertEqual(result["n"], 4)
        self.assertEqual(result["mean"], 2.5)
        self.assertAlmostEqual(result["sd"], math.sqrt(5.0 / 3.0))
        self.assertEqual(result["min"], 1.0)
        self.assertEqual(result["max"], 4.0)
        self.assertEqual(result["p25"], 1.75)
        self.assertEqual(result["median"], 2.5)
        self.assertEqual(result["p75"], 3.25)
        self.assertEqual(result["iqr"], 1.5)
        self.assertEqual(stats.describe([5.0])["sd"], 0.0)

    def test_histogram_counts_and_edges(self):
        hist = stats.histogram([0.0, 1.0, 2.0, 3.0, 4.0], bins=2)
        self.assertEqual(len(hist["bin_edges"]), 3)
        self.assertEqual(sum(hist["counts"]), 5)
        self.assertEqual(hist["counts"], [2, 3])
        self.assertEqual(hist["bin_edges"][0], 0.0)
        self.assertEqual(hist["bin_edges"][-1], 4.0)
        equal = stats.histogram([2.0, 2.0, 2.0], bins=4)
        self.assertEqual(sum(equal["counts"]), 3)
        self.assertEqual(max(equal["counts"]), 3)
        self.assertLess(equal["bin_edges"][0], 2.0)
        self.assertGreater(equal["bin_edges"][-1], 2.0)

    def test_pearson_correlation(self):
        self.assertAlmostEqual(stats.pearson([1, 2, 3], [2, 4, 6]), 1.0)
        self.assertAlmostEqual(stats.pearson([1, 2, 3], [6, 4, 2]), -1.0)
        self.assertIsNone(stats.pearson([1, 1, 1], [1, 2, 3]))
        self.assertIsNone(stats.pearson([1.0], [2.0]))

    def test_variance_decomposition(self):
        separated = stats.variance_decomposition([[1.0, 1.0, 1.0], [3.0, 3.0, 3.0]])
        self.assertEqual(separated["eta_squared"], 1.0)
        self.assertEqual(separated["mean_within_group_sd"], 0.0)
        self.assertAlmostEqual(separated["between_group_mean_sd"], math.sqrt(2.0))
        same_mean = stats.variance_decomposition([[1.0, 3.0], [2.0, 2.0]])
        self.assertEqual(same_mean["eta_squared"], 0.0)
        mixed = stats.variance_decomposition([[0.0, 2.0], [4.0, 6.0]])
        # grand mean 3; between SS = 2*(-2)^2 + 2*(2)^2 = 16; total SS = 20; eta^2 = 0.8
        self.assertAlmostEqual(mixed["eta_squared"], 16.0 / 20.0)

    def test_lag1_autocorrelation_does_not_join_sequences(self):
        result = stats.lag1_autocorrelation([[1.0, 2.0, 3.0, 4.0]])
        self.assertAlmostEqual(result["r"], 1.0)
        self.assertEqual(result["adjacent_pairs"], 3)
        split = stats.lag1_autocorrelation([[1.0, 2.0], [10.0, 20.0]])
        self.assertAlmostEqual(split["r"], 1.0)
        self.assertEqual(split["adjacent_pairs"], 2)
        empty = stats.lag1_autocorrelation([[1.0], [2.0]])
        self.assertIsNone(empty["r"])
        self.assertEqual(empty["adjacent_pairs"], 0)


if __name__ == "__main__":
    unittest.main()
