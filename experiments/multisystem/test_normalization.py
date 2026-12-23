"""Fixed training coordinates and equilibrium branches of the new Lorenz sweep."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bifurcations import peaks
from systems import normalize_observations, simulate


class NormalizationTest(unittest.TestCase):
    def test_fixed_statistics_ignore_future_and_context_distribution(self):
        values = np.arange(60, dtype=np.float32).reshape(20, 3)
        system = {"state_normalization": {"mean": [2., 3., 4.], "std": [3., 4., 5.]}}
        result, mean, std = normalize_observations(values, system, context_steps=5)
        np.testing.assert_array_equal(result, ((values-mean)/std).astype(np.float32))
        changed = values.copy()
        changed[5:] += 1e5
        _, second_mean, second_std = normalize_observations(changed, system, context_steps=5)
        np.testing.assert_array_equal(mean, second_mean)
        np.testing.assert_array_equal(std, second_std)
        with self.assertRaises(ValueError):
            normalize_observations(values, {"state_normalization": {"mean": [0.]*3, "std": [0.]*3}})

    def test_stationary_and_oscillatory_bifurcation_points(self):
        np.testing.assert_array_equal(peaks(np.full(100, 4.)), [4.])
        np.testing.assert_array_equal(peaks([0., 1., 0., 2., 0.]), [1., 2.])
        self.assertEqual(len(peaks(np.arange(20))), 0)
        definition = {"rhs_key": "lorenz", "params": {"sigma": 10., "beta": 8/3},
                      "init_center": [1., 1., 1.], "init_scale": [.2]*3}
        values, _ = simulate(definition, 10., 1000, .01, np.random.default_rng(8), burn_in=5000)
        self.assertEqual(len(peaks(values[:, 2])), 1)
        self.assertAlmostEqual(float(peaks(values[:, 2])[0]), 9., places=4)


if __name__ == "__main__":
    unittest.main()
