"""Tests of the general calculator against the manuscript and analytical limits."""
import csv
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from hydrogen_storage import (
    Ensemble, LoadingData, KB, gas_correction, capacities, M_H2, F,
)

ROOT = Path(__file__).resolve().parents[1]
CH = (298.15, 30.0)
DIS = (373.15, 2.0)
H2 = -6.77279265


class ThermodynamicsTests(unittest.TestCase):
    def test_paper_regression(self):
        """Compare the four materials with the independently calculated results."""
        with (ROOT / "tests/reference_comparison.csv").open() as f:
            for row in csv.DictReader(f):
                mat = row["material"]
                data = LoadingData.from_csv(ROOT / f"examples/{mat}.csv", H2)
                for model, column, entropy in [
                    ("janaf", "Cdel_JANAF_wt_pct", None),
                    ("fixed-entropy", "Cdel_fixed_entropy_wt_pct", -75.44),
                    ("independent-site", "Cdel_independent_wt_pct", None),
                    ("linearized", "Cdel_linearized_same_loading_set_wt_pct", None),
                ]:
                    with self.subTest(material=mat, model=model):
                        ensemble = Ensemble.from_loadings(data, -0.15, model)
                        nch, pc, _ = ensemble.occupation(*CH, entropy)
                        nd, pd, _ = ensemble.occupation(*DIS, entropy)
                        self.assertAlmostEqual(float(pc.sum()), 1.0, places=13)
                        self.assertAlmostEqual(float(pd.sum()), 1.0, places=13)
                        self.assertEqual(ensemble.nmax, int(row["n_scr"]))
                        cap = capacities(nch, nd, float(row["M0_u"]), ensemble.nmax)
                        self.assertAlmostEqual(cap["nominal_wt_pct"], float(row["Cnom_wt_pct"]), places=10)
                        self.assertAlmostEqual(cap["deliverable_wt_pct"], float(row[column]), places=9)
                        if model == "janaf":
                            self.assertAlmostEqual(nch, float(row["N_charge_JANAF"]), places=9)
                            self.assertAlmostEqual(nd, float(row["N_discharge_JANAF"]), places=9)
                            self.assertEqual(ensemble.n.tolist(),
                                             [int(n) for n in row["selected_loadings"].split(";")])
                all_states = Ensemble.from_loadings(data)
                ch, *_ = all_states.occupation(*CH)
                dis, *_ = all_states.occupation(*DIS)
                self.assertAlmostEqual(
                    capacities(ch, dis, float(row["M0_u"]), all_states.nmax)["deliverable_wt_pct"],
                    float(row["Cdel_all_calculated_wt_pct"]), places=9)

    def test_gas_reference(self):
        self.assertAlmostEqual(gas_correction(*CH), -0.22833718742423514, places=12)
        self.assertAlmostEqual(gas_correction(*DIS), -0.39755499255673066, places=12)
        self.assertAlmostEqual(gas_correction(300, 10) - gas_correction(300, 1),
                               KB * 300 * math.log(10), places=13)
        self.assertAlmostEqual(gas_correction(300, 1, "fixed-entropy", -75.44),
                               300 * -75.44 / F, places=13)

    def test_analytical_two_states_and_strong_binding(self):
        t, p = 300., 1.
        mu = gas_correction(t, p)
        n = np.array([0, 1])
        ensemble = Ensemble(n, np.array([0., mu]), np.zeros(2), 1, "janaf")
        mean, probs, _ = ensemble.occupation(t, p)
        np.testing.assert_allclose(probs, [0.5, 0.5])
        self.assertAlmostEqual(mean, 0.5)
        strong = Ensemble(n, np.array([0., -100.]), np.zeros(2), 1, "janaf")
        self.assertEqual(strong.occupation(t, p)[0], 1.0)

    def test_independent_binomial(self):
        for mat in ("T-B2C2", "T-C2Ge2"):
            data = LoadingData.from_csv(ROOT / f"examples/{mat}.csv", H2)
            ens = Ensemble.from_loadings(data, -0.15, "independent-site")
            mean, probs, mu = ens.occupation(*CH)
            eps = ens.energy_eV[-1] / ens.nmax
            q = 1 / (1 + math.exp((eps - mu) / (KB * CH[0])))
            self.assertAlmostEqual(mean, ens.nmax * q, places=12)
            expected = [math.comb(ens.nmax, int(n)) * q ** n * (1 - q) ** (ens.nmax - n)
                        for n in ens.n]
            np.testing.assert_allclose(probs, expected, rtol=1e-11, atol=1e-15)

    def test_no_invented_loadings_and_pressure_monotonicity(self):
        data = LoadingData.from_csv(ROOT / "examples/T-B2N2.csv", H2)
        ens = Ensemble.from_loadings(data, -0.15)
        self.assertEqual(ens.n.tolist(), [0, 1, 4, 8, 11, 12, 13, 14])
        vals = [ens.occupation(298.15, p)[0] for p in np.geomspace(0.1, 100, 50)]
        self.assertTrue(np.all(np.diff(vals) >= -1e-12))

    def test_invalid_inputs(self):
        bad = [
            "n,Etotal_eV\n1,-10\n",
            "n,Etotal_eV\n0,-10\n0,-11\n1,-17\n",
            "n,Etotal_eV\n0,-10\n-1,-17\n",
            "n,Etotal_eV\n0,-10\n1,nan\n",
            "n,Etotal_eV\n0,-10\n1.5,-17\n",
            "number,energy\n0,-10\n1,-17\n",
        ]
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "input.csv"
            for value in bad:
                f.write_text(value)
                with self.subTest(value=value), self.assertRaises(ValueError):
                    LoadingData.from_csv(f, H2)
        for t, p in [(199, 1), (501, 1), (300, 0), (300, -1), (float("nan"), 1)]:
            with self.assertRaises(ValueError):
                gas_correction(t, p)
        with self.assertRaises(ValueError):
            gas_correction(300, 1, "fixed-entropy")

    def test_empty_screen_and_signed_delivery(self):
        data = LoadingData.from_csv(ROOT / "examples/T-B2C2.csv", H2)
        ens = Ensemble.from_loadings(data, -10)
        self.assertEqual(ens.n.tolist(), [0])
        self.assertEqual(ens.occupation(*CH)[0], 0)
        with self.assertRaises(ValueError):
            Ensemble.from_loadings(data, -10, "independent-site")
        cap = capacities(1, 2, 100, 5)
        self.assertAlmostEqual(cap["deliverable_wt_pct"], -100 * M_H2 / (100 + M_H2))


if __name__ == "__main__":
    unittest.main()
