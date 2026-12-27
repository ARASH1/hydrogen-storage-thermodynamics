#!/usr/bin/env python3
"""Calculate hydrogen uptake and delivery from loading-dependent DFT energies.

Input: CSV with columns n,Etotal_eV, including the hydrogen-free state n=0.
Use a single host composition and a consistent isolated H2 energy.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import gammaln, logsumexp

ROOT = Path(__file__).resolve().parent
KB = 8.617333262145e-5  # eV/K
F = 96485.33212  # J/mol per eV/molecule
M_H2 = 2.01588  # u
BAR_PER_ATM = 1.01325

# Use only the gas thermochemistry from this reference, not material data.
JANAF = json.loads((ROOT / "data/thermochemical_reference.json").read_text())["source_janaf"]
_H = PchipInterpolator(JANAF["T_K"], JANAF["HminusH298_kJ_mol"], extrapolate=False)
_S = PchipInterpolator(JANAF["T_K"], JANAF["S_J_molK"], extrapolate=False)

MODELS = ("janaf", "fixed-entropy", "independent-site", "linearized")


def finite(value, name):
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return value


def positive(value, name):
    value = finite(value, name)
    if value <= 0:
        raise ValueError(f"{name} must be positive")
    return value


def gas_correction(T_K, P_atm, model="janaf", entropy_J_molK=None):
    """Gas chemical-potential correction (eV/H2)."""
    T = positive(T_K, "temperature (K)")
    P = positive(P_atm, "pressure (atm)")
    if model == "fixed-entropy":
        if entropy_J_molK is None:
            raise ValueError("fixed-entropy requires an explicit entropy in J/(mol K)")
        entropy = finite(entropy_J_molK, "adsorption entropy")
        # The fixed-entropy expression uses P° = 1 atm.
        return T * entropy / F + KB * T * math.log(P)
    if model not in ("janaf", "independent-site", "linearized"):
        raise ValueError(f"unknown model: {model}")
    if not JANAF["T_K"][0] <= T <= JANAF["T_K"][-1]:
        raise ValueError("JANAF temperature must lie within the supplied 200–500 K table")
    # JANAF uses a standard pressure of 1 bar; inputs are in atm.
    H_T_minus_H0 = 1000 * (float(_H(T)) + JANAF["H298minusH0_kJ_mol"])
    return (H_T_minus_H0 - T * float(_S(T))) / F + KB * T * (
        math.log(P) + math.log(BAR_PER_ATM)
    )


@dataclass(frozen=True)
class LoadingData:
    n: np.ndarray
    total_eV: np.ndarray
    delta_eV: np.ndarray
    average_eV: np.ndarray

    @classmethod
    def from_csv(cls, path, E_H2_eV):
        E_H2 = finite(E_H2_eV, "isolated H2 energy")
        items = {}
        with Path(path).open(newline="", encoding="utf-8-sig") as stream:
            reader = csv.DictReader(stream)
            if not reader.fieldnames or not {"n", "Etotal_eV"} <= set(reader.fieldnames):
                raise ValueError("CSV must have columns n and Etotal_eV")
            for row in reader:
                try:
                    n = int(row["n"])
                    energy = finite(row["Etotal_eV"], "total energy")
                except (ValueError, TypeError) as exc:
                    raise ValueError(f"invalid CSV row {reader.line_num}: {exc}") from exc
                if n < 0 or n in items:
                    raise ValueError(f"loading n={n} is negative or duplicated")
                items[n] = energy
        if 0 not in items or len(items) < 2:
            raise ValueError("include n=0 and at least one nonzero calculated loading")
        n = np.array(sorted(items), dtype=np.int64)
        total = np.array([items[int(i)] for i in n], dtype=float)
        # Delta E_n = E_n - E_0 - n E_H2.
        delta = np.array([math.fsum((e, -total[0], -int(i) * E_H2))
                          for i, e in zip(n, total)])
        if not np.isfinite(delta).all():
            raise ValueError("nonfinite adsorption energy")
        avg = np.full(n.shape, np.nan)
        avg[1:] = delta[1:] / n[1:]
        return cls(n, total, delta, avg)

    def selection(self, screen_eV=None):
        """Select calculated states by the average adsorption energy."""
        if screen_eV is None:
            return np.ones(len(self.n), dtype=bool)
        threshold = finite(screen_eV, "screening threshold")
        return (self.n == 0) | (self.average_eV <= threshold + 1e-12)


@dataclass(frozen=True)
class Ensemble:
    n: np.ndarray
    energy_eV: np.ndarray
    log_g: np.ndarray
    nmax: int
    model: str

    @classmethod
    def from_loadings(cls, data, screen_eV=None, model="janaf"):
        if model not in MODELS:
            raise ValueError(f"unknown model: {model}")
        keep = data.selection(screen_eV)
        n, dE = data.n[keep], data.delta_eV[keep]
        nmax = int(n[-1])
        if model == "independent-site":
            # Hypothetical independent adsorption positions; binomial multiplicities.
            if nmax == 0:
                raise ValueError("independent-site model requires a nonzero selected loading")
            epsilon = dE[-1] / nmax
            n = np.arange(nmax + 1)
            dE = n * epsilon
            log_g = gammaln(nmax + 1) - gammaln(n + 1) - gammaln(nmax - n + 1)
        elif model == "linearized":
            if nmax == 0:
                raise ValueError("linearized model requires a nonzero selected loading")
            # Same set, g_n=1, but replace the energy curve by its endpoint slope.
            dE = n * (dE[-1] / nmax)
            log_g = np.zeros(len(n))
        else:
            # One representative configuration per observed loading, g_n=1.
            log_g = np.zeros(len(n))
        return cls(n, dE, log_g, nmax, model)

    def occupation(self, T_K, P_atm, entropy_J_molK=None):
        mu = gas_correction(T_K, P_atm, self.model, entropy_J_molK)
        logw = self.log_g - (self.energy_eV - self.n * mu) / (KB * T_K)
        if not np.isfinite(logw).all():
            raise ValueError("nonfinite statistical weight")
        # Subtract the largest log weight to avoid exponential overflow.
        shifted = logw - np.max(logw)
        probabilities = np.exp(shifted - logsumexp(shifted))
        mean = float(np.dot(self.n, probabilities))
        return mean, probabilities, mu


def capacities(N_ch, N_dis, M0_u, nmax):
    """Nominal content and delivery (wt.%), using the hydrogen-loaded mass."""
    M0 = positive(M0_u, "hydrogen-free mass (u)")
    return {
        "nominal_wt_pct": 100 * nmax * M_H2 / (M0 + nmax * M_H2),
        "deliverable_wt_pct": 100 * (N_ch - N_dis) * M_H2 / (M0 + N_ch * M_H2),
    }


def write_csv(path, columns, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def calculate(args):
    M0 = positive(args.mass, "hydrogen-free mass (u)")
    if args.entropy is not None and args.model != "fixed-entropy":
        raise ValueError("--entropy is only used with --model fixed-entropy")
    data = LoadingData.from_csv(args.input, args.h2_energy)
    ensemble = Ensemble.from_loadings(data, args.screen, args.model)
    keep = data.selection(args.screen)
    ch, pc, much = ensemble.occupation(*args.charge, args.entropy)
    dis, pd, mudis = ensemble.occupation(*args.discharge, args.entropy)

    temperatures = None
    pressures = None
    if args.isotherm_temperatures is not None or args.temperature_range is not None:
        if not args.pressure_range:
            raise ValueError("a grid requires --pressure-range MIN MAX POINTS")
        if args.temperature_range:
            lo, hi, count = args.temperature_range
            temperatures = grid(lo, hi, count, "temperature", log=False)
        else:
            temperatures = np.array(sorted(set(
                positive(t, "isotherm temperature") for t in args.isotherm_temperatures)))
        pressures = grid(*args.pressure_range, name="pressure", log=True)
        # Check the temperature range before writing results.
        for t in temperatures:
            gas_correction(t, pressures[0], args.model, args.entropy)
    elif args.pressure_range:
        raise ValueError("--pressure-range requires temperature options for a grid")

    result = {
        "model": args.model,
        "input_file": Path(args.input).name,
        "E_H2_eV": args.h2_energy,
        "M0_u": M0,
        "M_H2_u": M_H2,
        "screen_eV_per_H2": args.screen,
        "entropy_J_molK": args.entropy,
        "selected_calculated_loadings": data.n[keep].tolist(),
        "model_loadings": ensemble.n.tolist(),
        "nmax": ensemble.nmax,
        "charge": {"T_K": args.charge[0], "P_atm": args.charge[1],
                   "mu_eV_per_H2": much, "mean_N": ch},
        "discharge": {"T_K": args.discharge[0], "P_atm": args.discharge[1],
                      "mu_eV_per_H2": mudis, "mean_N": dis},
        "N_delivered": ch - dis,
        **capacities(ch, dis, M0, ensemble.nmax),
    }
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    (output / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    write_csv(output / "adsorption_energies.csv",
              ["n", "Etotal_eV", "DeltaE_eV", "average_Eads_eV_per_H2", "selected"],
              [(int(n), e, de, "" if n == 0 else avg, int(selected))
               for n, e, de, avg, selected in zip(
                   data.n, data.total_eV, data.delta_eV, data.average_eV, keep)])
    write_csv(output / "state_probabilities.csv",
              ["n", "model_energy_eV", "ln_g", "p_charge", "p_discharge"],
              zip(ensemble.n, ensemble.energy_eV, ensemble.log_g, pc, pd))
    if temperatures is not None:
        export_grid(output, ensemble, temperatures, pressures, args.entropy,
                    temperature_map=args.temperature_range is not None)
    return result


def grid(lo, hi, count, name, log):
    lo, hi = positive(lo, name + " minimum"), positive(hi, name + " maximum")
    count = finite(count, name + " grid size")
    if hi <= lo or count != int(count) or not 2 <= count <= 1000:
        raise ValueError(f"{name} grid requires MIN < MAX and 2–1000 integer points")
    return np.geomspace(lo, hi, int(count)) if log else np.linspace(lo, hi, int(count))


def export_grid(output, ensemble, temperatures, pressures, entropy, temperature_map):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    values = np.array([[ensemble.occupation(t, p, entropy)[0] for p in pressures]
                       for t in temperatures])
    write_csv(output / "occupation_grid.csv", ["T_K", "P_atm", "mean_N"],
              ((t, p, values[i, j]) for i, t in enumerate(temperatures)
               for j, p in enumerate(pressures)))
    fig, ax = plt.subplots(figsize=(6.2, 4.4), layout="constrained")
    if temperature_map:
        mesh = ax.pcolormesh(pressures, temperatures, values, shading="auto", cmap="viridis")
        fig.colorbar(mesh, ax=ax, label="Mean H₂ occupation per cell")
        ax.set_ylabel("Temperature (K)")
        filename = "occupation_map.pdf"
    else:
        for t, row in zip(temperatures, values):
            ax.plot(pressures, row, label=f"{t:g} K")
        ax.set_ylabel("Mean H₂ occupation per cell")
        ax.legend(title="Temperature", frameon=False)
        filename = "isotherms.pdf"
    ax.set_xscale("log")
    ax.set_xlabel("Hydrogen pressure (atm)")
    fig.savefig(output / filename)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="CSV containing n,Etotal_eV including n=0")
    parser.add_argument("--h2-energy", type=float, required=True,
                        help="isolated electronic H2 total energy (eV)")
    parser.add_argument("--mass", type=float, required=True,
                        help="mass of the hydrogen-free decorated cell (u)")
    parser.add_argument("--charge", type=float, nargs=2, required=True,
                        metavar=("T_K", "P_ATM"))
    parser.add_argument("--discharge", type=float, nargs=2, required=True,
                        metavar=("T_K", "P_ATM"))
    parser.add_argument("--model", choices=MODELS, default="janaf")
    parser.add_argument("--screen", type=float, default=None,
                        help="optional maximum average adsorption energy (eV/H2)")
    parser.add_argument("--entropy", type=float, default=None,
                        help="effective adsorption entropy (J/mol/K), fixed-entropy model only")
    parser.add_argument("--output", default="calculation", help="output directory")
    parser.add_argument("--pressure-range", type=float, nargs=3,
                        metavar=("MIN_ATM", "MAX_ATM", "POINTS"))
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--isotherm-temperatures", type=float, nargs="+", metavar="T_K")
    options.add_argument("--temperature-range", type=float, nargs=3,
                         metavar=("MIN_K", "MAX_K", "POINTS"))
    args = parser.parse_args()
    try:
        result = calculate(args)
    except (ValueError, OSError, OverflowError) as exc:
        parser.error(str(exc))
    print(f"Input: {result['input_file']}")
    print(f"Model: {result['model']}")
    print(f"Maximum selected loading: {result['nmax']} H2 per cell")
    for label in ('charge', 'discharge'):
        state = result[label]
        print(
            f"{label.capitalize():9s} ({state['T_K']:g} K, {state['P_atm']:g} atm): "
            f"<N> = {state['mean_N']:.6f}"
        )
    print(f"Delivered H2 per cell: {result['N_delivered']:.6f}")
    print(f"Nominal content:      {result['nominal_wt_pct']:.6f} wt.%")
    print(f"Deliverable capacity: {result['deliverable_wt_pct']:.6f} wt.%")
    if result["N_delivered"] < 0:
        print("Note: the discharging occupation exceeds the charging occupation.")
    print(f"Results: {args.output}")


if __name__ == "__main__":
    main()
