#!/usr/bin/env python3
"""Compare calculated values with the printed manuscript and Appendix tables.

The numbers in data/reported_values.json are used only for these checks.
"""
from pathlib import Path
import csv
import json

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
REFERENCE = json.loads((ROOT / "data" / "reported_values.json").read_text())
KEYS = ("T-B2C2", "T-B2N2", "T-C2Si2", "T-C2Ge2")


def records(filename):
    with (RESULTS / filename).open(newline="") as f:
        return list(csv.DictReader(f))


def check(actual, expected, location):
    """Compare at the number of decimal places used in the table."""
    digits = len(expected.partition(".")[2])
    computed = f"{float(actual):.{digits}f}"
    assert computed == expected, f"{location}: calculated {computed}, reported {expected}"


def check_row(actual, expected, location):
    assert len(actual) == len(expected), location
    for j, (value, printed) in enumerate(zip(actual, expected), start=1):
        check(value, printed, f"{location}, column {j}")


def main():
    # Table 3: nominal loading, nominal wt.%, occupations, difference, delivery.
    summary = records("summary_all_models.csv")
    main = {r["material"]: r for r in summary
            if r["ensemble"] == "screened" and r["model"] == "JANAF"}
    fields = ("nmax", "nominal_wt_pct", "N_charge", "N_discharge", "N_delivered", "deliverable_wt_pct")
    for m, expected in REFERENCE["Table_3"].items():
        check_row([main[m][k] for k in fields], expected, f"Table 3, {m}")
    print("PASS: Table 3 (all four materials, 24 entries)")

    # Tables A.1–A.4: every observed loading, independent of the screen.
    energies = records("dft_adsorption_energies.csv")
    for m, expected in REFERENCE["Tables_A1_A4"].items():
        rows = sorted((r for r in energies if r["material"] == m),
                      key=lambda r: int(r["n"]))
        assert len(rows) == len(expected), m
        for row, exp in zip(rows, expected):
            check_row([row[k] for k in ("n", "Etotal_eV", "dE_eV", "Eads_average_eV_per_H2")],
                      exp, f"Tables A.1–A.4, {m}, n={row['n']}")
    print("PASS: Tables A.1–A.4 (39 loading rows, 156 entries)")

    # Table B.1: probability cutoff applied before rounding.
    probs = records("table_B1_probabilities.csv")
    lookup = {(r["material"], int(r["n"])): r["p_charge"] for r in probs}
    assert set(lookup) == {(m, int(n)) for m, n, _ in REFERENCE["Table_B1"]}
    for m, n, exp in REFERENCE["Table_B1"]:
        check(lookup[(m, int(n))], exp,f"Table B.1, {m}, n={n}")
    print("PASS: Table B.1 (11 probabilities and the reported state-selection cutoff)")

    # Table B.2: selected T–P conditions, including points outside Figure B.1.
    tp = records("table_B2_occupations.csv")
    assert len(tp) == len(REFERENCE["Table_B2"])
    for row, exp in zip(tp, REFERENCE["Table_B2"]):
        check_row([row["T_K"], row["P_atm"]] + [row[m] for m in KEYS], exp, "Table B.2")
    print("PASS: Table B.2 (32 occupations at eight conditions)")

    # Table C.1: nominal values for the materials studied here. The other
    # entries are literature values, not new calculations.
    check(main["T-B2C2"]["nominal_wt_pct"], "14.48", "Table C.1, T-B2C2")
    check(main["T-B2N2"]["nominal_wt_pct"], "10.00", "Table C.1, T-B2N2")
    print("PASS: Table C.1 (two calculated nominal values)")

    # Table E.1: thermodynamic comparisons and the all-loading calculation.
    fixed = {r["material"]: r for r in summary
             if r["ensemble"] == "screened" and r["model"] == "Fixed_entropy"}
    all_states = {r["material"]: r for r in summary
                  if r["ensemble"] == "all_calculated" and r["model"] == "JANAF"}
    for m, exp in REFERENCE["Table_E1"].items():
        check_row([main[m]["deliverable_wt_pct"], fixed[m]["deliverable_wt_pct"]],
                  exp,f"Table E.1, {m}")
        check(all_states[m]["deliverable_wt_pct"], exp[0],f"All calculated states, {m}")
    print("PASS: Table E.1 and screened/all-calculated JANAF delivery at reported precision")

    # Table E.2: the 5.81 wt.% literature result is not recalculated.
    sho = {r["material"]: r for r in records("elmoussaoui_reconstructed.csv")}
    for m, exp in REFERENCE["Table_E2_reconstructed"].items():
        check(sho[m]["deliverable_wt_pct"], exp,f"Table E.2, {m}")
    print("PASS: Table E.2 (three reconstructed comparisons)")

    # Table E.3: direct mean and numerical derivative in the screened model.
    derivatives = {(r["material"], float(r["T_K"])): r for r in records("occupation_derivatives.csv")
                    if r["ensemble"] == "screened" and r["model"] == "JANAF"}
    for m, exp in REFERENCE["Table_E3"].items():
        a, b = derivatives[(m, 298.15)], derivatives[(m, 373.15)]
        check_row([a["N_direct"], a["N_derivative"], b["N_direct"], b["N_derivative"]],
                  exp,f"Table E.3, {m}")
    print("PASS: Table E.3 (16 occupation/derivative values)")

    yong = {(float(r["T_K"]), float(r["P_atm"])): r["Nmean_H2"]
          for r in records("yong_2023_reproduction.csv")}
    for t, p, exp in REFERENCE["Yong_comparison"]:
        check(yong[(float(t), float(p))], exp, "Appendix C, Yong comparison")
    print("PASS: Appendix C (Yong literature comparison)")

    # Check the cumulative and average adsorption energies against total energies.
    data = json.loads((ROOT / "data" / "dft_8li_provenance.json").read_text())
    e_h2 = data["H2_electronic_eV"]
    for m, obj in data["materials"].items():
        for r in obj["states"]:
            delta = r["Etotal_eV"] - obj["E0_eV"] - r["n"] * e_h2
            assert abs(delta - r["delta_E_eV"]) < 1e-9, (m, r["n"])
            assert abs(delta / r["n"] - r["average_eads_eV_per_H2"]) < 1e-9, (m, r["n"])
    print("PASS: cumulative and mean adsorption energies from unrounded DFT totals")

if __name__ == "__main__":
    main()
