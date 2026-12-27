#!/usr/bin/env python3
"""Figure 9: adsorption energies, hydrogen uptake and model-dependent delivery.

The cumulative adsorption energies and probabilities are calculated afresh
to check the results of analyze_and_plot.py.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import expit
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator, FixedLocator, FormatStrFormatter
from matplotlib import rcParams

import analyze_and_plot as baseline

ROOT = Path(__file__).resolve().parents[1]
DATA, RES, FIG = ROOT / "data", ROOT / "results", ROOT / "figures"
INPUT = json.loads((DATA / "dft_8li_provenance.json").read_text())
REF = json.loads((DATA / "thermochemical_reference.json").read_text())
KB = 8.617333262145e-5  # eV/K
F = 96485.33212          # J/mol per eV/molecule
M_H2 = REF["mass_H2_u"]
SCREEN = REF["screen_Eads_max_eV_per_H2"]
CH = (298.15, 30.0)
DIS = (373.15, 2.0)
MATERIALS = ["T-B2N2", "T-B2C2", "T-C2Si2", "T-C2Ge2"]
LABELS = {
    "T-B2N2": r"T-B$_2$N$_2$",
    "T-B2C2": r"T-B$_2$C$_2$",
    "T-C2Si2": r"T-C$_2$Si$_2$",
    "T-C2Ge2": r"T-C$_2$Ge$_2$",
}
COLORS = ["#0072B2", "#009E73", "#D55E00", "#7A5195"]
MARKERS = ["s", "o", "^", "D"]
STYLES = ["--", "-", "-.", ":"]
TAB = REF["source_janaf"]
H = PchipInterpolator(TAB["T_K"], TAB["HminusH298_kJ_mol"], extrapolate=False)
S = PchipInterpolator(TAB["T_K"], TAB["S_J_molK"], extrapolate=False)


def close(a, b, tol=2e-10):
    assert math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol), (a, b)


def mu_janaf(t, p):
    """JANAF standard-state contribution in eV/molecule (p input in atm)."""
    return (
        (1000 * (float(H(t)) + TAB["H298minusH0_kJ_mol"]) - t * float(S(t))) / F
        + KB * t * math.log(p * 1.01325)
    )


def mu_fixed(t, p):
    """Separate constant effective adsorption entropy approximation."""
    return t * REF["deltaS_ads_J_molK"] / F + KB * t * math.log(p)


def get_rows(mat):
    """Recompute Delta E_n from total energies, not rounded averages."""
    entry = INPUT["materials"][mat]
    eh2 = INPUT["H2_electronic_eV"]
    close(eh2, REF["H2_isolated_electronic_eV"])
    close(entry["E0_eV"], REF["materials"][mat]["E0_eV"])
    other = {int(x["n"]): x["Etotal_eV"] for x in REF["materials"][mat]["states"]}
    rows = []
    for r in sorted(entry["states"], key=lambda row: row["n"]):
        n = int(r["n"])
        assert n > 0
        close(r["Etotal_eV"], other[n])
        dE = math.fsum([r["Etotal_eV"], -entry["E0_eV"], -n * eh2])
        avg = dE / n
        close(dE, r["delta_E_eV"])
        close(avg, r["average_eads_eV_per_H2"])
        rows.append({"material": mat, "n": n, "delta_E_eV": dE,
                     "average_Eads_eV_per_H2": avg,
                     "selected": int(avg <= SCREEN + 1e-12)})
    assert len(rows) == len(other) == len({r["n"] for r in rows})
    return rows


def weights(n, energy, t, mu, degeneracy=None):
    """Normalize cell-state weights and return the mean H2 occupation."""
    if degeneracy is None:
        degeneracy = [1] * len(n)
    lw = [math.log(g) - (e - k * mu) / (KB * t)
          for k, e, g in zip(n, energy, degeneracy)]
    shifted = [math.exp(x - max(lw)) for x in lw]
    norm = math.fsum(shifted)
    prob = [x / norm for x in shifted]
    close(math.fsum(prob), 1.0)
    return math.fsum(k * p for k, p in zip(n, prob)), prob


def capacity(ch, dis, mass):
    return 100 * (ch - dis) * M_H2 / (mass + ch * M_H2)


def finite_pair(n, energy, mu_function=mu_janaf):
    ch, pc = weights(n, energy, CH[0], mu_function(*CH))
    dis, pd = weights(n, energy, DIS[0], mu_function(*DIS))
    return ch, dis, pc, pd


def independent_pair(nmax, eps):
    """Hypothetical nmax singly occupiable equivalent independent positions.

    Xi = (1 + exp[-beta(eps-mu)])**nmax. This changes both the
    loading-energy curve and multiplicities relative to g_n=1.
    Validate the closed form against explicit binomial state weights.
    """
    out = []
    for t, p in (CH, DIS):
        mu = mu_janaf(t, p)
        ans = float(nmax * expit((mu - eps) / (KB * t)))
        ns = list(range(nmax + 1))
        check, _ = weights(ns, [k * eps for k in ns], t, mu,
                           [math.comb(nmax, k) for k in ns])
        close(ans, check)
        out.append(ans)
    return out


def compute():
    for t, p in (CH, DIS, (298.15, 10.0)):
        close(mu_janaf(t, p), baseline.mu_janaf(t, p))
        close(mu_fixed(t, p), baseline.mu_entropy(t, p))
    data = {m: get_rows(m) for m in MATERIALS}
    screened = {}
    summary = []
    for m in MATERIALS:
        selected = [r for r in data[m] if r["selected"]]
        n = [0] + [r["n"] for r in selected]
        energies = [0.] + [r["delta_E_eV"] for r in selected]
        screened[m] = dict(zip(n, energies))
        nmax, eps = n[-1], energies[-1] / n[-1]
        mass = REF["mass_clean_supercell_u"][m]
        close(mass, baseline.mass_clean(m))

        ch, dis, pc, pd = finite_pair(n, energies)
        ch_f, dis_f, _, _ = finite_pair(n, energies, mu_fixed)
        ch_i, dis_i = independent_pair(nmax, eps)

        n0, e0, _ = baseline.states(m)
        np.testing.assert_array_equal(n, n0)
        np.testing.assert_allclose(energies, e0, atol=2e-10, rtol=0)
        for model, a, b in (
            ("JANAF", ch, dis),
            ("Fixed_entropy", ch_f, dis_f),
        ):
            close(a, baseline.occ(n0, e0, *CH, model)[0])
            close(b, baseline.occ(n0, e0, *DIS, model)[0])

        # The unfilled, retained and delivered fractions sum to 100%.
        not_charged = 100 * (nmax - ch) / nmax
        retained = 100 * dis / nmax
        delivered = 100 * (ch - dis) / nmax
        close(not_charged + retained + delivered, 100)
        cap = capacity(ch, dis, mass)
        close(cap, baseline.capacity(ch, dis, mass))
        all_rows = data[m]
        all_n = [0] + [r["n"] for r in all_rows]
        all_e = [0.] + [r["delta_E_eV"] for r in all_rows]
        ca, da, _, _ = finite_pair(all_n, all_e)
        close(cap, capacity(ca, da, mass), tol=1e-8)

        # Test linearized energies at the same loadings and g_n = 1.
        # Unlike the independent-site model, the multiplicities are unchanged.
        lin_c, lin_d, _, _ = finite_pair(n, [k * eps for k in n])
        summary.append({
            "material": m, "n_scr": nmax,
            "selected_loadings": ";".join(map(str, n)),
            "Eads_first_eV_per_H2": data[m][0]["average_Eads_eV_per_H2"],
            "Eads_at_n_scr_eV_per_H2": eps, "M0_u": mass,
            "Cnom_wt_pct": 100 * nmax * M_H2 / (mass + nmax * M_H2),
            "N_charge_JANAF": ch, "N_discharge_JANAF": dis,
            "N_delivered_JANAF": ch - dis, "Cdel_JANAF_wt_pct": cap,
            "N_charge_fixed_entropy": ch_f, "N_discharge_fixed_entropy": dis_f,
            "Cdel_fixed_entropy_wt_pct": capacity(ch_f, dis_f, mass),
            "N_charge_independent": ch_i, "N_discharge_independent": dis_i,
            "Cdel_independent_wt_pct": capacity(ch_i, dis_i, mass),
            "incomplete_charging_pct_of_n_scr": not_charged,
            "residual_pct_of_n_scr": retained,
            "delivered_pct_of_n_scr": delivered,
            "residual_pct_of_charged": 100 * dis / ch,
            "Cdel_all_calculated_wt_pct": capacity(ca, da, mass),
            "Cdel_linearized_same_loading_set_wt_pct": capacity(lin_c, lin_d, mass),
            "N_delivered_linearized_same_loading_set": lin_c - lin_d,
        })

    bc, si = "T-B2C2", "T-C2Si2"
    common = sorted(set(screened[bc]) & set(screened[si]))
    common_data = []
    for m in (bc, si):
        ch, dis, _, _ = finite_pair(common, [screened[m][k] for k in common])
        common_data.append({"material": m, "loadings": ";".join(map(str, common)),
                            "N_charge": ch, "N_discharge": dis, "N_delivered": ch - dis})
    pressure_data = []
    for m in MATERIALS:
        n, e = list(screened[m]), list(screened[m].values())
        for p in (10., 30., 100.):
            val, _ = weights(n, e, CH[0], mu_janaf(CH[0], p))
            pressure_data.append({"material": m, "T_K": CH[0], "P_atm": p, "N_mean": val})

    n, e = list(screened[bc]), list(screened[bc].values())
    mu = mu_janaf(*CH)
    _, pc = weights(n, e, CH[0], mu)
    om12 = screened[bc][12] - 12 * mu
    n_drop = [k for k in n if k != 12]
    ch_drop, dis_drop, _, _ = finite_pair(n_drop, [screened[bc][k] for k in n_drop])
    # Sensitivity to a uniform energy shift per adsorbed H2 molecule.
    shift_data = []
    for m in MATERIALS:
        ns = list(screened[m])
        en = list(screened[m].values())
        for shift in (-.03, .0, .03):
            a, b, _, _ = finite_pair(ns, [v + k * shift for k, v in zip(ns, en)])
            shift_data.append({"material": m, "hypothetical_shift_eV_per_H2": shift,
                               "N_charge": a, "N_discharge": b,
                               "Cdel_wt_pct": capacity(a, b, REF["mass_clean_supercell_u"][m])})

    diagnostics = {
        "charge": {"T_K": CH[0], "P_atm": CH[1], "mu_JANAF_eV": mu_janaf(*CH)},
        "discharge": {"T_K": DIS[0], "P_atm": DIS[1], "mu_JANAF_eV": mu_janaf(*DIS)},
        "common_loading_set_BC_Si": common,
        "BC_to_Si_delivered_ratio_common_loadings": common_data[0]["N_delivered"] / common_data[1]["N_delivered"],
        "BC_12_minus_empty_grand_energy_at_charge_eV": om12,
        "kBT_at_charge_eV": KB * CH[0],
        "BC_empty_probability_at_charge": pc[n.index(0)],
        "BC_n12_probability_at_charge": pc[n.index(12)],
        "BC_n12_omission_diagnostic": {
            "N_delivered_without_n12": ch_drop - dis_drop,
            "note": "Diagnostic only; n=12 is NOT omitted in the reported predictions."
        },
        "selected_model_rankings": {
            k: [r["material"] for r in sorted(summary, key=lambda r: r[k], reverse=True)]
            for k in ("Cdel_JANAF_wt_pct", "Cdel_fixed_entropy_wt_pct", "Cdel_independent_wt_pct",
                      "Cdel_linearized_same_loading_set_wt_pct")
        },
    }
    RES.mkdir(exist_ok=True)
    baseline.records_csv(RES / "figure9_comparison.csv", summary)
    baseline.records_csv(RES / "figure9_adsorption_energies.csv", [r for m in MATERIALS for r in data[m]])
    baseline.records_csv(RES / "figure9_common_loadings.csv", common_data)
    baseline.records_csv(RES / "figure9_pressure_comparison.csv", pressure_data)
    baseline.records_csv(RES / "figure9_shift_diagnostic.csv", shift_data)
    (RES / "figure9_validation.json").write_text(json.dumps(diagnostics, indent=2) + "\n")
    return data, summary, diagnostics


def style_axis(ax):
    ax.spines[["top", "right"]].set_visible(False)
    for spine in ax.spines.values():
        spine.set_linewidth(.8)
    ax.tick_params(direction="out", width=.8, length=3.2, pad=3)


def plot(data, summary):
    rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10.5, "mathtext.fontset": "dejavusans",
        "axes.labelsize": 11, "axes.titlesize": 11, "axes.linewidth": .8,
        "xtick.labelsize": 9.5, "ytick.labelsize": 9.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.facecolor": "white",
        "hatch.linewidth": .45, "axes.unicode_minus": True,
    })
    # Use the same material order in panels (b) and (c).
    fig = plt.figure(figsize=(8.45, 6.65), facecolor="white")
    gs = fig.add_gridspec(2, 2, height_ratios=[1.13, 1.0], width_ratios=[1.1, 1.0],
                          left=.105, right=.968, top=.902, bottom=.082,
                          wspace=.28, hspace=.57)
    ax = fig.add_subplot(gs[0, :])
    ins = ax.inset_axes([.56, .13, .40, .43])
    for a in (ax, ins):
        for m, c, mk, ls in zip(MATERIALS, COLORS, MARKERS, STYLES):
            rows = data[m]
            nn = [r["n"] for r in rows]
            yy = [r["average_Eads_eV_per_H2"] for r in rows]
            a.plot(nn, yy, color=c, ls=ls, lw=1.2 if a is ax else .95, zorder=2)
            for included in (True, False):
                rr = [r for r in rows if bool(r["selected"]) == included]
                if rr:
                    a.plot([r["n"] for r in rr], [r["average_Eads_eV_per_H2"] for r in rr],
                           ls="none", marker=mk, ms=5.2 if a is ax else 3.5,
                           mfc=c if included else "white", mec=c, mew=.85, zorder=3)
        a.axhline(SCREEN, color="#414141", ls=(0, (5, 3)), lw=.9, zorder=1)
        style_axis(a)
    ax.set(xlim=(.35, 29), ylim=(-1.33, .12),
           xlabel=r"Calculated loading, $n$ (H$_2$ per cell)",
           ylabel=r"$\overline{E}_{\mathrm{ads}}$ (eV/H$_2$)")
    ax.xaxis.set_major_locator(FixedLocator([1, 4, 8, 12, 16, 20, 24, 28]))
    ax.yaxis.set_major_locator(FixedLocator([-1.2, -.9, -.6, -.3, 0]))
    ins.set(xlim=(7.5, 28.7), ylim=(-.32, .075))
    ins.xaxis.set_major_locator(FixedLocator([8, 12, 16, 20, 24, 28]))
    ins.yaxis.set_major_locator(FixedLocator([-.3, -.15, 0]))
    ins.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    ins.tick_params(labelsize=7.7, length=2, pad=1.4)
    for spine in ins.spines.values():
        spine.set_visible(True)
        spine.set_color("#777777")
        spine.set_linewidth(.65)
    ins.set_facecolor("white")
    ax.text(.02, .96, "(a)", transform=ax.transAxes, fontweight="bold", fontsize=13.5, va="top")
    ins.text(.97, .045, "High-loading detail", ha="right", va="bottom", transform=ins.transAxes, fontsize=7.3, color="#333333")
    h = [Line2D([0], [0], color=c, ls=ls, marker=mk, mfc=c, mec=c, ms=5, lw=1.3, label=LABELS[m])
         for m, c, mk, ls in zip(MATERIALS, COLORS, MARKERS, STYLES)]
    # Material legend and energy-selection criterion.
    fig.legend(handles=h, loc="upper center", bbox_to_anchor=(.53, .985), ncol=4,
               frameon=False, fontsize=10.1, handlelength=2.4, columnspacing=1.4)
    extra = [Line2D([0], [0], color="#414141", ls=(0, (5, 3)), lw=.9, label=r"Screening threshold ($-0.15$ eV/H$_2$)"),
             Line2D([0], [0], color="#414141", marker="o", ls="none", mfc="white", ms=5, label="Excluded loading")]
    fig.legend(handles=extra, loc="upper center", bbox_to_anchor=(.53, .94), ncol=2,
               frameon=False, fontsize=9.1, handlelength=2.2, columnspacing=2.0)

    b = fig.add_subplot(gs[1, 0])
    c = fig.add_subplot(gs[1, 1], sharey=b)
    ypos = np.arange(len(MATERIALS))
    inc = np.array([r["incomplete_charging_pct_of_n_scr"] for r in summary])
    res = np.array([r["residual_pct_of_n_scr"] for r in summary])
    de = np.array([r["delivered_pct_of_n_scr"] for r in summary])
    b1, b2, b3 = "#D7DADD", "#E69F00", "#157A89"
    b.barh(ypos, inc, color=b1, height=.59, edgecolor="white", lw=.3)
    b.barh(ypos, res, left=inc, color=b2, height=.59, edgecolor="white", lw=.3)
    b.barh(ypos, de, left=inc + res, color=b3, height=.59, edgecolor="white", lw=.3)
    for i, v in enumerate(de):
        b.text(102.0, i,f"{v:.1f}%", ha="left", va="center", fontsize=9.1, color="#174750")
    b.set_yticks(ypos, [LABELS[m] for m in MATERIALS])
    b.set(xlim=(0, 121), xlabel=r"Fraction of $n_{\mathrm{scr}}$ (%)", ylim=(3.52, -.52))
    b.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    b.spines["bottom"].set_bounds(0, 100)
    b.set_title(r"$\mathbf{(b)}$  Hydrogen uptake and release", pad=43, loc="left", fontsize=10.8)
    h_b = [Patch(facecolor=b1, label="Not charged"), Patch(facecolor=b2, label="Retained"),
           Patch(facecolor=b3, label="Delivered")]
    b.legend(handles=h_b, loc="lower left", bbox_to_anchor=(-.01, 1.015), ncols=2, frameon=False,
             fontsize=8.5, handlelength=1.35, handletextpad=.4, columnspacing=.8, borderaxespad=0)
    style_axis(b)
    b.tick_params(axis="y", length=0)

    series = [
        ("Cdel_JANAF_wt_pct", "Loading-resolved JANAF", "#157A89", ""),
        ("Cdel_fixed_entropy_wt_pct", "Fixed entropy", "#D18C25", "//"),
        ("Cdel_independent_wt_pct", "Independent sites", "#7162A4", ".."),
    ]
    bw = .205
    for j, (key, lab, col, hatch) in enumerate(series):
        vals = [r[key] for r in summary]
        ys = ypos + (j - 1) * .235
        c.barh(ys, vals, height=bw, color=col, edgecolor="#333333" if hatch else col,
               lw=.35, hatch=hatch, label=lab)
        for y, v in zip(ys, vals):
            c.text(v + .12, y,f"{v:.2f}", ha="left", va="center", fontsize=8.0)
    c.set(xlim=(0, 10.65), xlabel=r"Deliverable capacity, $C_{\mathrm{del}}$ (wt.%)")
    c.xaxis.set_major_locator(FixedLocator([0, 2, 4, 6, 8, 10]))
    c.set_title(r"$\mathbf{(c)}$  Model-dependent delivery", pad=43, loc="left", fontsize=10.8)
    c.legend(loc="lower left", bbox_to_anchor=(-.015, 1.015), ncols=2, frameon=False,
             fontsize=8.2, handlelength=1.4, handletextpad=.4, columnspacing=.6, borderaxespad=0)
    c.tick_params(axis="y", left=False, labelleft=False)
    style_axis(c)
    c.tick_params(axis="y", left=False, labelleft=False)
    for a in (b, c):
        a.set_axisbelow(True)
        a.grid(axis="x", color="#E7E7E7", lw=.65)
        for y in (.5, 1.5, 2.5):
            a.axhline(y, color="#E6E6E6", lw=.65, zorder=0)
    FIG.mkdir(exist_ok=True)
    for ext in ("pdf", "eps", "png"):
        fig.savefig(FIG /f"Fig9.{ext}", dpi=600)
    plt.close(fig)


if __name__ == "__main__":
    data, summary, diagnostics = compute()
    plot(data, summary)
    print("Figure 9: numerical checks passed.")
    for r in summary:
        print(f'{r["material"]:10s} n_scr={r["n_scr"]:2d} '
              f'JANAF={r["Cdel_JANAF_wt_pct"]:.6f}, '
              f'fixed entropy={r["Cdel_fixed_entropy_wt_pct"]:.6f}, '
              f'independent={r["Cdel_independent_wt_pct"]:.6f} wt.%')
    print("Details: results/figure9_validation.json")
    print("Figure 9 saved as PDF, EPS and PNG.")
