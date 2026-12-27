#!/usr/bin/env python3
"""Equilibrium H2 uptake and delivery for the four Li-decorated monolayers.

The input energies are read from data/. Results are saved as CSV and JSON.
Use --diagnostic-plots for the additional adsorption and sensitivity plots.
"""
from __future__ import annotations
import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
RES = ROOT / 'results'
FIG = ROOT / 'figures' / 'diagnostics'
RES.mkdir(parents=True, exist_ok=True)
INPUT = json.loads((DATA / 'dft_8li_provenance.json').read_text())
REF = json.loads((DATA / 'thermochemical_reference.json').read_text())
K_B = 8.617333262145e-5  # eV/K
EV_J_MOL = 96485.33212   # J/mol per eV/molecule
EV_KJ_MOL = 96.48533212  # kJ/mol per eV/molecule
M_H2 = 2.01588           # u
P_BAR_PER_ATM = 1.01325

# Charging and discharging temperatures (K) and pressures (atm).
T_CH, P_CH = 298.15, 30.
T_DIS, P_DIS = 373.15, 2.
SCREEN = -0.15         # eV/H2
DELTA_S_ADS = -75.44   # J/(mol K), fixed-entropy comparison
TBL = REF['source_janaf']
H_T = PchipInterpolator(TBL['T_K'], TBL['HminusH298_kJ_mol'], extrapolate=False)
S_T = PchipInterpolator(TBL['T_K'], TBL['S_J_molK'], extrapolate=False)
KEYS = ['T-B2C2', 'T-B2N2', 'T-C2Si2', 'T-C2Ge2']
LATEX = {'T-B2C2': r'$\mathrm{T\! -\! B_2C_2}$', 'T-B2N2': r'$\mathrm{T\! -\! B_2N_2}$',
       'T-C2Si2': r'$\mathrm{T\! -\! C_2Si_2}$', 'T-C2Ge2': r'$\mathrm{T\! -\! C_2Ge_2}$'}


def mu_janaf(T: float, P_atm: float) -> float:
    """JANAF chemical-potential correction in eV/H2.

    JANAF uses P° = 1 bar. H(T) - H(0) excludes the absolute gas
    zero-point energy. The net adsorbate vibrational and gas-reference
    correction is neglected in the electronic-energy approximation.
    """
    if P_atm <= 0:
        raise ValueError('pressure must be positive')
    H0_T = float(H_T(T)) + TBL['H298minusH0_kJ_mol']
    return (
        (H0_T - T * float(S_T(T)) / 1000.) / EV_KJ_MOL
        + K_B * T * math.log(P_atm * P_BAR_PER_ATM)
    )


def mu_entropy(T: float, P_atm: float) -> float:
    """Fixed adsorption entropy approximation, with P° = 1 atm."""
    return T * DELTA_S_ADS / EV_J_MOL + K_B * T * math.log(P_atm / 1.0)


def states(mat: str, screened: bool = True):
    """Return calculated loadings and cumulative energies, including n=0."""
    rows = INPUT['materials'][mat]['states']
    rows = sorted(rows, key=lambda r: r['n'])
    keep = [r for r in rows if not screened or r['average_eads_eV_per_H2'] <= SCREEN + 1e-12]
    assert keep and len({r['n'] for r in rows}) == len(rows)
    n = np.array([0] + [r['n'] for r in keep], dtype=int)
    dE = np.array([0.] + [r['delta_E_eV'] for r in keep], dtype=float)
    return n, dE, keep


def occ(n, dE, T, P_atm, model='JANAF', net_shift_eV=0.):
    # Whole-cell weights for one relaxed configuration per loading (g_n = 1).
    if model == 'JANAF':
        mu = mu_janaf(T, P_atm)
    elif model == 'Fixed_entropy':
        mu = mu_entropy(T, P_atm)
    else:
        raise ValueError(f'Unknown thermodynamic model: {model}')
    logw = -(dE + net_shift_eV * n - n * mu) / (K_B * T)
    p = np.exp(logw - logsumexp(logw))
    assert abs(p.sum() - 1.) < 1e-10
    return float(np.dot(n, p)), p


def mass_clean(mat):
    return REF['mass_clean_supercell_u'][mat]


def capacity(n_ch, n_dis, M0):
    return 100. * (n_ch - n_dis) * M_H2 / (M0 + n_ch * M_H2)


def nominal(nmax, M0):
    return 100. * nmax * M_H2 / (M0 + nmax * M_H2)


def records_csv(path, recs):
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0]))
        w.writeheader()
        w.writerows(recs)


def build_results():
    summary = []
    probs = []
    energy = []
    sens = []
    janaf_mu = []
    for t, p in [(298.15, 30.), (373.15, 2.), (373.15, 3.), (298.15, 30. / P_BAR_PER_ATM)]:
        janaf_mu.append({'T_K': t, 'P_atm': p, 'P_bar': p * P_BAR_PER_ATM,
           'mu_JANAF_eV_per_H2': mu_janaf(t, p), 'mu_fixed_entropy_eV_per_H2': mu_entropy(t, p)})
    for mat in KEYS:
        M0 = mass_clean(mat)
        for rec in INPUT['materials'][mat]['states']:
            energy.append({'material': mat, 'n': rec['n'], 'E0_eV': INPUT['materials'][mat]['E0_eV'],
              'Etotal_eV': rec['Etotal_eV'], 'dE_eV': rec['delta_E_eV'],
              'Eads_average_eV_per_H2': rec['average_eads_eV_per_H2'],
              'included_main': int(rec['average_eads_eV_per_H2'] <= SCREEN + 1e-12),
              'workbook_sheet': rec['source_sheet'], 'workbook_excel_row': rec['source_row'],
              'workbook_label': rec['source_label']})
        for screened in [True, False]:
            n, dE, _ = states(mat, screened)
            for model in ['JANAF', 'Fixed_entropy']:
                Nch, pch = occ(n, dE, T_CH, P_CH, model)
                Ndis, pdis = occ(n, dE, T_DIS, P_DIS, model)
                Ndis3, _ = occ(n, dE, T_DIS, 3., model)
                summary.append({'material': mat, 'ensemble': 'screened' if screened else 'all_calculated',
                   'model': model, 'included_loading_set': ';'.join(map(str, n)),
                   'nmax': int(n.max()), 'M_clean_u': M0,
                   'nominal_wt_pct': nominal(n.max(), M0), 'N_charge': Nch, 'N_discharge': Ndis,
                   'N_delivered': Nch - Ndis, 'deliverable_wt_pct': capacity(Nch, Ndis, M0),
                   'N_discharge_3atm': Ndis3, 'deliverable_3atm_wt_pct': capacity(Nch, Ndis3, M0)})
                for ni, de, pc, pd in zip(n, dE, pch, pdis):
                    probs.append({'material': mat, 'ensemble': 'screened' if screened else 'all_calculated',
                      'model': model, 'n': int(ni), 'DeltaE_eV': float(de),
                      'p_at_charge': float(pc), 'p_at_discharge': float(pd)})
            if screened:
                for shift in [-.10, -.07, -.05, -.03, -.02, 0., .02, .03, .05, .07, .10]:
                    c, _ = occ(n, dE, T_CH, P_CH, 'JANAF', shift)
                    d, _ = occ(n, dE, T_DIS, P_DIS, 'JANAF', shift)
                    sens.append({'material': mat, 'net_added_free_energy_per_H2_eV': shift,
                         'N_charge': c, 'N_discharge': d, 'N_delivered': c - d,
                         'deliverable_wt_pct': capacity(c, d, M0)})
    records_csv(RES / 'summary_all_models.csv', summary)
    records_csv(RES / 'state_probabilities.csv', probs)
    records_csv(RES / 'dft_adsorption_energies.csv', energy)
    records_csv(RES / 'uniform_shift_sensitivity.csv', sens)
    records_csv(RES / 'chemical_potential_values.csv', janaf_mu)
    summary_main = [x for x in summary if x['ensemble'] == 'screened' and x['model'] == 'JANAF']
    (RES / 'main_results.json').write_text(json.dumps(summary_main, indent=2) + '\n')
    return summary, probs, sens


def export_model_comparison(summary):
    def rec(m, mod):
        return next(
            r for r in summary
            if r['material'] == m and r['ensemble'] == 'screened'
            and r['model'] == mod
        )

    x = np.arange(len(KEYS))
    w = .37
    fig, ax = plt.subplots(figsize=(9.7, 4.8))
    b1 = [rec(m, 'JANAF')['deliverable_wt_pct'] for m in KEYS]
    b2 = [rec(m, 'Fixed_entropy')['deliverable_wt_pct'] for m in KEYS]
    ax.bar(x - w / 2, b1, w, label='JANAF reservoir (electronic baseline)', color='#21749a')
    ax.bar(x + w / 2, b2, w, label='Fixed adsorption entropy (alternative)', color='#c18539')
    ax.set_xticks(x, [LATEX[k] for k in KEYS], fontsize=12)
    ax.set_ylabel('Predicted released H$_2$ (wt.%)')
    ax.grid(axis='y', alpha=.15)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(FIG / ('diagnostic_model_comparison.' + ext), dpi=270, bbox_inches='tight')
    plt.close(fig)


def export_dft_energies():
    fig, axes = plt.subplots(2, 2, figsize=(10.7, 7.4))
    for ax, mat in zip(axes.ravel(), KEYS):
        data = INPUT['materials'][mat]['states']
        nn = np.array([r['n'] for r in data], int)
        en = np.array([r['average_eads_eV_per_H2'] for r in data], float)
        ax.plot(nn, en, 'o-', label=r'Average $\Delta E_n/n$', markersize=4.5, lw=1.5, color='#26769b')
        # Mean increment between adjacent calculated loadings.
        segments = [r['delta_E_eV'] for r in data]
        x = [r['n'] for r in data]
        interval = np.diff([0.] + segments) / np.diff([0] + x)
        ax.plot(nn, interval, 's--', label='Interval mean increment', markersize=4, lw=1.0, color='#bc7d39')
        ax.axhline(SCREEN, ls=':', color='#962b2b', lw=1.2, label='Average-energy threshold')
        ax.set_title(LATEX[mat])
        ax.grid(alpha=.18)
        ax.set_xlabel(r'Calculated hydrogen loading $n$')
        ax.set_ylabel(r'Electronic energy per H$_2$ (eV)')
        if mat == 'T-C2Ge2':
            ax.set_ylim(-1.33, 1.25)  # Include positive increments at high loading.
        ax.legend(loc='best', fontsize=7, frameon=False)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(FIG / ('diagnostic_energy_loadings.' + ext), dpi=270, bbox_inches='tight')
    plt.close(fig)


def export_shift_sens(sens):
    fig, ax = plt.subplots(figsize=(9.1, 5.1))
    color = ['#18759a', '#a03d2c', '#658342', '#805aa4']
    for mat, col in zip(KEYS, color):
        sub = sorted([x for x in sens if x['material'] == mat], key=lambda x: x['net_added_free_energy_per_H2_eV'])
        ax.plot([x['net_added_free_energy_per_H2_eV'] for x in sub],
          [x['deliverable_wt_pct'] for x in sub], marker='o', ms=4.2, lw=1.6,
          label=LATEX[mat], color=col)
    ax.axvline(0, ls=':', color='0.3')
    ax.set_xlabel('Assumed net added adsorption free energy per H$_2$ (eV)')
    ax.set_ylabel('Conditional predicted delivery (wt.%)')
    ax.grid(alpha=.2)
    ax.legend(frameon=False, ncol=2, fontsize=10)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(FIG / ('diagnostic_hypothetical_shift.' + ext), dpi=270, bbox_inches='tight')
    plt.close(fig)


def yong_benchmark():
    """Calculate occupations from the binding energies in Yong et al., Table 2."""
    n = np.array([0, 4, 8, 12, 16])
    Eb = np.array([0., .315, .314, .296, .245])
    # The published binding energies are positive magnitudes.
    dE = -n * Eb
    r = []
    for temp, p in [(298.15, 30.), (373.15, 3.), (373.15, 2.), (200., 30.)]:
        nc, _ = occ(n, dE, temp, p)
        r.append({'material': 'Yong 4Li T-BN, Table 2', 'T_K': temp, 'P_atm': p,
           'Nmean_H2': nc, 'n_states': '0;4;8;12;16',
           'assumptions': 'one cell state per printed loading, g_n=1, JANAF ideal gas'})
    records_csv(RES / 'yong_2023_reproduction.csv', r)
    return r


def elmoussaoui_like_diagnostic():
    """Evaluate the mean-energy expression in Appendix Table E.2.

    This comparison is separate from the whole-cell partition function.
    """
    sho_avg = [-.193, -.211, -.193, -.180, -.160]
    sho_m0 = (30 * M_H2) * (100 / 10.38 - 1)  # inferred from nominal published 10.38 wt%
    out = []
    for mat in ['SHO_2026_reconstruction'] + KEYS:
        if mat.startswith('SHO'):
            avg = sho_avg
            max_n = 30
            m0 = sho_m0
        else:
            n, _, rows = states(mat)
            avg = [r['average_eads_eV_per_H2'] for r in rows]
            max_n = max(n)
            m0 = mass_clean(mat)
        def estimate(t, p):
            mu = mu_janaf(t, p)
            logz = logsumexp(np.r_[0., [-(e - mu) / (K_B * t) for e in avg]])
            return float(max_n * (-math.expm1(-logz)))
        ch = estimate(T_CH, P_CH)
        dis = estimate(T_DIS, P_DIS)
        out.append({'material': mat, 'n_rows': len(avg), 'Nmax_used': int(max_n),
          'N_charge': ch, 'N_discharge': dis, 'deliverable_wt_pct': capacity(ch, dis, m0),
          'model_status': 'reconstructed occupation prescription (Appendix Table E.2)'})
    records_csv(RES / 'elmoussaoui_reconstructed.csv', out)
    return out


def consistency_tests(summary):
    for m in KEYS:
        selected = INPUT['materials'][m]
        old = REF['materials'][m]
        d1 = {r['n']: r['Etotal_eV'] for r in selected['states']}
        d2 = {r['n']: r['Etotal_eV'] for r in old['states']}
        assert d1.keys() == d2.keys(), (m, d1.keys(), d2.keys())
        assert all(abs(d1[n] - d2[n]) < 1e-7 for n in d1)
    for s in summary:
        assert -1e-10 <= s['N_charge'] <= s['nmax'] + 1e-9
        assert -1e-10 <= s['N_discharge'] <= s['nmax'] + 1e-9
        assert math.isfinite(s['deliverable_wt_pct'])
    assert abs(mu_janaf(298.15, 30.) - (-.228338)) < .002
    # Four-Li T-BN literature comparison.
    assert 11.0 < yong_benchmark()[0]['Nmean_H2'] < 13.0
    assert [int(x['nmax']) for x in summary if x['model'] == 'JANAF' and x['ensemble'] == 'screened'] == [20, 14, 20, 16]


def export_reported_tables():
    """Export the selected temperature–pressure values and charging probabilities."""
    coordinates = [(250., 10.), (298.15, 1.), (298.15, 10.), (298.15, 30.),
                 (298.15, 100.), (373.15, 2.), (373.15, 30.), (425., 10.)]
    grid = []
    selected = []
    for t, p in coordinates:
        row = {'T_K': t, 'P_atm': p}
        for m in KEYS:
            n, dE, _ = states(m)
            row[m] = occ(n, dE, t, p)[0]
        grid.append(row)
    for m in KEYS:
        n, dE, _ = states(m)
        _, p = occ(n, dE, T_CH, P_CH)
        for ni, pi in zip(n, p):
            if pi >= .01:
                selected.append({'material': m, 'n': int(ni), 'p_charge': float(pi)})
    records_csv(RES / 'table_B2_occupations.csv', grid)
    records_csv(RES / 'table_B1_probabilities.csv', selected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--diagnostic-plots', action='store_true',
                        help='Also produce energy, model and sensitivity plots (not manuscript figures).')
    args = parser.parse_args()
    summary, _, sens = build_results()
    consistency_tests(summary)
    export_reported_tables()
    elmoussaoui_like_diagnostic()
    if args.diagnostic_plots:
        FIG.mkdir(parents=True, exist_ok=True)
        export_model_comparison(summary)
        export_dft_energies()
        export_shift_sens(sens)
    print('Chemical-potential correction (eV/H2):')
    print(f'  JANAF:         charge {mu_janaf(T_CH, P_CH):.6f}, '
          f'discharge {mu_janaf(T_DIS, P_DIS):.6f}')
    print(f'  Fixed entropy: charge {mu_entropy(T_CH, P_CH):.6f}, '
          f'discharge {mu_entropy(T_DIS, P_DIS):.6f}')
    print('\nMaterial      C_nom (%)     N_ch    N_dis    C_del (%)   Fixed entropy (%)')
    for mat in KEYS:
        a = next(x for x in summary if x['material'] == mat and x['ensemble'] == 'screened' and x['model'] == 'JANAF')
        b = next(x for x in summary if x['material'] == mat and x['ensemble'] == 'screened' and x['model'] == 'Fixed_entropy')
        print(
            f"{mat:12s} {a['nominal_wt_pct']:9.3f} "
            f"{a['N_charge']:9.3f} {a['N_discharge']:8.3f} "
            f"{a['deliverable_wt_pct']:10.3f} {b['deliverable_wt_pct']:18.3f}"
        )
    print('Numerical results:', RES)
    if args.diagnostic_plots:
        print('Diagnostic figures:', FIG)

if __name__ == '__main__':
    main()
