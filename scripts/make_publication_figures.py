#!/usr/bin/env python3
"""Plot the JANAF-based pressure isotherms and temperature-pressure maps."""
from pathlib import Path
import math
import json
import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.special import logsumexp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FixedFormatter, MaxNLocator

ROOT = Path(__file__).resolve().parents[1]
DIR = ROOT / 'data'
INPUT = json.loads((DIR / 'dft_8li_provenance.json').read_text())
REF = json.loads((DIR / 'thermochemical_reference.json').read_text())
TAB = REF['source_janaf']
H = PchipInterpolator(TAB['T_K'], TAB['HminusH298_kJ_mol'], extrapolate=False)
S = PchipInterpolator(TAB['T_K'], TAB['S_J_molK'], extrapolate=False)
K_B = 8.617333262145e-5
EV_KJ_MOL = 96.48533212
KEYS = ['T-B2C2', 'T-B2N2', 'T-C2Si2', 'T-C2Ge2']
LABELS = [r'T-B$_2$C$_2$', r'T-B$_2$N$_2$', r'T-C$_2$Si$_2$', r'T-C$_2$Ge$_2$']
COLORS = ['#145d7a', '#bf702a', '#923f5a']


def mu_janaf(t, p_atm):
    h0 = float(H(t)) + TAB['H298minusH0_kJ_mol']
    return (h0 - t * float(S(t)) / 1000) / EV_KJ_MOL + K_B * t * math.log(p_atm * 1.01325)


def state_arrays(mat):
    rows = sorted(INPUT['materials'][mat]['states'], key=lambda r: r['n'])
    rows = [r for r in rows if r['average_eads_eV_per_H2'] <= -0.15 + 1e-12]
    n = np.array([0] + [r['n'] for r in rows], dtype=float)
    e = np.array([0] + [r['delta_E_eV'] for r in rows], dtype=float)
    return n, e


def occupancy(n, e, t, p):
    lw = -(e - n * mu_janaf(t, p)) / (K_B * t)
    weights = np.exp(lw - logsumexp(lw))
    return float(np.dot(n, weights))


def plot_isotherms():
    """Figure 8: pressure isotherms at the three indicated temperatures."""
    pp = np.geomspace(2, 100, 300)
    temps = [298.15, 323.15, 373.15]
    fig, axes = plt.subplots(2, 2, figsize=(8.65, 6.28), sharex=True,
                          gridspec_kw={'wspace': .33, 'hspace': .38})
    for k, (mat, lab, ax) in enumerate(zip(KEYS, LABELS, axes.flat)):
        n, e = state_arrays(mat)
        curves = []
        for t, col, sty in zip(temps, COLORS, ['-', '-.', '--']):
            yy = np.array([occupancy(n, e, t, p) for p in pp])
            curves.extend(yy)
            ax.plot(pp, yy, ls=sty, lw=2.55, color=col, solid_capstyle='round',
                    label=f'{t:.2f} K' if t != 323.15 else '323.15 K')
        pch = occupancy(n, e, 298.15, 30)
        pdis = occupancy(n, e, 373.15, 2)
        ax.plot(30, pch, 'o', ms=8.4, mfc='white', mec=COLORS[0], mew=2.4, zorder=6)
        ax.plot(2, pdis, 's', ms=7.6, mfc='white', mec=COLORS[2], mew=2.3, zorder=6, clip_on=False)
        ax.set_title(lab, size=15.4, pad=9)
        ax.text(.032, .965, f'({"abcd"[k]})', transform=ax.transAxes,
                ha='left', va='top', fontsize=15.3, fontweight='bold',
                color='black', zorder=7)
        ax.set_xscale('log')
        ax.set_xlim(1.84, 100)
        ax.xaxis.set_major_locator(FixedLocator([2, 5, 10, 30, 100]))
        ax.xaxis.set_major_formatter(FixedFormatter(['2', '5', '10', '30', '100']))
        ax.xaxis.set_minor_locator(FixedLocator([]))
        ax.set_ylim(0, math.ceil(max(curves) * 1.085 * 2) / 2)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=4))
        ax.grid(False)
        ax.tick_params(labelsize=12, which='major', length=5, width=.85)
        for spine in ax.spines.values():
            spine.set_linewidth(.85)
    for ax in axes[1]:
        ax.set_xlabel('Hydrogen pressure (atm)', fontsize=13.1, labelpad=7)
    for ax in axes[:, 0]:
        ax.set_ylabel(r'Equilibrium $\langle N\rangle$ (H$_2$/cell)', fontsize=12.8, labelpad=7)
    leg_h = [plt.Line2D([0], [0], lw=2.8, ls=ls, color=col) for col, ls in zip(COLORS, ['-', '-.', '--'])]
    fig.legend(leg_h, ['298.15 K', '323.15 K', '373.15 K'], loc='upper center',
               bbox_to_anchor=(.52, 1.015), ncol=3, frameon=False, fontsize=12.7,
               handlelength=2.9, columnspacing=2.1)
    fig.subplots_adjust(left=.118, right=.985, bottom=.115, top=.89)
    out = ROOT / 'figures'
    out.mkdir(parents=True, exist_ok=True)
    for ext in ['pdf', 'png', 'eps']:
        fig.savefig(out /f'Fig8.{ext}', dpi=300,
                    bbox_inches='tight', pad_inches=.08)
    plt.close(fig)


def plot_occupation_map():
    """Figure B.1: mean H2 occupation over the temperature-pressure grid."""
    TT = np.linspace(240, 415, 230)
    PP = np.geomspace(2, 100, 210)
    fig, axes = plt.subplots(2, 2, figsize=(8.75, 7.25),
                          gridspec_kw={'left': .098, 'right': .96, 'top': .905, 'bottom': .105,
                                       'wspace': .35, 'hspace': .34})
    for k, (mat, lab, ax) in enumerate(zip(KEYS, LABELS, axes.flat)):
        n, e = state_arrays(mat)
        field = np.array([[occupancy(n, e, t, p) for t in TT] for p in PP])
        im = ax.pcolormesh(TT, PP, field, shading='auto', cmap='viridis',
                         vmin=0, vmax=max(2., math.ceil(float(np.percentile(field, 99.4)))),
                         rasterized=True)
        ax.set_yscale('log')
        ax.set_xlim(TT[0], TT[-1])
        ax.set_ylim(1.78, PP[-1])
        ax.set_title(f'({"abcd"[k]})  {lab}', fontsize=15.4, pad=8)
        ax.yaxis.set_major_locator(FixedLocator([2, 5, 10, 30, 100]))
        ax.yaxis.set_major_formatter(FixedFormatter(['2', '5', '10', '30', '100']))
        ax.yaxis.set_minor_locator(FixedLocator([]))
        ax.xaxis.set_major_locator(FixedLocator([250, 300, 350, 400]))
        ax.tick_params(labelsize=11.5)
        ax.plot(298.15, 30, 'o', ms=8, mec='white', mfc='none', mew=1.7, zorder=3)
        ax.plot(373.15, 2, 's', ms=7.5, mec='white', mfc='none', mew=1.7, zorder=3, clip_on=False)
        cb = fig.colorbar(im, ax=ax, fraction=.046, pad=.027)
        cb.ax.tick_params(labelsize=10.8)
        cb.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        for spine in ax.spines.values():
            spine.set_linewidth(.8)
    for ax in axes[1]:
        ax.set_xlabel('Temperature (K)', fontsize=12.8, labelpad=6)
    for ax in axes[:, 0]:
        ax.set_ylabel('Hydrogen pressure (atm)', fontsize=12.8, labelpad=6)
    fig.text(.53, .965, r'Color: equilibrium $\langle N\rangle$ (H$_2$ per cell)',
             ha='center', fontsize=12.4)
    for ext in ['pdf', 'png']:
        fig.savefig(ROOT / 'figures' /f'Fig_B1_TP_maps.{ext}', dpi=290, bbox_inches='tight', pad_inches=.09)
    plt.close(fig)

if __name__ == '__main__':
    plot_isotherms()
    plot_occupation_map()
    for mat in KEYS:
        n, e = state_arrays(mat)
        print(mat, 'N(298.15K,30atm)=',f'{occupancy(n,e,298.15,30):.5f}',
              'N(373.15K,2atm)=',f'{occupancy(n,e,373.15,2):.5f}')
    print('Figures 8 and B.1 saved in figures/.')
