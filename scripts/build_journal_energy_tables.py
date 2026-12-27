#!/usr/bin/env python3
"""Write Appendix Tables A.1-A.4 from results/dft_adsorption_energies.csv."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[1]
with (ROOT / 'results/dft_adsorption_energies.csv').open(newline='') as stream:
    records = list(csv.DictReader(stream))
names = {'T-B2C2': r'T-B$_2$C$_2$', 'T-B2N2': r'T-B$_2$N$_2$',
       'T-C2Si2': r'T-C$_2$Si$_2$', 'T-C2Ge2': r'T-C$_2$Ge$_2$'}
blocks = []
for mat, label in names.items():
    records_m = sorted((r for r in records if r['material'] == mat),
                     key=lambda r: int(r['n']))
    lines = [r'\begin{table}[htbp]\centering\small',
           r'\caption{Electronic adsorption energies of ' + label + r'.}',
           r'\begin{tabular}{rrrr}\toprule',
           r'$n$ & $E_n$ (eV) & $\Delta E_n$ (eV) & $\overline E_{\rm ads}$ (eV/H$_2$)\\\midrule']
    for r in records_m:
        lines.append(f"{int(r['n'])} & {float(r['Etotal_eV']):.3f} & "
                     f"{float(r['dE_eV']):.3f} & "
                     f"{float(r['Eads_average_eV_per_H2']):.3f}" + '\\\\')
    lines.extend([r'\bottomrule\end{tabular}', r'\end{table}'])
    blocks.append('\n'.join(lines))
output = ROOT / 'results/journal_energy_tables.tex'
output.write_text('\n\n'.join(blocks) + '\n')
print(f'Adsorption-energy tables: {output}')
