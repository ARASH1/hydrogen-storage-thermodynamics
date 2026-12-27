#!/usr/bin/env python3
"""Check normalization, mean occupations and gravimetric capacity."""
from pathlib import Path
from collections import defaultdict
import csv
import math

root = Path(__file__).resolve().parents[1]
results = root / 'results'
with (results / 'summary_all_models.csv').open(newline='') as stream:
    summary = list(csv.DictReader(stream))
with (results / 'state_probabilities.csv').open(newline='') as stream:
    probs = list(csv.DictReader(stream))
groups = defaultdict(list)
for row in probs:
    key = (row['material'], row['ensemble'], row['model'])
    groups[key].append(row)
assert len(groups) == 16, f'Expected 16 ensemble groups, found {len(groups)}'
M_H2 = 2.01588
derivatives = []
for row in summary:
    key = (row['material'], row['ensemble'], row['model'])
    states = groups[key]
    pch = sum(float(s['p_at_charge']) for s in states)
    pdis = sum(float(s['p_at_discharge']) for s in states)
    assert abs(pch - 1) < 1e-9 and abs(pdis - 1) < 1e-9, (key, pch, pdis)
    nch = sum(int(s['n']) * float(s['p_at_charge']) for s in states)
    ndis = sum(int(s['n']) * float(s['p_at_discharge']) for s in states)
    assert abs(nch - float(row['N_charge'])) < 1e-8
    assert abs(ndis - float(row['N_discharge'])) < 1e-8
    m0 = float(row['M_clean_u'])
    c = 100 * (nch - ndis) * M_H2 / (m0 + nch * M_H2)
    assert abs(c - float(row['deliverable_wt_pct'])) < 1e-8, (key, c)
    # Check <N> against (1/beta) d ln Xi / d mu.
    # Xi(mu+h)/Xi(mu) = sum_n p_n(mu) exp(beta*n*h).
    for T, p_col, target in [(298.15, 'p_at_charge', nch), (373.15, 'p_at_discharge', ndis)]:
        beta = 1. / (8.617333262145e-5 * T)
        h = 1e-6
        pp = [float(s[p_col]) for s in states]
        ns = [int(s['n']) for s in states]
        def lratio(shift):
            z = [math.log(p) + beta * n * shift for n, p in zip(ns, pp) if p > 0]
            m = max(z)
            return m + math.log(sum(math.exp(a - m) for a in z))
        numerical = (lratio(h) - lratio(-h)) / (2 * h * beta)
        assert abs(numerical - target) < 3e-6, (key, T, numerical, target)
        derivatives.append({'material': key[0], 'ensemble': key[1], 'model': key[2],
                            'T_K': T, 'P_atm': 30. if p_col == 'p_at_charge' else 2.,
                            'N_direct': target, 'N_derivative': numerical,
                            'absolute_error': abs(numerical - target)})
with (results / 'occupation_derivatives.csv').open('w', newline='') as f:
    writer = csv.DictWriter(f, fieldnames=list(derivatives[0]))
    writer.writeheader()
    writer.writerows(derivatives)
print('Normalization, capacity and chemical-potential derivative checks passed (16 groups).')
