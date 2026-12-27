#!/usr/bin/env python3
"""Statistical examples from Appendix D (dimensionless weights, not DFT data)."""


def evaluate(q):
    z_single = 1.0 + sum(q)
    n_single = (z_single - 1.0) / z_single
    n_shortcut = len(q) * n_single
    n_independent = sum(x / (1 + x) for x in q)
    return n_single, n_shortcut, n_independent

for q in ([1., 1.], [.1, .1], [.01] * 14):
    single, shortcut, independent = evaluate(q)
    n = len(q)
    assert single <= 1
    assert 0 <= independent <= n
    if n == 2 and q[0] == 1.:
        assert abs(independent - 1.) < 1e-14
    print(f'{n} sites, q[0]={q[0]}: N_single={single:.6f}, '
          f'N_max_scaled={shortcut:.6f}, N_independent={independent:.6f}')

# Kaewmaraya et al. (2023), Applied Surface Science 629, 157391, Table 1.
# Upper bound for independent sites at the specified sum of weights.
N0 = 14
N_reported = 10.95
S = N_reported / (N0 - N_reported)
max_independent = S / (1. + S / N0)
assert abs(max_independent - 2.8574091332712013) < 1e-11
print(f'Conditional independent-site upper bound for reported q-sum: {max_independent:.6f} H2')
