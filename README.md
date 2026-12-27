# Hydrogen storage thermodynamics

# Hydrogen storage thermodynamics

The numerical data and Python programs accompany the manuscript
*Adsorption-based hydrogen storage in lithium-decorated
T-graphene-derived monolayers: Loading-dependent energetics and
hydrogen delivery* by Fuat Bilican, Arash Mobaraki, Mahsa
Seyedmohammadzadeh, Sevgi Ozdemir Kart and Fatih Ersan.

The programs calculate adsorption energies, equilibrium H₂
occupations and deliverable gravimetric hydrogen capacities
from loading-dependent DFT total energies. The repository
includes the numerical data for the four monolayers
investigated in the manuscript and a general-purpose
calculator for other hydrogen adsorption systems.
## Installation

Download or clone this repository. From its root directory, install the
dependencies and run the calculations:

```bash
python -m pip install -r requirements.txt
python run_all.py
```

The programs were tested with Python 3.12. Numerical tables are written to
`results/` and plots to `figures/`.

## Manuscript calculations

The main results use charging and discharging conditions of (298.15 K,
30 atm) and (373.15 K, 2 atm), respectively. The selected maximum loadings
and predicted delivery for the four Li-decorated supercells are:

| Material | Selected maximum loading (H₂/cell) | Delivery (wt.%) |
| --- | ---: | ---: |
| T-B₂C₂ | 20 | 4.05 |
| T-B₂N₂ | 14 | 2.75 |
| T-C₂Si₂ | 20 | 0.87 |
| T-C₂Ge₂ | 16 | 0.22 |

The hydrogen-free configuration and the calculated loadings satisfying
$\overline E_{\mathrm{ads}}\leq -0.15$ eV/H₂ are used in the principal
calculation. The all-loading calculation and alternative thermodynamic
models use the same original DFT data.

| Program | Calculation |
| --- | --- |
| `scripts/analyze_and_plot.py` | Adsorption energies, occupation, capacity and thermodynamic comparisons |
| `scripts/build_journal_energy_tables.py` | Adsorption-energy tables A.1–A.4 |
| `scripts/validate_statistics.py` | Probability normalization, capacity and chemical-potential derivative checks |
| `scripts/verify_ensemble_formulations.py` | Statistical comparisons in Appendix D |
| `scripts/verify_reported_results.py` | Comparison with the numerical values in the manuscript and Appendices |
| `scripts/make_publication_figures.py` | Figure 8 (isotherms) and Figure B.1 (temperature–pressure maps) |
| `scripts/make_figure9.py` | Figure 9 and comparison of the loading-dependent results |

The main values are in `results/main_results.json` and
`results/summary_all_models.csv`. Appendix Tables B.1 and B.2 are exported
as `table_B1_probabilities.csv` and `table_B2_occupations.csv`.
The numerical data for Figure 9 are in `results/figure9_comparison.csv`
and the associated `figure9_*.csv` files. Additional adsorption-energy
and sensitivity plots can be generated with

```bash
python scripts/analyze_and_plot.py --diagnostic-plots
```

## Calculations for other materials

Prepare a CSV containing the calculated loadings and corresponding total
energies in eV. Include the hydrogen-free cell (`n=0`), and retain one
representative relaxed geometry per calculated loading.

```csv
n,Etotal_eV
0,-146.10073285
1,-153.06212484
2,-160.00914916
```

These rows illustrate the format using a subset of the T-B₂C₂ data. Use the
complete energy sequence for a calculation. The host composition, decorating
atoms, DFT settings and isolated H₂ reference must be consistent throughout.

The following command reproduces the T-B₂C₂ result using the general
calculator:

```bash
python hydrogen_storage.py examples/T-B2C2.csv \
    --h2-energy -6.77279265 --mass 238.088 \
    --charge 298.15 30 --discharge 373.15 2 \
    --screen -0.15 --output calculations/T-B2C2
```

| Parameter | Description |
| --- | --- |
| `--h2-energy` | Electronic energy of isolated H₂ (eV/molecule) |
| `--mass` | Hydrogen-free cell mass, including decorating atoms (u) |
| `--charge T P` | Charging temperature (K) and pressure (atm) |
| `--discharge T P` | Discharging temperature (K) and pressure (atm) |
| `--screen` | Upper bound on average adsorption energy (eV/H₂); omit to use all calculated states |
| `--model` | Statistical or thermodynamic model (see below); default: `janaf` |
| `--entropy` | Effective adsorption entropy (J mol⁻¹ K⁻¹); required with `fixed-entropy` |
| `--output` | Output directory |

The full input CSV files and masses of the four cells are in `examples/`
and `examples/materials.csv`. The output consists of `summary.json`,
`adsorption_energies.csv` and `state_probabilities.csv`. Use separate
output directories for different materials or models.

For pressure isotherms, append
`--isotherm-temperatures 298.15 323.15 373.15 --pressure-range 2 100 100`
to the calculation command. For a temperature–pressure map, use
`--temperature-range 240 415 71 --pressure-range 2 100 100` instead.
The resulting `occupation_grid.csv` contains the tabulated occupations,
and a PDF contains the corresponding plot. The supplied JANAF data cover
200–500 K; gas thermochemistry is not extrapolated beyond this interval.

### Thermodynamic models

The cumulative and average electronic adsorption energies are

$$
\Delta E_n=E_n-E_0-nE_{\mathrm{H}_2},\qquad
\overline E_{\mathrm{ads}}(n)=\Delta E_n/n\quad(n>0).
$$

For the represented loading states $\mathcal S$, the statistical
probabilities and mean occupation are

$$
p_n=\frac{g_n\exp[-(\Delta E_n-n\Delta\mu_{\mathrm{gas}})/(k_{\mathrm B}T)]}
{\sum_{m\in\mathcal S}g_m\exp[-(\Delta E_m-m\Delta\mu_{\mathrm{gas}})/(k_{\mathrm B}T)]},
\qquad \langle N\rangle=\sum_{n\in\mathcal S}np_n.
$$

The loading-resolved calculations use $g_n=1$ and the available calculated
loadings, including $n=0$. The gas correction used in the principal
calculation is

$$
\Delta\mu_{\mathrm{JANAF}}(T,P)=
\frac{H^\circ(T)-H^\circ(0)-TS^\circ(T)}{N_{\mathrm A}}
+k_{\mathrm B}T\ln(P/P^\circ),\qquad P^\circ=1\,\mathrm{bar}.
$$

The program converts the molar thermochemical contribution to eV/H₂
and the input pressure from atm to bar. The absolute gas zero-point
energy is not included in the enthalpy difference. The net adsorbate
vibrational and gas-reference correction is neglected.

The deliverable gravimetric capacity is

$$
C_{\mathrm{del}}=100\,
\frac{(\langle N\rangle_{\mathrm{ch}}-
\langle N\rangle_{\mathrm{dis}})M_{\mathrm{H}_2}}
{M_0+\langle N\rangle_{\mathrm{ch}}M_{\mathrm{H}_2}}.
$$

Here $M_0$ is the mass of the hydrogen-free cell and
$M_{\mathrm{H}_2}=2.01588$ u. Nominal content uses the highest selected
loading. Both mass fractions include the mass of the adsorbed hydrogen.
The delivery remains signed if the discharging occupation exceeds
the charging occupation.

The available choices for `--model` are:

- `janaf`: loading-resolved calculation described above.
- `fixed-entropy`: replaces the JANAF contribution with
  $T\Delta S_{\mathrm{ads}}/N_{\mathrm A}+k_{\mathrm B}T\ln(P/P^\circ)$,
  where $P^\circ=1$ atm. Use `--entropy -75.44` for the comparison
  in the manuscript. This term is not added to JANAF.
- `independent-site`: hypothetical equivalent sites with
  $\epsilon=\overline E_{\mathrm{ads}}(n_{\mathrm{max}})$,
  $\Delta E_n=n\epsilon$ and
  $g_n=\binom{n_{\mathrm{max}}}{n}$.
- `linearized`: replaces the calculated energies with $n\epsilon$,
  but retains the calculated loadings and $g_n=1$.

The latter two choices are comparisons with simplified energy
descriptions, not additional DFT calculations. No missing loading
energies are inferred in the loading-resolved models.

## Data and verification

| File | Contents |
| --- | --- |
| `data/dft_8li_provenance.json` | Unrounded PBE-D2 total energies, H₂ reference and original workbook row identifiers |
| `data/thermochemical_reference.json` | JANAF H₂ thermochemistry, cell masses, numerical settings and a second copy of the loading sequence for checking |
| `data/reported_values.json` | Printed table values for numerical checks |
| `examples/T-*.csv` | Total energies for the four materials, in the general calculator's input format |
| `tests/reference_comparison.csv` | Full-precision reference results for the model comparisons |

Gas thermochemical data are from [NIST–JANAF Table H-050](https://janaf.nist.gov/tables/H-050.html).
The literature comparisons are described in Appendices C–E.

```bash
python -m unittest discover -s tests -v
```

The tests cover the four materials and model choices, the gas chemical
potential, normalization, limiting cases and pressure dependence.
Separate checks in `run_all.py` compare the reported table values and
the derivative of the grand partition function with the direct mean
occupation.

The supplied data suffice for the equilibrium calculations and corresponding
plots. These calculations do not account
for every possible adsorption configuration, adsorbate vibrational
free energies, kinetics, or device-level performance. The selected
maximum loading is not a thermodynamic saturation limit.

When using the data or programs, please cite the associated manuscript
and specify the repository version.
