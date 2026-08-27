# Spectral Preconditioning for Quantum Phase Estimation

Code, data, and manuscript source for:

> Sk Mujaffar Hossain and Satadeep Bhattacharjee, "Circuit Depth Compression via
> Spectral Gap Amplification," submitted to *Journal of Chemical Theory and
> Computation*.

## Overview

We introduce spectral preconditioning for quantum phase estimation (QPE): a
monotone sigmoid filter applied to the input operator spectrum before phase
estimation. For systems with small boundary spectral gaps, the filter
amplifies the effective gap, reducing the number of precision bits required
and compressing circuit depth accordingly. The method is validated on LiH
and BeH$_2$ (FCI/STO-3G bond-stretch analysis), classical covariance matrices
(Breast Cancer, Digits), and synthetic stress tests, demonstrating circuit
depth compressions up to 27x and CX gate reductions up to 21x, with no
modification to the QPE algorithm itself.

## Repository layout

```
manuscript/   LaTeX source for the main text and Supporting Information,
              plus all figures (compile main.tex and SI.tex directly)
code/         Analysis scripts and figure-generation code
data/         Raw data tables underlying the figures and tables
```

### `manuscript/`

- `main.tex` — main text (achemso class, JCTC style)
- `SI.tex` — Supporting Information
- `references.bib` — bibliography
- `*.pdf` — all figures referenced by `main.tex` / `SI.tex`

Compile with `pdflatex` + `bibtex` (three `pdflatex` passes) from inside
`manuscript/`.

### `code/`

Analysis scripts (require Qiskit, Qiskit Aer, PySCF, scikit-learn):

- `spectral_preconditioning_hardware_analysis_v2.py` — hardware transpilation / scaling analysis
- `step2_formal_bounds_verification.py` — numerical verification of Proposition 1, the no-go result, Theorem 2, and Corollary 3
- `step3_comparison_figure.py` — filtered-QPE literature comparison figures
- `step4_bond_stretch_analysis.py` — LiH / BeH$_2$ bond-stretch FCI spectra
- `step5_noise_fidelity_analysis.py` — noise/fidelity analysis under gate error
- `step7_negative_control_v2.py` — negative control (exactly degenerate spectrum)

Figure-generation scripts:

- `generate_figures.py` — produces all main-text and SI figures from the results in `data/`
- `generate_fig_S11_tau_robustness.py` — produces Figure S11 ($\tau$-placement robustness, including PySCF CASSCF(2,2))

### `data/`

Raw result tables (CSV) for each system studied — LiH, Breast Cancer, Digits,
and the synthetic stress test — plus bond-stretch and noise-analysis tables
referenced in the Supporting Information.

## Dependencies

```
numpy
scipy
pandas
matplotlib
scikit-learn
qiskit
qiskit-aer
pyscf
```

## License

MIT — see [LICENSE](LICENSE).
