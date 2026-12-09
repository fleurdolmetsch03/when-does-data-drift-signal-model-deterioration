# When Does Data Drift Signal Model Deterioration?

Code and results of the bachelor thesis *When Does Data Drift Signal Model Deterioration? A
Simulation Study on the Capabilities and Limitations of Unsupervised Drift Detection* (Fleur
Dolmetsch, Frankfurt School of Finance & Management, B.Sc. Computational Business Analytics,
2026/27).

**Research question.** To what extent do reported performance differences among unsupervised
concept drift detectors reflect genuine sensitivity to changes in P(y | X), rather than
sensitivity to accompanying changes in P(X)?

**Approach.** A synthetic, sepsis-inspired data stream with a known ground truth, a gradient
boosting model trained once and frozen, and twelve unsupervised drift detectors that see only
the inputs or the model's predictions, never the labels. The 34 scenarios separate changes in
P(X) from changes in P(y | X): pure concept drift, pure covariate shift (four mechanisms, two
target features, three strengths), virtual and mixed "twins" with identical P(X), and a marginal
matching control. All detectors are calibrated to the same false alarm rate on no-drift data.
The true harm to the model is computed from the simulated ground truth and serves as the
yardstick.

> All data is synthetic. The risk process is clinically inspired, not a validated sepsis
> definition, and not meant for clinical decision-making.

## Repository structure

```
data_generation/     synthetic data and the frozen model
  config.py            every parameter of the data generation and all 34 scenarios
  dgp.py               the data-generating process
  step1-step4          generate Phase A/B, train the model, generate Phase C, check

detection/           the twelve detectors and the experiment runs
  01_information_source/ ... 05_decision_rule/
                       the five building blocks of a detector (thesis, Section 2.3)
  detectors.py         the twelve detectors as combinations of these blocks (Table 1)
  core/                shared machinery: data streams and seeds, computation, validity rules
  run_1_calibration.py         window-level thresholds
  run_2_evaluation.py          all detectors on all scenarios
  run_3_stream_calibration.py  stream-level thresholds and validation

analysis/            true harm per stream, all tables and figures of the thesis
results/             the tables (CSV) and figures (PNG, PDF) used in the thesis
tests/               checks of the methodological guarantees on a mini run
```

`data/` is created by the scripts and not part of the repository (about 85 MB).

## The detectors

Every detector is one combination of the five building blocks. Calibration (empirical 95 %
quantile of the score on no-drift data) and the decision rule (alarm if score > threshold, each
window on its own) are the same for all twelve.

| Detector | Information source | Representation | Detection statistic |
|---|---|---|---|
| KS | input data | raw features | Kolmogorov-Smirnov per feature, minimum p-value |
| Wasserstein | input data | standardised features | Wasserstein distance per feature, maximum |
| MMD | input data | standardised features | maximum mean discrepancy |
| C2ST | input data | standardised features | k-NN classifier two-sample test |
| D3 | input data | standardised features | AUC of a logistic regression |
| SPLL | input data | standardised features | semi-parametric log-likelihood |
| IBDD | input data | standardised features | mean squared deviation |
| PCA + KS | input data | principal components | Kolmogorov-Smirnov |
| SRP + KS | input data | sparse random projection | Kolmogorov-Smirnov |
| BBSDs | model predictions | predicted probability | Kolmogorov-Smirnov |
| BBSDh | model predictions | predicted class | chi-squared |
| Margin Density | model predictions | share of predictions in [0.25, 0.75] | chi-squared |

## Reproducing the results

Python 3.14 with the packages in `requirements.txt`:

```bash
pip install -r requirements.txt
```

Run the scripts in this order from the repository root. They write to `data/`, the last two
to `results/`. The detection runs and `compute_harm.py` refuse to overwrite existing results;
delete the folder in `data/` to rerun them. Run times are for a recent laptop.

```bash
python3 data_generation/step1_generate_phase_ab.py   # Phase A (training) and B (reference)
python3 data_generation/step2_train_model.py         # train and freeze the model
python3 data_generation/step3_generate_phase_c.py    # Phase C for all 34 scenarios
python3 data_generation/step4_check.py               # consistency checks of the generated data

python3 detection/run_1_calibration.py               # about 2 minutes
python3 detection/run_2_evaluation.py                # about 30 minutes
python3 detection/run_3_stream_calibration.py        # about 10 minutes

python3 analysis/compute_harm.py                     # about 1 minute
python3 analysis/make_tables.py                      # results/tables/
python3 analysis/make_figures.py                     # results/figures/
```

All randomness is seeded from one fixed root (`detection/core/streams.py`), so a rerun gives
the same numbers. Which file belongs to which table or figure of the thesis is listed in
[`results/README.md`](results/README.md).

## Tests

After `step1` and `step2`:

```bash
python3 -m unittest discover tests -v
```

The ten tests (about 10 seconds) check, among others, that no detector sees the labels, that
all scenarios are identical before the drift point, that pure concept drift and the twin pairs
give exactly the same scores as their counterparts with identical P(X), and that evaluation
never reuses calibration data.

## Third-party code

D3, SPLL and IBDD follow the re-implementation by Lukats et al. (2025),
[DFKI-NI/unsupervised-concept-drift-detection](https://github.com/DFKI-NI/unsupervised-concept-drift-detection),
under the BSD 3-Clause License ([`LICENSES/DFKI_BSD-3-Clause.txt`](LICENSES/DFKI_BSD-3-Clause.txt)).
Each file names the original source and marks every change.
