# Results

Every file here is written by a script; nothing is edited by hand. File names
are descriptive because the table and figure numbers of the thesis may change.

## Tables (`tables/`, written by `analysis/make_tables.py`)

| File | Thesis | Content |
|---|---|---|
| `detectors.csv` | Table 1 | Detectors, monitored representations and detection scores |
| `control_scenarios.csv` | Table 2 | Window alarm rates (%) of the control scenarios |
| `mechanism_rates_relevant.csv`, `mechanism_rates_irrelevant.csv` | Table 3 | Window alarm rate under pure virtual drift by mechanism and strength, with Delta ELL |
| `twin_pairs_harm.csv` | Table 4 | Twin pairs: change in excess log loss and AUC (paired bootstrap 95 % CI), alarm-rate range |
| `alarm_harm_spearman_excess_log_loss.csv` | Table 5 | Spearman correlation: window alarm rate vs. change in excess log loss |
| `stream_level_fpr.csv` | Table 6 | Stream-level thresholds and false alarm rates on validation streams |
| `window_thresholds_on_streams.csv` | Table 7 | Stream-level false alarm rates under the window-level thresholds |
| `pre_drift_rates.csv` | Table 8 | Pre-drift alarm rates (windows 0-9) |
| `relevance_difference_matching.csv` | Table 9 | Relevant minus irrelevant alarm rate (pp) under KL and marginal matching; `*` = CI excludes 0 |
| `twin_stream_level.csv` | Table 10 | Twin pairs, stream-level protocol: episode recall and median delay |
| `alarm_harm_spearman_auc.csv` | Table 12 | Spearman correlation: window alarm rate vs. change in AUC (sign flipped) |
| `stream_key_results.csv` | Table 11 | Temporal analysis, compact: recall and delay at s3 (heart rate), highest recall over the height scenarios |
| `stream_recall_relevant.csv`, `stream_recall_irrelevant.csv` | Supplementary | Temporal analysis: episode recall under pure virtual drift by mechanism and strength (stream-level thresholds) |
| `stream_delay_relevant.csv`, `stream_delay_irrelevant.csv` | Supplementary | Temporal analysis: median detection delay (detected streams only; `-` = recall not distinguishable from false alarms) |
| `drift_parameters_matching.csv` | Parameter table of the sensitivity analysis | Drift parameters under KL and marginal matching at s2 |

## Figures (`figures/`, PNG 300 dpi and PDF, written by `analysis/make_figures.py`)

| File | Thesis | Content |
|---|---|---|
| `mechanism_distributions` | Figure 1 | Marginal distribution of the target feature for location, scale and mixture shifts |
| `scenarios_px_pyx` | Figure 2 | P(X) and P(y \| X) under no drift, pure concept drift and virtual drift |
| `mechanism_dependency` | Figure 5 | Dependency shift at s3 |
| `twin_pairs` | Figure 6 | Twin pairs with identical input distributions |
