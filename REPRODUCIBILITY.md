# Reproducibility

Three levels, from the cheapest to the most expensive.

| Level | What you get | Needs | Time |
|---|---|---|---|
| 1. Paper from results | Every figure and table of the paper, from the published runs | `results/` (in the repository) | minutes |
| 2. One cell | One algorithm × dataset × mode rerun, to compare with its published runs | `data/`, `tsseg` | minutes to hours |
| 3. Full benchmark | All four experiments | a SLURM cluster | days |

## 1. Paper from results

`make results-db paper` rebuilds every figure and table from the
published runs. The analysis code was written against the MLflow tracking
database of the benchmark: `scripts/build_results_db.py` rebuilds, from the
Parquet tables, the part of that database it reads (runs, the tags that link a
series run to its configuration, all parameters, the last value of every
metric), with the original identifiers.

Before release, the rebuilt database was compared with the original one: the
parent runs, the metrics of every Default and grid run, the parameters of
every configuration and the series runs of all statuses read by the analysis
are identical (same rows, same values, same timestamps).

Two derived tables are not recomputed by `make paper`:

- `results/sms_error_breakdown.parquet` (Figures 5c, 6c) splits the SMS
  penalty of each Default state-detection run by error type. It needs the
  predicted labels of the runs, which the published results do not contain;
  `scripts/sms_error_breakdown.py` computed it from the run artifacts, and
  checked for every run that the ground truth matches the one the run logged
  and that the recomputed SMS equals the logged SMS.
- `benchmark/datasets/dataset_features.csv` (length, channels, change points
  and states of each series) is computed from the datasets by
  `benchmark/dataset_features.py`.

## 2 and 3. Rerunning experiments

### What was run

The four experiments of the paper (`benchmark/configs/benchmark_config_v3.yaml`):

| Experiment | Configurations | Series runs |
|---|---|---|
| `non-guided-full-time-3` (Default, Non-Guided) | one per algorithm and dataset | 5,244 |
| `guided-full-time-3` (Default, Guided) | one per algorithm and dataset | 5,611 |
| `grid-non-guided-v3` (Grid, Non-Guided) | one per grid cell and dataset | 340,078 |
| `grid-guided-v3` (Grid, Guided) | one per grid cell and dataset | 207,498 |

Methods rerun in the grid experiments only have no runs in the Default
experiment of that mode: the analysis reads their Default configuration from
its grid cell (`DEFAULT_FROM_GRID` in `benchmark/analysis/data.py`).

### Library version

The runs do not log the `tsseg` version they used. This repository pins
`tsseg` 0.3.1, which contains the corrections of every method rerun before
publication, the last ones being the Guided reruns of ClaSP, CLaP,
ChangeFinder and FLUSS (October 2026). Other corrections of
`tsseg` made between the first campaign and this version were not followed by
a rerun: a rerun with this version can differ slightly from the published runs
of the methods concerned.

BOCD is the exception: its published runs (28 December 2026) use `tsseg`
0.5.3. Version 0.3.1 has an earlier implementation, cubic in time, that
normalised the change probabilities over time and reduced the channels to
their L2 norm; the appendix of the paper details what changed. To rerun BOCD,
install `tsseg==0.5.3` in an environment of its own: `configs/algorithm/bocd.yaml`
sets parameters that 0.3.1 does not have. The published Gaussian F1 of BOCD is
the metric of 0.3.1, as for every method (its matching changed later, which
moves these scores by at most 0.02); the other metrics are identical in both
versions. As a control, PELT (l2 cost, 8 x BIC) run in the same way with 0.5.3
reproduces its published scores on each of the 592 series.
BOCD was timed without the logging of the pipeline, which the published times
of the other methods include: 0.2 s per series in median for the same PELT
configuration, about 1 s on ActRecTut and USC-HAD.

Other methods also changed between 0.3.1 and 0.5.3. Their published runs stay
those of 0.3.1, the version the grids were set for. The effect was measured on
58 series drawn at random (at most eight per dataset, 15 minutes per run,
means weighted to the 592 series):

| Method | Default, Non-Guided BiC | Tuned, Non-Guided BiC | Tuned, Guided BiC |
|---|---|---|---|
| FLUSS | 0.31 → 0.39 | 0.50 → 0.50 | 0.62 → 0.62 |
| ChangeFinder | 0.51 → 0.39 | 0.63 → 0.57 | 0.65 → 0.67 |
| TIRE | 0.47 → 0.39 | 0.65 → 0.61 | not measured |
| HDP-HSMM | 0.49 → 0.48 | 0.56 → 0.56 | 0.54 → 0.55 |

The Default scores of the 14 other methods that were rerun move by at most
0.02 (TICC and iCID; no change for most). DynP and AutoPlait were not rerun:
their computations did not change. The five methods with the highest mean tuned
BiC on this sample are the same with both versions, in both modes.

### Nondeterministic methods

Methods that train neural networks or sample (E2USD, Time2State, TIRE,
TS-CP², tGLAD, HDP-HSMM, TICC initialisation, Random) give different
predictions from one run to the next unless their seed is fixed and the
hardware is the same. Their reruns match the published scores in
distribution, not run by run.

### Selection rules of the analysis

- Grid configurations run more than once (reruns after a timeout or a node
  failure) count once: the analysis keeps the run with the most finished
  series, then the highest mean score, then the latest
  (`benchmark_analysis.py`, `_deduplicate_grid_parents`). For a
  nondeterministic method this favours it slightly.
- 326 series runs carry the MLflow `deleted` flag and 93 never finished
  (`RUNNING`); both are published as logged, and the analysis treats them as
  any run of their status.

### Series order

`series` (the `dataset_trial_index` of the runs) is 1-based, in the order in
which the data loader listed the series on the cluster that ran the
benchmark. `src/tsbseg/data_loading/series.csv` gives, for each series, the
loader parameters that name its file, its length, channels and number of
change points; the loader lists the series in this order on every machine.
The file was built from the directory listing of the cluster and every series
checked against the runs.
