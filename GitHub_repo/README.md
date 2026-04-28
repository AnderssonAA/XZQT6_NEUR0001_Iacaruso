# sc_neuropixels_tracking

A pipeline for tracking neurons across Neuropixels recording sessions,
using [UnitMatch](https://github.com/EnnyvanBeest/UnitMatch) and its
deep-learning extension DeepUnitMatch. Two waveform-extraction pipelines
are supported, and the notebooks include code for comparing them:

- `direct`: waveforms pulled straight from the raw binary
- `si`: waveforms extracted via [SpikeInterface](https://spikeinterface.readthedocs.io/)

This repo is a **demo workspace**: code only, no data. Point the notebooks
at your own sessions and run.

## Repository layout

```
.
├── notebooks/
│   ├── 01_run_unitmatch.ipynb              # run UnitMatch on a session pair
│   ├── 02_compare_pipelines.ipynb          # compare direct vs SI across many runs
│   ├── 03_run_deepum.ipynb                 # train and run DeepUnitMatch on a session pair
│   ├── 04_validate_deepum.ipynb            # post-hoc validation of DeepUM runs
│   └── 05_validate_deepum_functional.ipynb # tuning-curve / shape-vs-gain validation
├── src/
│   ├── io_helpers.py                # file finders, KS-style symlink dirs
│   ├── unitmatch.py                 # UnitMatch runner + edge extraction
│   ├── match_analysis.py            # helpers for the direct-vs-SI comparison
│   └── deepum/
│       ├── preprocess.py            # snippet extraction
│       ├── training.py              # AE pretrain + contrastive fine-tune
│       ├── inference.py             # per-pair / per-group inference
│       ├── validation.py            # cosine sim, ISI, threshold sweep, vs UM
│       └── functional.py            # trial-resolved tuning-curve analyses
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

You'll also need to install two packages separately:

- [UnitMatchPy](https://github.com/EnnyvanBeest/UnitMatch), used by all
  three "run" notebooks
- DeepUnitMatch (shipped alongside UnitMatchPy in the same repo), used by
  notebook 03

Both follow their upstream install instructions.

## What each session needs

The runner takes a dict of paths per session. The minimum is:

| key | required for | what it points at |
|---|---|---|
| `ks_dir` | always | the Kilosort output directory (containing `cluster_group.tsv`, `channel_positions.npy`, `spike_times.npy`, `spike_clusters.npy`) |
| `um_direct_dir` | `METHOD="direct"` | a waveform dir with a `RawWaveforms/` subfolder of per-unit `*RawSpikes*.npy` files |
| `um_si_dir` | `METHOD="si"` | same layout as `um_direct_dir`, but with SpikeInterface waveforms |

Optional overrides (use these if a file lives outside `ks_dir`):

| key | default if missing |
|---|---|
| `cluster_group_path` | `<ks_dir>/cluster_group.tsv` |
| `channel_positions_path` | `<ks_dir>/channel_positions.npy` |
| `spike_times_path` | `<ks_dir>/spike_times.npy` |
| `spike_clusters_path` | `<ks_dir>/spike_clusters.npy` |

## Output layout

The UnitMatch and DeepUM runners both write into `OUTPUT_DIR`:

```
OUTPUT_DIR/
├── MatchTable.csv          # full pairwise match table (UnitMatchPy)
├── MatchProb.npy           # P(match) matrix, (n_units, n_units)
├── UM Scores.npz           # individual predictor score matrices
├── ClusInfo.pickle         # per-unit metadata
├── run_info.json           # provenance: params, paths, timings
├── results/                # individual .npy arrays for every saved field
├── matches/
│   ├── matches_cross_session.npy
│   └── cross_session_edges.csv   # tidy one-to-one edges (UID-based)
├── qc/, gui/, logs/        # standard UnitMatchPy subfolders
```

`cross_session_edges.csv` is what you'll usually feed into downstream
analysis. One row per cross-session unit pair, with the matching UID,
symmetric and directional `P_match`, and one column per UnitMatch
predictor score.
