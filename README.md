# innerspeech

Reference code for the manuscript *"VC-DATNet: a variance-coupled
dual-attention transformer for cross-dataset inner-speech decoding"*. Every
number, table, and figure in the paper is reproducible from the raw
OpenNeuro data using the scripts in this repository.

<p align="center">
  <img src="docs/architecture.png" alt="VC-DATNet architecture" width="900"/>
</p>

VC-DATNet pairs a shared multi-scale temporal-spatial front-end with two
parallel encoder streams: a mean stream over the spatially filtered features
and a variance stream over their log-variance. Each stream runs four
dual-attention transformer layers that gate the value tensor before softmax,
preserving the attention simplex. Outputs are concatenated and decoded by a
small Conv2D+BN+ELU classifier head.

## Datasets

| Tag        | OpenNeuro accession | Classes | Subjects | Channels |
|------------|---------------------|---------|----------|----------|
| ToL        | `ds003626`          | 4       | 10       | 128      |
| BISpeech   | `ds004196`          | 8       | 4        | 64       |
| SyncSpeech | `ds006033`          | 8       | 3        | 63       |

## Layout

```
ablation/        Variance-stream ablation (dual / mean_only / var_only)
benchmark/       12 baseline architectures + the shared bench harness
preprocessing/   Download + sensor + source-space pipelines per dataset
training/        VC-DATNet model + main training scripts
viz/             Manuscript figure generators
```

## Setup

```bash
git clone https://github.com/wshuv-o/innerspeech.git
cd innerspeech
pip install -r requirements.txt
```

Point the scripts at your local data and (optionally) the EEGPT upstream:

```bash
export DS003626_DIR=/path/to/openneuro/ds003626
export DS004196_DIR=/path/to/openneuro/ds004196
export DS006033_DIR=/path/to/openneuro/ds006033
export EEGPT_ROOT=/path/to/EEGPT-upstream         # only for bench_eegpt.py
```

If the variables are unset, the scripts default to `./data/dsXXXXXX/` and
`./EEGPT-upstream/` respectively.

## Reproducing the paper

### 1. Download and preprocess

```bash
# ToL
python preprocessing/tol/download_tol.py
for s in $(seq 1 10); do
    python preprocessing/tol/preprocess_tol_sensor.py --subject $s
    python preprocessing/tol/source_localize_tol.py    --subject $s
done

# BISpeech
python preprocessing/bispeech/download_bispeech.py
for s in 1 2 3 5; do
    python preprocessing/bispeech/preprocess_bispeech_sensor.py --subject $s
    python preprocessing/bispeech/source_localize_bispeech.py    --subject $s
done

# SyncSpeech
python preprocessing/syncspeech/download_syncspeech.py
for s in 1 2 3; do
    python preprocessing/syncspeech/preprocess_syncspeech_sensor.py --subject $s
    python preprocessing/syncspeech/source_localize_syncspeech.py    --subject $s
done
```

### 2. VC-DATNet headline (multi-task ToL)

```bash
python training/train_tol_multitask.py
```

### 3. Cross-architecture bench (Table 11)

| Script                                       | Models                                                      |
|----------------------------------------------|-------------------------------------------------------------|
| `benchmark/bench_vcdatnet_tol.py`            | VC-DATNet (single-condition)                                |
| `benchmark/bench_tol_eegnet_transnet.py`     | EEGNet, TransNet (Ma et al. 2024)                           |
| `benchmark/bench_ctnet_msvtnet_eegnex.py`    | CTNet, MSVTNet, EEGNeX, CBraMod                             |
| `benchmark/bench_shallow_deep_tcnet.py`      | ShallowConvNet, DeepConvNet, EEG-TCNet                      |
| `benchmark/bench_sensor_vs_source.py`        | EEGNet, EEG-Conformer, TransNet on BISpeech + SyncSpeech    |
| `benchmark/bench_eegpt.py`                   | EEGPT linear probe (Wang et al. 2024)                       |
| `benchmark/bench_gasparini_bilstm.py`        | Gasparini et al. 2022 reproduction                          |

Each script writes its results to `results/<script_name>.csv`.

### 4. Variance-stream ablation

```bash
python ablation/train_ablation.py --datasets tol --reps source
python ablation/summarize_ablation.py results.csv
```

### 5. Figures

```bash
python viz/fig_story.py        # fig_story_{tol,bispeech,ds006033}.{png,pdf}
python viz/fig_brain3d.py      # fig_brain3d_{tol,bispeech,ds006033}.{png,pdf}
python viz/fig_filter_freq.py  # fig_filter_freq.{png,pdf}
```

`fig_filter_freq.py` requires the best-fold checkpoints from
`training/train_tol_save_checkpoints.py`.

<p align="center">
  <img src="docs/fig_story_tol.png" alt="Class-conditional alpha-band signature on ToL" width="700"/>
</p>

*Example output of `viz/fig_story.py` on ToL: class-conditional alpha-band
(8–13 Hz) z-scored power. **(a)** Scalp topomaps for the four directional
classes. **(b)** Mean current on 20 Desikan-Killiany language-network ROIs.*

## Citation

Pending acceptance. A `bibtex` entry will be added on publication.

## License

MIT.
