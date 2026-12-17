# Datathon@IndoML 2026: Noise-Event Detection and Removal in Indic Speech

Code, experiment logs, reports and submissions for the [Datathon@IndoML 2026](https://indoml.in/datathon/) challenge on real-world Indic speech from the [Vaani](https://arxiv.org/abs/2603.28714) corpus, built on the [Vaani Noise Event Dataset](https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Noise-Event-Dataset).

| Track | Task | Output |
| --- | --- | --- |
| **Track 1: Detection** | Locate noise events in a clip | Onset/offset intervals per event, one `predictions.jsonl` |
| **Track 2: Removal** | Suppress the noise, keep the speech | One enhanced 16 kHz mono WAV per clip |

Track 1 is scored on event-based F1 (±20% of event duration) and segment Dice. Track 2 is scored on SI-SDR and ΔWER with a frozen multilingual Indic ASR model. See [COMPETITION_GUIDE.md](COMPETITION_GUIDE.md) for the full task description and links.

## Results

### Track 1: CRNN baseline

A CRNN over 64-bin log-mel features (16 kHz mono, 10 s windows, 50 frames/s): four frequency-only CNN blocks, a bidirectional GRU and seven frame-level class outputs, trained with masked BCE. Predictions are decoded with a global threshold, median smoothing and same-class gap merging. Training uses the verified-timestamp strong-label clips with an 80/10/10 split.

| Run | Clips | Seed | Held-out event F1 | Held-out Dice | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| CRNN v1 | 11,111 | 42 | 0.183 | 0.515 | 0.349 |
| Official-package rerun | 11,101 | 43 | 0.178 | 0.512 | 0.345 |

These are local proxy scores computed with `sed_eval`, not leaderboard scores. The rerun reproduces the original result. Both runs fail to detect `singing_music` and `appliance_machine` at the single global threshold, so class-aware thresholds and pretrained frame-level representations are the obvious next step. Details are in [EXPERIMENT_COMPARISON.md](track1_results/official_strong_crnn_v1/EXPERIMENT_COMPARISON.md). Codabench submission files for the single CRNN and a 50/50 CRNN ensemble are under [codabench/](codabench) and [track1_results/ensemble_crnn_50_phase1/](track1_results/ensemble_crnn_50_phase1).

### Track 2: pretrained GTCRN enhancement

A control model, a tiny STFT-mask network trained on mixtures simulated from only 100 gold clips, improves SI-SDR on 50 organiser validation pairs by just 0.57 dB. Pretrained [GTCRN](https://github.com/Xiaobin-Rong/gtcrn) checkpoints work much better. On 695 validation pairs:

| Checkpoint | Input SI-SDR | Output SI-SDR | Improvement |
| --- | ---: | ---: | ---: |
| GTCRN trained on DNS3 (blend 1.0) | -0.33 dB | 9.47 dB | **+9.79 dB** |
| GTCRN trained on VCTK (best blend 0.5) | -0.33 dB | 0.15 dB | +0.48 dB |

The final submission contains 3,178 enhanced WAVs, audited for missing, extra and unreadable files, with transcripts from the mandated SraVaani ASR model. Results are in [track2_results/](track2_results).

## Repository layout

The directory names follow the compute nodes the work was run on, so the scripts keep working as written.

| Path | Contents |
| --- | --- |
| `track1/` | Track 1 pipeline: data download, audit, preparation, training (`src/`), decoding, evaluation, Codabench packaging, and the CPU Track 2 control experiment |
| `track1_results/` | Track 1 results: logs, training histories, evaluation JSON, threshold search, splits, validation sweeps and submissions |
| `track2/` | Track 2 GTCRN enhancement, evaluation and submission packaging |
| `track2_results/` | Track 2 results, logs and audit for the control run and the GTCRN submission |
| `scripts/` | Exploratory data analysis and a class-agnostic energy-detector baseline |
| `EDA/` | Dataset statistics: events, categories, languages, states and annotation tiers |
| `codabench/` | Track 1 predictions and submission archives |
| `poster/` | IndoML 2026 poster (PDF), with a QR code to the [project page](https://pratyusha-code.github.io/projects/indoml2026/); `poster/source/` regenerates it |
| `*.pdf` | Competition guide, pretrained-model shortlist and the Track 1 final report (regenerate with `track1/make_final_results_report.py`) |

## Reproducing

1. Install the dependencies: `pip install -r requirements.txt`.
2. Authenticate with Hugging Face (`hf auth login`) and download the dataset with `track1/download_dataset.sh`.
3. Follow [track1/STEP_BY_STEP.md](track1/STEP_BY_STEP.md) for the Track 1 steps: audit, split, precompute, overfit-10 check, then train.
4. Run Track 2 with the scripts in `track2/` and a GTCRN checkpoint.

The shell scripts use `/path/to/work_dir` as the working root and a conda environment named `indoml`. Change the `BASE`/`ROOT` variables at the top of each script to match your setup.

## Checkpoints

Trained weights are attached to the [Releases](../../releases) page, not committed:

- the Track 1 CRNN checkpoints (seed 42 and the official-package rerun)
- the Track 2 control STFT-mask model

The pretrained GTCRN weights are not redistributed. Get them from the [GTCRN repository](https://github.com/Xiaobin-Rong/gtcrn).

## Not included

- The final Track 2 submission archive (about 1 GB of enhanced audio) and its transfer chunks.
- ASR transcripts and any audio, which derive from the dataset. Obtain the data from the dataset page above under its own terms.
- Machine-specific login and transfer scripts.

## Authors

- [Pratyusha Mitra](https://github.com/pratyusha-code), IIIT Hyderabad
- [Seshadri Mazumder](https://github.com/seshadri-c), IIIT Hyderabad

## License

The code is released under the MIT License (see `LICENSE`). The competition data and the pretrained GTCRN model keep their own licences.
