# Datathon@IndoML 2026 — Competition and Experiment Guide

Last checked: 16 August 2026 (IST)

## Quick summary

The challenge is **noise-event detection and removal in real-world Indic speech** using a curated subset of the Vaani corpus. You may enter either track independently or enter both:

1. **Track 1 — Detection:** locate noise events in an audio clip and predict their onset and offset times.
2. **Track 2 — Removal:** use audio plus detected event intervals to suppress noise while preserving speech.

The training release contains **90,637 clips, about 154.6 hours and 17.7 GB**. A separate **10-hour, speaker-disjoint gold test set** is held out.

## Official links

- Competition page: https://indoml.in/datathon/
- Registration: https://docs.google.com/forms/d/e/1FAIpQLSc2krVKzuKAiqB0iie9cKj_Ro1lu8keujwwFHTmCKywL9aTWQ/viewform
- Track 1: https://www.codabench.org/competitions/17825/
- Track 2: https://www.codabench.org/competitions/17833/
- Dataset: https://huggingface.co/datasets/ARTPARK-IISc/Vaani-Noise-Event-Dataset
- Vaani paper: https://arxiv.org/abs/2603.28714
- Questions: datathon@indoml.in

Note: at the time of checking, the public Track 2 Codabench URL returned a 404, while the competition website still linked to it. Check again after signing in or contact the organizers if it remains unavailable.

## The task

### Track 1: noise-event detection

**Input:** a real-world Indic speech recording.

**Output:** noise-event onset/offset intervals for every test clip, submitted as `predictions.jsonl`.

The public competition page illustrates events as objects such as:

```json
{"onset": 1.24, "offset": 3.81}
```

The exact JSONL envelope, filename key, category requirement, numeric precision, and packaging rules must be copied from the Codabench submission instructions or starter kit. Do not infer them from the illustration.

**Metrics:**

- Event-based F1: a prediction is correct when its temporal extent overlaps the ground truth within the published tolerance of ±20% of event duration.
- Segment Dice: `2 * |prediction ∩ ground truth| / (|prediction| + |ground truth|)`.
- Initial score: equal-weight average of F1 and Dice.

### Track 2: noise-event removal

**Input:** an audio clip plus noise-event intervals (Track 1 output is intended to condition this stage).

**Output:** one enhanced **16 kHz mono WAV** per test clip, retaining the original filename.

**Metrics:**

- SI-SDR: scale-invariant signal-to-distortion ratio against a synthetic clean reference.
- ΔWER: `WER(noisy) - WER(enhanced)` using a frozen multilingual Indic ASR model; higher is better.
- Initial score: equal-weight average of SI-SDR and ΔWER.
- PESQ: applied only to the initial top five entries.

After metric ranking, experts apply a novelty factor to the top five in each track. Prize-eligible teams must release code and document pretrained dependencies.

## Dataset

### Annotation tiers

| Tier | `annotationQuality` | Clips | Hours | Labels |
|---|---|---:|---:|---|
| Gold | `verified_timestamps` | 11,111 | 21.8 | Verified onset/offset boundaries |
| Silver | `unverified_timestamps` | 61,642 | 100.3 | Timestamped, not agreement-verified |
| Bronze | `no_timestamps` | 17,884 | 32.4 | Clip-level tags only; no boundaries |
| Total | — | 90,637 | 154.6 | — |

The main modelling challenge is to exploit all three tiers without allowing noisy silver/bronze supervision to reduce temporal precision.

### Fields

- `audio`: audio recording
- `imageFileName`: image prompt shown during recording
- `state`, `district`: collection location
- `duration`: clip duration in seconds
- `language`: spoken language
- `annotationQuality`: one of the three tiers above
- `isTranscriptionAvailable`: whether a manual transcript exists
- `transcript`: text with inline noise tags such as `<horn>...</horn>`
- `NoiseCategory`: list of top-level categories in the clip
- `NoiseSubCategoryTimeStamp`: list of event objects containing `category`, `tag`, `start`, and `end`

`start` and `end` are seconds relative to the beginning of the clip. Clips may contain multiple, overlapping events.

### Seven top-level noise categories

1. `animal`: barking, mooing, bird/insect sounds, cats, hens, goats
2. `vehicle_traffic`: horns, engines, motorbikes, sirens, trains, traffic
3. `baby_child`: crying, babbling, yelling, playing, laughter
4. `singing_music`: background music, singing, instruments, prayer/devotional audio
5. `phone_signal_alarm`: ringtones, beeps, alarms, sirens, bells, doorbells
6. `appliance_machine`: fans, mixers, TVs, microphones, typing, clocks, machinery
7. `human_non_speech`: breathing, lip smacks, coughs, sneezes, snoring, throat clearing

### Access

The Hugging Face repository is gated: log in, accept its conditions, and agree to share contact information. Its card suggests:

```python
from datasets import load_dataset

ds = load_dataset("ARTPARK-IISc/Vaani-Noise-Event-Dataset")
print(ds)
```

The dataset license shown on its page is **CC BY 4.0**.

## Experimental protocol

### 1. Establish a trustworthy local validation set

- Begin with gold data only.
- Split by speaker if a speaker identifier is available after download. If not, inspect metadata for a stable source/recording ID and group by it. Never randomly split segments from the same recording context across train and validation.
- Stratify as far as practical by language, category, state, event duration, and multi-event status.
- Freeze this split before model iteration.
- Report aggregate and per-language/per-category F1, Dice, false-positive duration, and false-negative duration.
- Reimplement the organizer metric exactly when the evaluation script becomes available. Until then, label local F1 as an approximation.

### 2. Data audit before training

Produce tables/plots for:

- sample rate, channels, duration, clipping, silence, and corrupt files;
- counts and total event duration by tier/category/language;
- event-duration and event-to-clip-duration distributions;
- overlapping, zero-length, reversed, duplicate, and out-of-range intervals;
- transcript availability and tag vocabulary;
- distribution differences between gold and silver.

Clamp only clearly invalid boundaries for training and keep an audit log. Do not silently rewrite annotations.

### 3. Track 1 baseline

Frame the problem as framewise binary sound-event detection first, because the official output appears to require event intervals rather than category labels.

Suggested baseline:

- resample consistently (commonly 16 kHz; verify native data first);
- compute log-mel spectrograms, e.g. 25 ms window, 10 ms hop, 64–128 mel bins;
- use a CRNN: convolutional frontend + bidirectional GRU/Transformer temporal layer;
- train on gold with BCE or focal loss plus Dice loss;
- convert frame probabilities to intervals using a validation-tuned threshold, median filtering, minimum event duration, and short-gap merging;
- save raw frame scores so post-processing can be tuned without retraining.

Also benchmark a pretrained audio encoder (for example BEATs, AudioMAE, PaSST, or PANNs) with a lightweight temporal head. Confirm each model/data license before use.

### 4. Use silver and bronze safely

Run controlled ablations:

| Experiment | Gold | Silver | Bronze | Purpose |
|---|---:|---:|---:|---|
| G0 | ✓ |  |  | reproducible baseline |
| G1 | ✓ | low weight |  | test noisy timestamp benefit |
| G2 | ✓ | confidence-filtered |  | reduce silver label noise |
| G3 | ✓ | ✓ | weak labels | multiple-instance learning |
| G4 | ✓ | teacher pseudo-labels | teacher pseudo-labels | semi-supervised training |

Practical options:

- weight gold loss `1.0` and tune silver weight (for example `0.1–0.7`) only on gold validation;
- train a gold teacher, score silver boundaries, and retain or reweight confident examples;
- treat bronze as weakly labelled bags: pool frame logits to clip-level category/presence targets;
- use mean-teacher consistency under waveform/spec augmentations;
- fine-tune the final model on gold after mixed-tier pretraining.

### 5. Track 1 error analysis and improvement

- Tune onset and offset thresholds separately if boundary bias is systematic.
- Test multi-scale temporal features for very short impulses versus long music/appliance events.
- Measure whether language/location metadata helps or merely learns shortcuts; the main model should remain robust when metadata is missing.
- Add realistic augmentation: gain, room impulse responses, time masking, frequency masking, and background mixing. Avoid transforms that invalidate timestamps unless labels are transformed identically.
- Consider a class-aware auxiliary head even if submission is class-agnostic; category supervision can improve representations.
- Ensemble models by averaging calibrated frame probabilities before interval extraction.

### 6. Track 2 baseline

Start with two references:

- **Identity baseline:** return the noisy input unchanged. This exposes whether an enhancer damages ASR or speech quality.
- **Masking baseline:** attenuate only predicted intervals with short fades. It may sound crude but tests the value of detection conditioning.

Then train a waveform or time-frequency mask model using synthetic pairs. Suitable starting families include Conv-TasNet/DPRNN, DCCRN, Demucs, or a compact U-Net. The training data does not appear to provide paired clean speech directly, so construct pairs carefully:

1. identify relatively clean Vaani speech or use permitted public clean Indic speech;
2. extract/collect noise segments by category;
3. mix at varied SNRs, gains, positions, overlaps, and room responses;
4. retain clean target, mixture, and exact event mask;
5. train the enhancer using oracle intervals first;
6. later replace oracle intervals with out-of-fold Track 1 predictions to match test conditions.

Do not train Track 2 only with perfect intervals: that creates a train/test mismatch. Randomly jitter, merge, drop, and add intervals to simulate detector errors.

### 7. Track 2 losses and evaluation

Combine objectives rather than optimizing a single signal metric:

- SI-SDR or waveform L1;
- multi-resolution STFT loss;
- event-local suppression loss inside detected intervals;
- preservation/identity loss outside intervals;
- optional frozen-ASR feature or CTC consistency loss, if rules and compute permit.

Evaluate:

- SI-SDR improvement and speech-quality proxies;
- WER before/after enhancement, overall and by language;
- performance with oracle, predicted, jittered, and missing intervals;
- non-event speech distortion;
- output sample rate, mono channel count, duration, filename, NaNs, clipping, and peak amplitude.

The official frozen ASR identity is promised publicly but was not named on the main page when checked. Use a multilingual Indic ASR proxy locally, then reproduce the official setup as soon as it is published.

### 8. High-value combined experiments

1. **Joint detector-enhancer training:** allow enhancement loss to refine the event representation.
2. **Soft conditioning:** send frame probabilities, not only hard intervals, to the enhancer.
3. **Uncertainty-aware removal:** suppress less aggressively near uncertain boundaries.
4. **Category-aware suppression:** condition enhancement behavior on predicted noise type.
5. **Speech-preservation gate:** force identity behavior outside predicted regions.
6. **Cross-lingual fairness:** balanced sampling and worst-language model selection, not only global averages.
7. **Self-supervised pretraining:** use unlabelled/bronze Vaani audio, then fine-tune with tier-aware supervision.

These are also plausible novelty contributions, but novelty should be backed by ablations and a clear hypothesis.

## Recommended execution order

### Phase A — setup and audit

- Register for the datathon and both Codabench tracks.
- Accept dataset access terms and download the data.
- Save the official evaluation scripts and submission samples unchanged.
- Create a data manifest and audit report.
- Freeze grouped train/validation splits and random seeds.

### Phase B — Track 1

- Implement metric tests and an oracle-perfect prediction test.
- Train gold-only CRNN baseline.
- Tune interval post-processing.
- Add pretrained encoder baseline.
- Add silver, then bronze, one controlled change at a time.
- Ensemble only after individual gains are understood.

### Phase C — Track 2

- Score identity and interval-masking baselines.
- Build synthetic paired mixtures.
- Train with oracle event masks.
- Train/evaluate with out-of-fold predicted masks.
- Add ASR/preservation loss and robustness to interval errors.

### Phase D — submission and report

- Run a clean, containerized inference pass from raw test input.
- Validate every output against the official schema.
- Submit early enough to diagnose packaging problems.
- Record code commit, config, seed, model checksum, data version, and leaderboard result.
- Prepare code release, dependency/model licenses, method description, ablations, fairness breakdown, and compute disclosure.

## Experiment log template

| Run | Hypothesis/change | Data tiers | Model | Post-processing | Seed | F1 | Dice | SI-SDR | ΔWER | Notes |
|---|---|---|---|---|---:|---:|---:|---:|---:|---|
| 001 | Gold-only baseline | G | CRNN | default | 42 | | | | | |

Change one major variable per run. Keep both the best checkpoint and the exact inference configuration; post-processing is part of the model.

## Submission checklist

### Track 1

- exact `predictions.jsonl` schema from Codabench;
- one entry per required clip, no duplicates or missing files;
- finite numeric onset/offset values in seconds;
- `0 <= onset < offset <= clip duration`;
- sorted events and correct overlap handling;
- correct archive root (no accidental parent directory);
- passes the official scorer locally if supplied.

### Track 2

- exact original filenames;
- one WAV per required clip;
- 16 kHz, mono, expected PCM encoding;
- same duration/alignment as input unless rules say otherwise;
- no NaNs, clipping, empty output, or hidden extra files;
- correct archive structure.

## Dates, eligibility, and rules

- Registration opened: **1 August 2026**.
- Competition launched: **15 August 2026**.
- Final submission deadline: **TBA**.
- Results: **TBA**.
- Presentation: the page lists **18–21 December 2026**, although its footer separately says **18–20 December 2026**; confirm with organizers.
- Deadlines are stated as **12:00 noon IST**.
- Students and early-career professionals are welcome.
- Each team must include at least one member affiliated with an Indian university or research institution.
- No team-size restriction is stated; a participant may join only one team.
- Public, proprietary, or closed-source models and additional data/augmentation are allowed according to the FAQ, but document licenses and dependencies.
- Top teams are invited to present, and code release is required for prize eligibility.

## Important unknowns to verify before serious training

1. Exact Track 1 JSONL schema and whether event categories must be predicted.
2. Official scoring implementation, event matching rule, and tie-breaking.
3. Exact normalization used to average different Track 2 metrics.
4. Official frozen multilingual Indic ASR model and text normalization.
5. Track 2 starter kit/access and expected WAV encoding/archive format.
6. Daily submission limits, leaderboard split, final-submission selection rules, and team-merger deadline.
7. Final deadline, prize distribution, travel support, and authoritative conference dates.

Treat the official Codabench rules and starter kits as authoritative whenever they differ from this summary.

