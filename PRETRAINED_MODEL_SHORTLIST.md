# Pretrained-model shortlist for Vaani Track 1

The target is class-agnostic event localization in speech recordings, so models
with temporally resolved embeddings are more useful than clip-only audio
classifiers. Priority also reflects the available four GTX 1080 Ti GPUs (11 GB
each).

## Recommended order

1. **ATST-Frame with the ATST-SED fine-tuning recipe** — the closest match to
   this task. ATST-Frame was designed for frame-level representations, and the
   official ATST-SED implementation targets strongly labelled plus additional
   unlabelled SED data. Start by freezing the encoder and training a small
   frame head; then unfreeze upper blocks at a low learning rate. Official code:
   <https://github.com/Audio-WestlakeU/ATST-SED>

2. **WavLM Base+ with a frame-level BiGRU/temporal-convolution head** — highly
   relevant because Vaani clips are speech-first recordings. WavLM consumes
   16 kHz waveforms and exposes layer-wise frame representations. It is also the
   encoder used by the competition repository's newer Track 1 baseline. Use
   Base+ rather than Large on 11 GB GPUs, initially freeze the convolutional
   frontend, and learn a weighted layer sum. Official implementation:
   <https://github.com/microsoft/unilm/tree/master/wavlm>

3. **BEATs** — strong AudioSet-pretrained acoustic-event representations and a
   natural choice for animal, traffic, alarms, music, and appliance sounds. Add
   a temporal head rather than pooling to one clip vector. Start with BEATs
   Iter3/Base and gradient accumulation. Official implementation and weights:
   <https://github.com/microsoft/unilm/tree/master/beats>

4. **M2D / M2D-CLAP (2025 checkpoint)** — the official project explicitly
   recommends its 2025 checkpoint for audio tagging and SED and exposes
   frame-level features. It is attractive for AudioSet-like event categories;
   the finer-time variant is preferable for sub-second boundaries. Official
   implementation: <https://github.com/nttcslab/m2d>

5. **Pretrained SED Audio Spectrogram Transformer / MAT-SED** — directly aimed
   at frame-level SED and useful as an ATST comparison. The official
   PretrainedSED repository implements effective AST pretraining for SED:
   <https://github.com/fschmid56/PretrainedSED>

6. **HTS-AT** — a hierarchical Swin-style audio transformer that supports sound
   classification and detection. It is older than the top recommendations but
   provides multiscale time-frequency features and manageable model sizes.
   Official implementation:
   <https://github.com/RetroCirce/HTS-Audio-Transformer>

7. **Audio-MAE / AudioMAE++** — useful masked-spectrogram pretrained encoders,
   but the original repositories are more oriented toward clip-level transfer
   and require more adaptation for precise boundaries than ATST. Official code:
   <https://github.com/facebookresearch/AudioMAE> and
   <https://github.com/SarthakYadav/audiomae-plusplus-official>

8. **CED-mini/small** — efficient AudioSet audio-tagging encoders and practical
   on 11 GB cards. They are good auxiliary encoders or ensemble members, but
   their published interface is clip classification, so localization requires
   exposing patch tokens or sliding-window inference. Official code:
   <https://github.com/RicherMans/CED>

## Proposed experiment ladder

1. Evaluate the current CRNN on the official 2,501-clip labelled validation set
   using the exact class-agnostic competition metric and sweep threshold,
   median width, minimum duration, and merge gap.
2. ATST-Frame frozen encoder + lightweight frame head.
3. ATST-Frame partial fine-tuning + class-balanced sampling/focal or asymmetric
   loss + class-specific thresholds.
4. WavLM Base+ frozen/partial fine-tuning with the same decoder and splits.
5. Ensemble calibrated ATST and WavLM frame probabilities.
6. Use Silver/Bronze data through mean-teacher pseudo-labeling only after the
   Gold pretrained baselines are stable.

For fair comparison, every pretrained experiment should reuse the same saved
seed-43 split and report event F1, Dice, combined mean, per-class F1, parameter
count, peak GPU memory, and inference time.
