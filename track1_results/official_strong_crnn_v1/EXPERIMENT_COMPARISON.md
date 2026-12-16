# Official strong-label CRNN rerun vs current CRNN v1

## Controlled settings

Both runs used the PDF baseline architecture and preprocessing: 16 kHz mono,
10-second pad/truncate, 64 log-mel bins, 1024-point FFT, 320-sample hop,
50 frames/s, four frequency-only CNN pooling blocks, a bidirectional GRU,
seven frame-level outputs, masked BCE, Adam, median filtering, and 100 ms
same-class gap merging.

The datasets are almost identical but not equal. The local official package has
11,101 clips. The earlier scratch extraction has 11,111 clips. A semantic audit
proved that all 11,101 local records are byte-for-byte and annotation-for-
annotation present in the earlier extraction; the earlier extraction contains
ten additional records.

Seed 42 was invalid for the 11,101-clip package because its test split contained
only eight `appliance_machine` events. Following the PDF, the rerun uses seed 43,
the first subsequent seed with at least ten events of every class in validation
and test. Consequently, held-out results are informative but not paired on the
same clips.

## Results

| Measurement | Current CRNN v1 (11,111; seed 42) | Official package rerun (11,101; seed 43) | Rerun delta |
|---|---:|---:|---:|
| All-zero event F1 | 0.000000 | 0.000000 | 0.000000 |
| Always-on event F1 | 0.015649 | 0.017308 | +0.001659 |
| Overfit-10 event F1 | 1.000000 | 0.970000 | -0.030000 |
| Best epoch | 18 | 20 | +2 epochs |
| Checkpoint validation F1 at 0.5 | 0.197704 | 0.203228 | +0.005523 |
| Checkpoint validation Dice at 0.5 | 0.478823 | 0.478797 | -0.000026 |
| Selected threshold | 0.30 | 0.30 | same |
| Tuned validation F1 | 0.191263 | 0.198771 | +0.007508 |
| Tuned validation Dice | 0.504425 | 0.504294 | -0.000131 |
| Tuned validation mean | 0.347844 | 0.351533 | +0.003689 |
| Held-out test F1 | 0.183157 | 0.178083 | -0.005073 |
| Held-out test Dice | 0.514737 | 0.512062 | -0.002675 |
| Held-out test mean | 0.348947 | 0.345072 | -0.003874 |

## Interpretation

The rerun is effectively tied with the current baseline. It improves the tuned
validation mean by 0.00369 but trails the held-out mean by 0.00387. Those changes
are too small to attribute to the ten-record difference because seed 43 creates
different validation and test clips. The useful conclusion is that the original
CRNN result is reproducible and stable around a 0.345--0.349 held-out proxy score.

Both runs fail to detect `singing_music` and `appliance_machine` at the selected
global threshold. The next improvement should therefore use pretrained frame-
level audio representations, class-aware sampling/loss, and class-specific
decoding thresholds rather than repeating the same randomly initialized CRNN.

