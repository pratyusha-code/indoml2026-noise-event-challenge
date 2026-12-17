# IndoML 2026 poster: source

Regenerates `IndoML2026_Poster_36x48.pdf` (36 x 48 in, portrait, single page, vector, ~0.2 MB).

## Run

```bash
pip install -r requirements.txt     # matplotlib, numpy, Pillow
python3 make_poster.py              # writes IndoML2026_Poster_36x48.pdf next to the script
python3 make_poster.py preview.png  # optional: also writes a small PNG preview
```

Works offline: the two logos are bundled in `assets/`, and the only data file is `data/per_class_f1.json`.
Requires the font DejaVu Sans (ships with matplotlib) and, for the italic title, Georgia
(macOS/Windows). On Linux, change `family="Georgia"` in the title line to `"DejaVu Serif"`.

## Files

| Path | What it is |
|---|---|
| `make_poster.py` | The whole poster: layout, text, charts, diagrams |
| `assets/iiith.jpg`, `assets/indoml.png` | Logos (from iiit.ac.in and indoml.in) |
| `data/per_class_f1.json` | Per-class test F1 of CRNN v1 (from `track1_results/reports/crnn_v1/evaluation.json`) |
| `requirements.txt` | Python dependencies |

## Things you may want to edit (all near the top of `make_poster.py`)

- `TITLE`, `SUBTITLE`, `AUTHORS`, `AFFIL`, `EVENT`: header text
- `NAVY`: header/footer colour (currently deep purple `#2e1065`); `TEAL`, `BLUE`, `ORANGE`: section colours
- Logo badges: the two `badge(...)` calls (x, y, width, height in inches)
- Section text: the `para(...)` calls in each numbered section; width is characters per line
- `BODY`: base font size in points (28)

Layout is in inches on a 36 x 48 canvas (`W`, `H`); each section is drawn top-down and its white card is
drawn after the content so it fits the height. Cards end at y = 46.3 in; the footer starts at 47 in.

## Where the numbers on the poster come from

| Poster content | Source in this repository |
|---|---|
| Tier hours, class counts | `EDA/annotation_tiers.csv`, split counts in `Track1_Baseline_V1_Final_Report.pdf` |
| Track 1 table/chart (F1, Dice) | `track1_results/official_validation/*_sweep_results.json` (organizer v3 definitions, 2,501 validation clips) |
| Per-class F1 | `data/per_class_f1.json` |
| Track 2 SI-SDR vs alpha | `track2_results/submissions/phase2_r2_gtcrn/results.json` (695 pairs) |
| Control mask-net result | `track2_results/r1_official_stft_mask_cpu_tiny/validation_results.json` |
| Submission audit (3,178 files) | `track2_results/submissions/phase2_r2_gtcrn/submission_audit.json` |

Most chart values are typed directly into `make_poster.py` (e.g. the `systems` list in section 3 and the
`dns` / `vctk` lists in section 5). If you rerun an experiment, update those lists.

## Printing

Page size is exactly 36 x 48 in. Print at 100% (actual size), not "fit to page".
