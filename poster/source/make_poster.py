#!/usr/bin/env python3
"""IndoML 2026 poster: 36 x 48 in portrait, single-page vector PDF."""
import json, textwrap, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch
from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "IndoML2026_Poster_36x48.pdf"
PREVIEW = sys.argv[1] if len(sys.argv) > 1 else None

# ---- editable header text -------------------------------------------------
TITLE = "Detecting and Removing Noise Events in Real-World Indic Speech"
SUBTITLE = ("A gold-supervised CRNN ensemble for event detection (Track 1) and a pretrained "
            "GTCRN enhancer for noise removal (Track 2)")
AUTHORS = "Pratyusha Mitra, Seshadri Mazumder"          # <- add co-authors here, e.g. "A. Name, B. Name"
AFFIL = "IIIT Hyderabad, Hyderabad, India"   # <- replace with real affiliation
EVENT = "Datathon@IndoML 2026  |  Tracks 1 & 2  |  ARTPARK-IISc Vaani Noise-Event Dataset"

# ---- palette ----------------------------------------------------------------
NAVY, TEAL, ORANGE, GREY = "#2e1065", "#0f766e", "#d9480f", "#475569"
LIGHT, CARD, RULE = "#f1f5f9", "#ffffff", "#cbd5e1"
BLUE, PURPLE = "#2563eb", "#7c3aed"

W, H = 36.0, 48.0
CARD_END = 45.3          # bottom edge of the section cards (in)
FOOT_Y = 45.75           # top of the footer band (in)
PROJECT_URL = "https://pratyusha-code.github.io/projects/indoml2026/"
plt.rcParams["font.family"] = "DejaVu Sans"
fig = plt.figure(figsize=(W, H))
bg = fig.add_axes([0, 0, 1, 1]); bg.set_xlim(0, W); bg.set_ylim(H, 0); bg.axis("off")
bg.add_patch(Rectangle((0, 0), W, H, color=LIGHT, zorder=0))

BODY = 28
LH = BODY * 1.42 / 72  # line height in inches


def txt(x, y, s, size=BODY, color="#111827", weight="normal", ha="left", va="top", **kw):
    return bg.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=5, **kw)


def para(x, y, s, width, size=BODY, bullet=False, color="#111827", gap=0.18):
    """Wrapped paragraph; returns new y. width = characters per line."""
    lh = size * 1.42 / 72
    lines = textwrap.wrap(s, width=int(width*1.28), subsequent_indent="   " if bullet else "")
    for i, ln in enumerate(lines):
        pre = "• " if (bullet and i == 0) else ""
        txt(x, y, pre + ln, size=size, color=color)
        y += lh
    return y + gap


def heading(x, y, w, s, color=TEAL):
    bg.add_patch(Rectangle((x, y), w, 1.05, color=color, zorder=4))
    txt(x + 0.4, y + 0.52, s, size=40, color="white", weight="bold", va="center")
    return y + 1.05 + 0.4


def card(x, y0, y1, w):
    bg.add_patch(FancyBboxPatch((x, y0), w, y1 - y0, boxstyle="round,pad=0,rounding_size=0.25",
                                fc=CARD, ec=RULE, lw=2, zorder=1))


def axes_in(x, y, w, h):
    return fig.add_axes([x / W, (H - y - h) / H, w / W, h / H])


def style(ax, size=22):
    ax.tick_params(labelsize=size, length=6, width=2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_linewidth(2)


# ============================ HEADER =========================================
bg.add_patch(Rectangle((0, 0), W, 6.3, color=NAVY, zorder=2))
bg.add_patch(Rectangle((0, 6.3), W, 0.2, color=ORANGE, zorder=2))
txt(W / 2, 0.4, TITLE, size=66, color="white", weight="bold", ha="center", family="Georgia", style="italic")
txt(W / 2, 1.6, SUBTITLE, size=34, color="#e2e8f0", ha="center")
txt(W / 2, 2.55, AUTHORS, size=52, color="#fbbf24", weight="bold", ha="center")
txt(W / 2, 3.8, AFFIL, size=36, color="white", ha="center")
txt(W / 2, 4.85, EVENT, size=32, color="#d8c7f5", ha="center")

# ---- logos (white badges so they stay legible on the dark header) ----
from PIL import ImageChops
def _crop_white(p):
    im = Image.open(p).convert("RGB"); bgc = Image.new("RGB", im.size, (255, 255, 255))
    bbox = ImageChops.difference(im, bgc).point(lambda v: 255 if v > 18 else 0).getbbox(); return im.crop(bbox)
LOGOS = HERE / "assets"
def badge(img_path, x, y, w, h, pad=0.28):
    bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.3", fc="white", ec="#e9d5ff", lw=3, zorder=3))
    im = _crop_white(img_path); ar = im.size[0] / im.size[1]
    iw, ih = w - 2 * pad, h - 2 * pad
    if iw / ih > ar: iw = ih * ar
    else: ih = iw / ar
    a_ = axes_in(x + (w - iw) / 2, y + (h - ih) / 2, iw, ih); a_.imshow(im); a_.axis("off")
badge(LOGOS / "iiith.jpg", 0.8, 2.35, 5.6, 3.35)
badge(LOGOS / "indoml.png", 29.6, 2.65, 5.6, 2.75)

LX, CW, RX = 0.9, 16.8, 18.3
TOP = 7.0

# ============================ LEFT COLUMN ====================================
# ---- 1. Task & data ----------------------------------------------------------
y = TOP
y0 = y
y = heading(LX, y, CW, "1  Task and data")
X = LX + 0.5
y = para(X, y, "Real-world Indic speech (Vaani corpus), two independent tracks:", 58, bullet=False)
y = para(X, y, "Track 1 (detection): predict onset/offset of every noise event in a clip. "
         "Scored by event-F1 (+/-20% tolerance) and segment Dice.", 56, bullet=True)
y = para(X, y, "Track 2 (removal): output enhanced 16 kHz mono WAVs. Scored by SI-SDR and "
         "delta-WER with a frozen Indic ASR.", 56, bullet=True)
y = para(X, y, "Training release: 90,637 clips, 154.6 h, 7 noise categories (animal, vehicle/traffic, "
         "baby/child, singing/music, phone/alarm, appliance/machine, human non-speech).", 56, bullet=True)
y += 0.1
ax = axes_in(X + 0.2, y, 7.1, 3.7)
hours = [("Gold\n(verified)", 21.8, TEAL), ("Silver\n(unverified)", 100.3, "#94a3b8"), ("Bronze\n(tags only)", 32.4, "#cbd5e1")]
ax.bar([a for a, _, _ in hours], [b for _, b, _ in hours], color=[c for _, _, c in hours])
for i, (_, v, _) in enumerate(hours):
    ax.text(i, v + 3, f"{v:.1f} h", ha="center", fontsize=24, fontweight="bold")
ax.set_ylim(0, 125); ax.set_ylabel("Hours", fontsize=24); style(ax, 21)
ax.set_title("Annotation tiers", fontsize=26, fontweight="bold")
ax2 = axes_in(X + 8.4, y, 7.5, 3.7)
cls = ["human\nnon-speech", "vehicle", "animal", "baby/\nchild", "phone/\nalarm", "music", "appli-\nance"]
ntrain = [7439, 3667, 2884, 1215, 517, 159, 89]
ax2.bar(range(7), ntrain, color=[TEAL] * 5 + [ORANGE] * 2)
ax2.set_xticks(range(7)); ax2.set_xticklabels(cls, fontsize=15)
ax2.set_yscale("log"); ax2.set_ylim(50, 20000); ax2.set_ylabel("Train events (log)", fontsize=22)
for i, v in enumerate(ntrain):
    ax2.text(i, v * 1.25, f"{v:,}", ha="center", fontsize=17)
style(ax2, 19); ax2.tick_params(axis="x", labelsize=15)
ax2.set_title("Gold split: 84-fold imbalance", fontsize=26, fontweight="bold")
y += 5.1
y = para(X, y, "Only the 11,111 gold clips (verified timestamps, 21.8 h) were used for supervised training.",
         58, bullet=True)
card(LX, y0, y + 0.1, CW); y += 0.6

# ---- 2. Track 1 method -------------------------------------------------------
y0 = y
y = heading(LX, y, CW, "2  Track 1 method: CRNN ensemble")
X = LX + 0.5
# pipeline boxes
steps = [("16 kHz mono\n10 s window", "#e0f2fe"), ("64-bin log-mel\n1x64x500", "#e0f2fe"),
         ("4x Conv-BN-ReLU\n16-32-64-128\nfreq-only pool", "#ccfbf1"), ("BiGRU\nhidden 128", "#ccfbf1"),
         ("7 frame\nprobabilities\n(50 fps)", "#fef3c7")]
bw, bh, gp = 2.7, 2.1, 0.5
for i, (s, c) in enumerate(steps):
    bx = X + i * (bw + gp)
    bg.add_patch(FancyBboxPatch((bx, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.18", fc=c, ec=GREY, lw=2, zorder=3))
    txt(bx + bw / 2, y + bh / 2, s, size=19, ha="center", va="center", weight="bold")
    if i < 4:
        bg.add_patch(FancyArrowPatch((bx + bw + 0.05, y + bh / 2), (bx + bw + gp - 0.05, y + bh / 2),
                                     arrowstyle="-|>", mutation_scale=34, color=GREY, lw=3, zorder=3))
y += bh + 0.35
# decode strip
bg.add_patch(FancyBboxPatch((X, y), 15.8, 1.3, boxstyle="round,pad=0,rounding_size=0.18", fc="#fee2e2", ec=GREY, lw=2, zorder=3))
txt(X + 7.9, y + 0.65, "Decode: threshold  →  median filter  →  merge gaps ≤ 100 ms  →  {onset, offset}",
    size=21, ha="center", va="center", weight="bold")
y += 1.3 + 0.35
y = para(X, y, "Masked BCE on 7 frame-level outputs; Adam 1e-3, early stopping. Fixed 80/10/10 gold split; "
         "overfit-10 sanity gate passed (F1 = 1.00) before full training.", 58, bullet=True)
y = para(X, y, "Two independently trained CRNNs (seed 42 on 11,111 clips, seed 43 on the official "
         "11,101-clip package) are averaged at the probability level.", 58, bullet=True)
y = para(X, y, "Decoder (threshold, median filter, min. duration) grid-searched on the organizer's validation "
         "set: 2,501 clips, 5,157 events, organizer scoring definitions.", 58, bullet=True)
card(LX, y0, y, CW); y += 0.6

# ---- 3. Track 1 results ------------------------------------------------------
y0 = y
y = heading(LX, y, CW, "3  Track 1 results (organizer validation)")
X = LX + 0.5
systems = [("CRNN v1\n(seed 42)", 0.2395, 0.5714), ("CRNN\n(seed 43)", 0.2505, 0.5558),
           ("Ens.\n25/75", 0.2661, 0.5722), ("Ens.\n50/50", 0.2596, 0.5871),
           ("Ens.\n75/25", 0.2522, 0.5869), ("Ens. 50/50\ntuned\ndecoder", 0.2430, 0.6124)]
axr = axes_in(X + 0.3, y + 0.1, 15.3, 3.9)
xs = np.arange(len(systems)); wd = 0.38
axr.bar(xs - wd / 2, [s[1] for s in systems], wd, color=BLUE, label="Event F1")
axr.bar(xs + wd / 2, [s[2] for s in systems], wd, color=ORANGE, label="Segment Dice")
for i, s in enumerate(systems):
    axr.text(i - wd / 2, s[1] + 0.012, f"{s[1]:.3f}", ha="center", fontsize=19, rotation=0)
    axr.text(i + wd / 2, s[2] + 0.012, f"{s[2]:.3f}", ha="center", fontsize=19)
axr.set_xticks(xs); axr.set_xticklabels([s[0] for s in systems], fontsize=17)
axr.set_ylim(0, 0.76); style(axr, 20)
axr.legend(fontsize=22, frameon=False, loc="upper left", ncol=2)
axr.axvspan(4.55, 5.45, color="#fef3c7", zorder=0)
y += 5.4
y = para(X, y, "Ensembling raises F1 + Dice from 0.811 (single CRNN) to 0.847; tuning the decoder "
         "(threshold 0.2, median 15) gives 0.856 for the 50/50 ensemble, our Phase-1 submission "
         "(5,517 test clips, 10,965 predicted events).", 58, bullet=True)
y += 0.05
axp = axes_in(X + 0.6, y + 0.7, 15.0, 3.3)
pc = json.load(open(HERE / "data/per_class_f1.json"))["per_class_f1"]
order = ["human_non_speech", "vehicle_traffic", "phone_signal_alarm", "animal", "baby_child", "singing_music", "appliance_machine"]
short = ["human\nnon-sp.", "vehicle", "phone/\nalarm", "animal", "baby/\nchild", "music", "appli-\nance"]
axp.bar(range(7), [pc[k] for k in order], color=[TEAL] * 5 + [ORANGE] * 2)
for i, k in enumerate(order):
    axp.text(i, pc[k] + 0.015, f"{pc[k]:.2f}", ha="center", fontsize=21)
axp.set_xticks(range(7)); axp.set_xticklabels(short, fontsize=19); axp.set_ylim(0, 0.95)
axp.set_ylabel("Event F1 (local test)", fontsize=21); style(axp, 19); axp.tick_params(axis="x", labelsize=19)
axp.set_title("Test F1 by class: rare classes are missed (music: 159, appliance: 89 train events)", fontsize=22, fontweight="bold", loc="left")
y += 4.4
y += 0.1
y = CARD_END
card(LX, y0, y, CW)
LEFT_END = y

# ============================ RIGHT COLUMN ===================================
y = TOP
y0 = y
y = heading(RX, y, CW, "4  Track 2 method: pretrained GTCRN", color=BLUE)
X = RX + 0.5
steps = [("Noisy WAV\n16 kHz mono", "#e0f2fe"), ("STFT\n512 / hop 256", "#e0f2fe"),
         ("GTCRN\nDNS3-pretrained\n~24 k params", "#dbeafe"), ("iSTFT\n+ RMS match\n+ peak limit", "#e0f2fe"),
         ("Enhanced\nPCM-16 WAV", "#fef3c7")]
for i, (s, c) in enumerate(steps):
    bx = X + i * (bw + gp)
    bg.add_patch(FancyBboxPatch((bx, y), bw, bh, boxstyle="round,pad=0,rounding_size=0.18", fc=c, ec=GREY, lw=2, zorder=3))
    txt(bx + bw / 2, y + bh / 2, s, size=19, ha="center", va="center", weight="bold")
    if i < 4:
        bg.add_patch(FancyArrowPatch((bx + bw + 0.05, y + bh / 2), (bx + bw + gp - 0.05, y + bh / 2),
                                     arrowstyle="-|>", mutation_scale=34, color=GREY, lw=3, zorder=3))
y += bh + 0.35
bg.add_patch(FancyBboxPatch((X, y), 15.8, 1.3, boxstyle="round,pad=0,rounding_size=0.18", fc="#ede9fe", ec=GREY, lw=2, zorder=3))
txt(X + 7.9, y + 0.65, "Submission = 3,178 WAVs + SraVaani-1.0 (frozen Indic ASR) transcripts",
    size=21, ha="center", va="center", weight="bold")
y += 1.3 + 0.35
y = para(X, y, "Compared two official pretrained GTCRN checkpoints (DNS3 and VCTK-DEMAND) on the organizer's "
         "695 paired synthetic validation clips, with a dry/wet blend alpha swept from 0 to 1.", 58, bullet=True)
y = para(X, y, "As a control we also trained a small STFT-mask network (2.4 M params) on simulated "
         "gold-speech + extracted-noise mixtures (CPU, 3 epochs). It gained only +0.57 dB on organizer data, "
         "because strict VAD filtering yielded just 3 clean noise segments from 100 clips.", 58, bullet=True)
y = para(X, y, "Output RMS is matched to the input and peaks are limited to 0.99 to protect downstream "
         "ASR; every file passes a format and filename audit (0 missing, 0 bad).", 58, bullet=True)
card(RX, y0, y, CW); y += 0.6

# ---- 5. Track 2 results -------------------------------------------------------
y0 = y
y = heading(RX, y, CW, "5  Track 2 results (organizer validation)", color=BLUE)
X = RX + 0.5
alphas = [0, 0.25, 0.5, 0.75, 1.0]
dns = [-0.325, 1.435, 3.720, 6.732, 9.468]
vctk = [-0.325, -0.006, 0.150, -0.016, -0.997]
axa = axes_in(X + 0.4, y + 0.1, 8.6, 5.6)
axa.plot(alphas, dns, "-o", color=BLUE, lw=5, ms=15, label="GTCRN (DNS3)")
axa.plot(alphas, vctk, "-s", color="#94a3b8", lw=5, ms=15, label="GTCRN (VCTK)")
axa.axhline(-0.325, color=ORANGE, ls="--", lw=3); axa.text(0.02, -1.5, "noisy input -0.33 dB", color=ORANGE, fontsize=19)
axa.annotate("9.47 dB", (1.0, 9.468), (0.62, 9.4), fontsize=24, fontweight="bold", color=BLUE,
             arrowprops=dict(arrowstyle="->", lw=3, color=BLUE))
axa.set_xlabel("Enhancement blend  α  (0 = noisy, 1 = fully enhanced)", fontsize=20)
axa.set_ylabel("Output SI-SDR (dB)", fontsize=22); axa.set_ylim(-2.5, 11.5)
axa.legend(fontsize=21, frameon=False, loc="upper left"); style(axa, 20)
# KPI cards
kx = X + 9.4
for j, (big, small, col) in enumerate([("+9.79 dB", "SI-SDR improvement\n(DNS3, α = 1)", BLUE),
                                        ("-0.33 → 9.47", "input → output\nSI-SDR (dB)", TEAL),
                                        ("+0.57 dB", "our small mask net\n(3-epoch CPU control)", GREY)]):
    by = y + 0.1 + j * 1.9
    bg.add_patch(FancyBboxPatch((kx, by), 6.4, 1.75, boxstyle="round,pad=0,rounding_size=0.18", fc="#f8fafc", ec=col, lw=3, zorder=3))
    txt(kx + 3.2, by + 0.52, big, size=34, ha="center", va="center", weight="bold", color=col)
    txt(kx + 3.2, by + 1.27, small, size=15.5, ha="center", va="center", color="#334155", linespacing=1.1)
y += 6.8
y = para(X, y, "The DNS3-pretrained GTCRN is monotonic in alpha and best at full strength (+9.79 dB); "
         "the VCTK-trained checkpoint barely helps on Vaani's real-world noise and hurts at alpha = 1.",
         58, bullet=True)
y = para(X, y, "Domain match of the pretraining noise (DNS3: diverse real noise) matters far more than model "
         "size: a 24 k-parameter pretrained model beats our task-specific 2.4 M-parameter model by >9 dB.",
         58, bullet=True)
y = para(X, y, "Phase-2 test: 3,178 clips enhanced and transcribed; ASR (delta-WER) is scored by the "
         "organizers, so we report SI-SDR only.", 58, bullet=True)
card(RX, y0, y, CW); y += 0.6

# ---- 6. Takeaways -------------------------------------------------------------
y0 = y
y = heading(RX, y, CW, "6  Takeaways, limitations, next steps", color=ORANGE)
X = RX + 0.5
y = para(X, y, "Takeaways", 58, size=32, color=ORANGE)
y -= 0.12
y = para(X, y, "Gold-only CRNN is a stable baseline (F1+Dice ~0.81 on organizer validation, reproduced "
         "across two seeds/data packages); probability-level ensembling and decoder tuning add +0.05.", 58, bullet=True)
y = para(X, y, "A pretrained speech enhancer transfers well to unseen Indic field recordings with no "
         "fine-tuning.", 58, bullet=True)
y = para(X, y, "Limitations", 58, size=32, color=ORANGE)
y -= 0.12
y = para(X, y, "Rare classes (music, appliance) get F1 = 0: unweighted loss, single global threshold.", 58, bullet=True)
y = para(X, y, "Track 2 enhancement is not yet conditioned on Track 1 intervals, and silver/bronze "
         "data were not used.", 58, bullet=True)
y = para(X, y, "Next steps", 58, size=32, color=ORANGE)
y -= 0.12
y = para(X, y, "Pretrained frame-level encoders (ATST-Frame, WavLM, BEATs) with class-aware loss and "
         "per-class thresholds.", 58, bullet=True)
y = para(X, y, "Teacher pseudo-labels on silver/bronze tiers; interval-conditioned, uncertainty-aware "
         "suppression that is gated to the detected events.", 58, bullet=True)
y = CARD_END
card(RX, y0, y, CW); y += 0.6

RIGHT_END = y

print("left end", LEFT_END, "right end", RIGHT_END, file=sys.stderr)

# footer band with a QR code to the project page
import segno
bg.add_patch(Rectangle((0, FOOT_Y), W, H - FOOT_Y, color=NAVY, zorder=2))
BADGE = 1.95
bx, by = W - 0.8 - BADGE, FOOT_Y + (H - FOOT_Y - BADGE) / 2
bg.add_patch(FancyBboxPatch((bx, by), BADGE, BADGE, boxstyle="round,pad=0,rounding_size=0.2",
                            fc="white", ec="white", zorder=3))
qr = segno.make(PROJECT_URL, error="m")
rows = [list(r) for r in qr.matrix]
n, quiet = len(rows), 3
mod = BADGE / (n + 2 * quiet)
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        if v:
            bg.add_patch(Rectangle((bx + (c + quiet) * mod, by + (r + quiet) * mod), mod, mod,
                                   fc="#111827", ec="none", lw=0, zorder=4))
txt(0.8, FOOT_Y + 0.35, "Scan for the project page: results, code and checkpoints",
    size=34, color="white", weight="bold")
txt(0.8, FOOT_Y + 1.05, "pratyusha-code.github.io/projects/indoml2026", size=30, color="#fbbf24")
txt(0.8, FOOT_Y + 1.75, "indoml.in/datathon  |  Codabench Track 1 #17825, Track 2 #17833  |  Data: ARTPARK-IISc/Vaani-Noise-Event-Dataset (CC BY 4.0)",
    size=22, color="#cbd5e1")

fig.savefig(OUT, format="pdf")
if PREVIEW:
    import os
    fig.savefig(PREVIEW, dpi=int(os.environ.get("PREVIEW_DPI", "40")))
print("wrote", OUT, OUT.stat().st_size / 1e6, "MB")
