# Video QC + Caption Toolkit

Hard-stop preflight QC for short-form video: ffmpeg + numpy + Pillow only.

An installable, tested package that fails closed: missing inputs,
unmeasurable loudness, or missing required captions are a FAIL, never a
silent pass. Includes keyframe-crossfade **ghost detection** for
overlapping-keyframe renders, frame/visual audits, loudness spec checks,
and caption timing checks.

## Install

```bash
pip install .            # provides `video-qc` CLI
# or without installing:
PYTHONPATH=src python3 -m video_qc.cli --help
```

Requires `ffmpeg`/`ffprobe` on PATH.

## Use

```bash
# Full hard-stop preflight (the gate). FAIL exit 1, WARN exit 3.
video-qc check final.mp4 --captions captions.ass \
    --reference words-stable-perline.json \
    --require-captions --json qc-report.json

video-qc ghost final.mp4        # crossfade ghost/overlap only
video-qc frame-audit final.mp4  # flat bands + static overlay
video-qc visual final.mp4       # motion thirds / frozen / black / pops
video-qc loudness final.mp4     # spec + -14 LUFS / peak <= -1 dBTP
video-qc captions captions.ass --reference words.json
```

WARN blocks unless `--allow-warn "<written justification>"` (recorded
in the JSON report). FAIL can never be allowed. Missing input, missing
captions under `--require-captions`, or unmeasurable loudness = FAIL,
never a silent pass. Exit 2 = unreadable input.

## Checks and locked thresholds

| Check | Rule | Source |
|---|---|---|
| spec | 1080×1920, 48 kHz audio (FAIL), fps 30 / mono / <3 Mbps (WARN) | qc_gate.py |
| loudness | integrated −14 ±1.5 LUFS (WARN; FAIL with `--strict-loudness`), true peak ≤ −1 dBTP (FAIL) | checklist §4 |
| frame_audit | flat row/col bands >25% FAIL; static detailed overlay WARN | frame_audit.py |
| visual_review | frozen ≥1.5 s WARN, still >90% FAIL, black >50% FAIL / >5% WARN, dead motion-third WARN, pops WARN | visual_review.py + black |
| ghost | blend-fit midpoint detection; event ≥3 sampled frames (0.25 s @12 fps) FAIL (shortform profile; WARN generic) | NEW 2026-12-19 |
| captions | 1 word/caption, monotonic, no overlap, hold ≥120 ms (FAIL); >30 cps WARN | checklist §2 |
| caption timing | vs reference alignment: mean \|Δ\| >80 ms or median >120 ms = INSPECT (WARN) | caption_qc.py |

Ghost method: a crossfade frame is a convex blend α·A+(1−α)·B of its
transition endpoints; real motion is not. Least-squares α fit at
sampled midpoints, two tiers: fast crossfade (±2/±4 frames @12 fps,
residual ≤12%, double-edge union signature) and slow segment-long
dissolve (±8/±12 frames, residual ratio ≤0.50 — calibrated on a flagged crossfaded sample vs a clean hard-cut sample:
33% vs 1% of midpoints under threshold at k=8). See
`src/video_qc/ghost.py`. Frame extraction is a rawvideo pipe (no temp PNGs).

Honest limits: PASS is not a visual pass (a contact-sheet / small-size muted
read is still recommended); caption PASS does not prove <80 ms intra-line
sync; thresholds are tuned for 1080x1920 short-form and may need adjustment
for other formats.

## Tests

Synthetic fixtures generated with ffmpeg lavfi (ghosted vs clean cut vs
motion, loud/quiet/hot-peak, frozen/black, flat bands, good/bad ASS,
alignment deltas, CLI exit codes):

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v
```

## Status

Early-stage (v0.1.x). Thresholds are opinionated defaults for short-form
vertical video; treat WARN/FAIL as a prompt to inspect, not ground truth.

## Licence

MIT — see `LICENSE`.
