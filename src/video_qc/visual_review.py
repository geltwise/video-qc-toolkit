"""Motion thirds / frozen / black / pops review.

Extracted from master-video-production/scripts/visual_review.py motion
section (2026-12-18) + explicit black-frame detection. OCR/contact-sheet
pack stays in the original script (human judging aid, not a metric gate);
this module is the automatable gate part. Rain/camera motion can mask a
frozen character: WARN means look, PASS is not a visual pass.
"""
import numpy as np

from .probe import extract_gray
from .report import Check, PASS, WARN, FAIL, INFO

FPS = 12.0


def review_frames(F, fps=FPS, freeze_s=1.5, black_frac_fail=0.5):
    c = Check("visual_review")
    n, H, W = F.shape
    diff = np.abs(np.diff(F, axis=0))
    per = diff.mean(axis=(1, 2))
    med = float(np.median(per)) + 1e-6

    pops = [round(float((i + 1) / fps), 2)
            for i in np.where((per > 6 * med) & (per > 4))[0]]
    for t in pops[:20]:
        c.add(WARN, f"pop/cut at {t:.2f}s: pose snap or hard cut?")
    c.metrics["pops_s"] = pops

    chg = (diff > 8).mean(axis=(1, 2))
    still = chg < 0.0003
    freeze_frames = max(int(round(freeze_s * fps)), 2)
    freezes, run = [], 0
    for i, s in enumerate(still):
        run = run + 1 if s else 0
        if run == freeze_frames:
            freezes.append(round(float((i + 1) / fps), 2))
    for t in freezes:
        c.add(WARN, f"picture frozen ~{freeze_s}s ending near {t:.1f}s")
    c.metrics["freezes_end_s"] = freezes
    c.metrics["still_frame_frac"] = round(float(still.mean()), 4) if len(still) else 0.0
    if len(still) and still.mean() > 0.9:
        c.add(FAIL, f"picture still in {still.mean():.0%} of sampled frames: "
                    "held stills = failed episode")

    black = (F.mean(axis=(1, 2)) < 8) & (F.std(axis=(1, 2)) < 4)
    black_frac = float(black.mean())
    c.metrics["black_frame_frac"] = round(black_frac, 4)
    if black_frac > black_frac_fail:
        c.add(FAIL, f"{black_frac:.0%} black frames")
    elif black_frac > 0.05:
        c.add(WARN, f"{black_frac:.0%} black frames: deliberate beats or dead render?")
    else:
        c.add(PASS, f"black frames {black_frac:.1%}")

    thirds = [float((diff[:, :, k * W // 3:(k + 1) * W // 3] > 8).mean())
              for k in range(3)]
    c.metrics["motion_thirds_LCR"] = [round(v, 5) for v in thirds]
    top = max(thirds) if thirds else 0.0
    if top > 0.002:
        for name, v in zip(("left", "centre", "right"), thirds):
            if v < 0.1 * top:
                c.add(WARN, f"{name} third almost no motion ({v:.4f} vs {top:.4f} "
                            "changed pixels): frozen character there? Look.")
    c.add(INFO, "changed-pixel share by third L/C/R: " +
          " / ".join(f"{v:.4f}" for v in thirds))
    if c.status == PASS:
        c.add(PASS, "motion present, no freeze/black failure")
    return c


def review_video(path):
    F, fps = extract_gray(path, fps=FPS, width=180)
    return review_frames(F, fps=fps)
