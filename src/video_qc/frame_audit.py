"""Flat-band (letterbox/pillarbox) + static-overlay audit.

Logic extracted from master-video-production/scripts/frame_audit.py
(owner-supplied 2026-12-18, wired in PIPELINE-QC-CHECKLIST.md §5):
FAIL if >25% of height/width is flat bands; WARN on a static detailed
overlay (watermark/logo). PASS is not a visual pass.
"""
import numpy as np

from .probe import sample_gray
from .report import Check, PASS, WARN, FAIL, INFO


def _runs(mask, total):
    out, i = [], 0
    while i < len(mask):
        if mask[i]:
            j = i
            while j < len(mask) and mask[j]:
                j += 1
            if j - i >= 0.04 * total:
                out.append((i, j))
            i = j
        else:
            i += 1
    return out


def audit_frames(F, max_flat=0.25):
    """F: [n,H,W] gray float frames. Returns Check."""
    c = Check("frame_audit")
    n, H, W = F.shape
    c.metrics.update(frames=int(n), width=int(W), height=int(H))
    row_flat = (F.std(axis=2) < 3.0).mean(axis=0) > 0.9
    col_flat = (F.std(axis=1) < 3.0).mean(axis=0) > 0.9
    frac, cfrac = float(row_flat.mean()), float(col_flat.mean())
    bands, cbands = _runs(row_flat, H), _runs(col_flat, W)
    c.metrics.update(flat_row_frac=round(frac, 4), flat_col_frac=round(cfrac, 4),
                     flat_row_bands=[[round(s / H, 3), round(e / H, 3)] for s, e in bands],
                     flat_col_bands=[[round(s / W, 3), round(e / W, 3)] for s, e in cbands])
    for s, e in bands:
        c.add(INFO, f"flat band rows {s/H:.0%}-{e/H:.0%} of height")
    for s, e in cbands:
        c.add(INFO, f"flat band cols {s/W:.0%}-{e/W:.0%} of width")
    if frac > max_flat:
        c.add(FAIL, f"{frac:.0%} of frame height is flat bands (limit {max_flat:.0%}): "
                    "scene does not fill the frame, re-frame never pad")
    else:
        c.add(PASS, f"flat row bands {frac:.0%}")
    if cfrac > max_flat:
        c.add(FAIL, f"{cfrac:.0%} of frame width is flat bands (limit {max_flat:.0%}): pillarboxed")
    else:
        c.add(PASS, f"flat col bands {cfrac:.0%}")

    # Static detailed overlay blocks (watermark/logo), as original.
    B = 12
    gy = np.abs(np.diff(F, axis=1))[:, :, :-1]
    gx = np.abs(np.diff(F, axis=2))[:, :-1, :]
    edge = (gx[:, :H - 1, :] + gy[:, :, :W - 1]).mean(axis=0)
    t = F.std(axis=0)
    motion = float(t.mean())
    bounds = [r for s_, e_ in bands for r in (s_ - 1, s_, e_ - 1, e_)]
    cands = []
    for y in range(0, H - B, B):
        for x in range(0, W - B, B):
            if (np.percentile(t[y:y + B, x:x + B], 35) < 1.0
                    and edge[y:y + B, x:x + B].mean() > 6
                    and not row_flat[y:y + B].all()
                    and not any(y <= r < y + B for r in bounds)):
                cands.append((x, y))
    total = max(((H - B) // B) * ((W - B) // B), 1)
    c.metrics.update(motion_mean_std=round(motion, 3),
                     static_overlay_blocks=len(cands))
    if motion < 2:
        c.add(WARN, "too little motion to judge overlays")
    elif len(cands) / total > 0.15:
        c.add(INFO, "static camera: overlays cannot be separated from background; check by eye")
    elif len(cands) >= 3:
        xs = [x for x, _ in cands]; ys = [y for _, y in cands]
        c.add(WARN, f"static detailed overlay near x {min(xs)/W:.0%}-{max(xs)/W:.0%}, "
                    f"y {min(ys)/H:.0%}-{max(ys)/H:.0%}: watermark or logo? Look at it.")
    else:
        c.add(PASS, "no static detailed overlay detected")
    return c


def audit_video(path, samples=24, max_flat=0.25):
    F, _ = sample_gray(path, samples=samples)
    return audit_frames(F, max_flat=max_flat)
