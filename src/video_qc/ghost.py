"""Keyframe-crossfade ghost / overlap detection (NEW, 2026-12-19).

Defect the owner caught 19 Dec: overlapping keyframes crossfaded instead of
hard-swapped, so two scenes/poses are visible at once (double edges).

Method — blend-fit at sampled midpoints: a crossfade frame M is (nearly)
a convex blend alpha*A + (1-alpha)*B of the frames before/after the
transition. Real motion is not: a moved object/camera pan cannot be
expressed as a blend of its endpoints, so the least-squares residual
stays large. Two tiers (12 fps sampling):

Tier 1, fast crossfade (offsets k=2,4): endpoint RMS >=12, alpha in
[0.18,0.82], residual <= max(3, 12% of endpoint RMS), M differs from
both endpoints >=6, and residual <=8% or double-edge union signature
(edge-pixel count >=1.05x max endpoint). Event >=3 frames FAILs.

Tier 2, slow segment-long dissolve (k=8,12): the actual 19 Dec engine
sample crossfaded 2 keyframes over each ~3.4 s segment under a zoompan
push, which breaks exact blend-fit (zoom shifts edges). Calibrated on
that file vs the clean sample (2026-12-19): at k=8, residual ratio
<=0.50 for 33% of engine midpoints vs 1% of clean-sample midpoints
(median ratio 0.56 vs 0.68). Tier 2 flags endpoint RMS >=15, alpha in
[0.2,0.8], residual ratio <=0.50, M differs from both endpoints >=8;
event >=6 flagged frames (0.5 s) FAILs. Thresholds are calibrated on
n=1 ghosted + n=1 clean real file plus synthetic media — treat as a
gate with the README falsifier, not proof.

FAIL under the shortform profile (hard swaps/cuts are the locked
style; a deliberate dissolve must be justified and the profile
switched, never silently passed).
"""
import numpy as np

from .probe import extract_gray
from .report import Check, PASS, WARN, FAIL, INFO

FPS = 12.0

# tier: offsets, min endpoint RMS, alpha range, max residual ratio,
#       min distance to endpoints, min event frames, need edge support
TIERS = [
    ("crossfade", (2, 4), 12.0, (0.18, 0.82), 0.12, 6.0, 3, True),
    ("slow-dissolve", (8, 12), 15.0, (0.20, 0.80), 0.50, 8.0, 6, False),
]


def _edge_frac(F):
    gx = np.abs(np.diff(F, axis=1))[:-1, :]   # (H-1, W-1)
    gy = np.abs(np.diff(F, axis=0))[:, :-1]   # (H-1, W-1)
    return float(((gx + gy) > 20).mean())


def _flag_tier(flat, edges, fps, tier):
    name, offsets, min_end, (alo, ahi), max_ratio, min_dist, _, edge_req = tier
    n = len(flat)
    flagged = {}
    for k in offsets:
        for t in range(k, n - k):
            A, B, M = flat[t - k], flat[t + k], flat[t]
            D = A - B
            dd = float(D @ D)
            if dd <= 0:
                continue
            end_rms = float(np.sqrt(dd / len(D)))
            if end_rms < min_end:
                continue
            alpha = float(((M - B) @ D) / dd)
            if not alo <= alpha <= ahi:
                continue
            resid = M - (alpha * A + (1 - alpha) * B)
            resid_rms = float(np.sqrt((resid @ resid) / len(D)))
            ratio = resid_rms / end_rms
            if ratio > max_ratio or (edge_req and resid_rms > max(3.0, max_ratio * end_rms)):
                continue
            if min(float(np.sqrt(((M - A) ** 2).mean())),
                   float(np.sqrt(((M - B) ** 2).mean()))) < min_dist:
                continue
            edge_ratio = edges[t] / max(edges[t - k], edges[t + k], 1e-9)
            if edge_req and ratio > 0.08 and edge_ratio < 1.05:
                continue
            ev = {"t_s": round(t / fps, 2), "k": k, "tier": name,
                  "alpha": round(alpha, 3), "endpoint_rms": round(end_rms, 1),
                  "residual_rms": round(resid_rms, 2),
                  "residual_ratio": round(ratio, 4),
                  "edge_ratio": round(float(edge_ratio), 3)}
            if t not in flagged or ratio < flagged[t]["residual_ratio"]:
                flagged[t] = ev
    return flagged


def ghost_frames(F, fps=FPS, severity=FAIL):
    c = Check("ghost")
    n = len(F)
    flat = F.reshape(n, -1).astype(np.float32)
    edges = np.array([_edge_frac(F[i]) for i in range(n)])
    ev_out, total_flagged = [], 0
    for tier in TIERS:
        flagged = _flag_tier(flat, edges, fps, tier)
        total_flagged += len(flagged)
        events = []
        for t in sorted(flagged):
            if events and t - events[-1][-1] <= 3:
                events[-1].append(t)
            else:
                events.append([t])
        for ev in events:
            best = min((flagged[t] for t in ev),
                       key=lambda e: e["residual_ratio"])
            ev_out.append({"tier": tier[0], "min_event_frames": tier[6],
                           "start_s": round(ev[0] / fps, 2),
                           "end_s": round(ev[-1] / fps, 2),
                           "frames": len(ev), "midpoint": best})
    ev_out.sort(key=lambda e: e["start_s"])
    c.metrics.update(sampled_frames=int(n), fps=fps,
                     ghost_frames=total_flagged, events=ev_out)
    long_events = [e for e in ev_out if e["frames"] >= e["min_event_frames"]]
    if long_events:
        for e in long_events[:12]:
            m = e["midpoint"]
            c.add(severity,
                  f"{e['tier']} ghost {e['start_s']:.2f}-{e['end_s']:.2f}s "
                  f"({e['frames']} sampled frames): midpoint {m['t_s']}s is a "
                  f"blend alpha={m['alpha']} of endpoints (residual "
                  f"{m['residual_rms']} vs endpoint RMS {m['endpoint_rms']}, "
                  f"edge ratio {m['edge_ratio']}) — overlapping keyframes, "
                  "hard-swap the transition")
        if len(long_events) > 12:
            c.add(severity, f"...and {len(long_events) - 12} more ghost events "
                            "(see JSON report)")
    elif ev_out:
        c.add(WARN, f"{total_flagged} isolated possible ghost frame(s) "
                    f"({[e['start_s'] for e in ev_out]}s): inspect midpoints")
    else:
        c.add(PASS, "no crossfade ghosting detected at sampled midpoints")
    c.add(INFO, f"ghost frames {total_flagged}/{n} sampled at {fps:g} fps")
    return c


def ghost_video(path, severity=FAIL):
    F, fps = extract_gray(path, fps=FPS, width=180)
    return ghost_frames(F, fps=fps, severity=severity)
