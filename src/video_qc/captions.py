"""Caption timing QC: 1-word burned-in rules + timing error vs a
reference alignment (forced alignment / stable-ts words file) if given.

Locked caption rules (checklist §2): 1 word at a time, hard swaps,
min hold 120 ms (variant C clamp), monotonic, no overlaps. Structural
violations FAIL. Timing-vs-reference uses caption_qc.py thresholds
(2026-12-17): INSPECT (=WARN here) if mean |delta| > 80 ms or median
|delta| > 120 ms. The reference is a cross-check, not an oracle, and
PASS never proves the unproven <80 ms intra-line gate (measured
2026-12-19: best method p90 135 ms vs ground truth).
"""
import json
import re
import statistics

from .report import Check, PASS, WARN, FAIL, INFO

MIN_HOLD_S = 0.12
MEAN_INSPECT_MS = 80.0
MEDIAN_INSPECT_MS = 120.0


def _ass_time(s):
    h, m, rest = s.strip().split(":")
    return int(h) * 3600 + int(m) * 60 + float(rest)


def parse_ass(path):
    caps = []
    for line in open(path, encoding="utf-8", errors="replace"):
        if not line.startswith("Dialogue:"):
            continue
        parts = line[len("Dialogue:"):].split(",", 9)
        if len(parts) < 10:
            continue
        text = re.sub(r"\{[^}]*\}", "", parts[9]).replace("\\N", " ").strip()
        caps.append({"start": _ass_time(parts[1]), "end": _ass_time(parts[2]),
                     "text": text})
    return caps


def parse_srt(path):
    caps, block = [], []
    for line in open(path, encoding="utf-8", errors="replace").read().splitlines() + [""]:
        if line.strip():
            block.append(line.strip())
        elif len(block) >= 3:
            m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)",
                         block[1])
            if m:
                g = [int(x) for x in m.groups()]
                caps.append({"start": g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
                             "end": g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
                             "text": " ".join(block[2:])})
            block = []
        else:
            block = []
    return caps


def parse_words_json(path):
    """words.json: list, or {words:[...]}; fields word/text, start
    (or disp_start), end (or cap_end)."""
    data = json.load(open(path))
    words = data.get("words", []) if isinstance(data, dict) else data
    return [{"start": float(w.get("disp_start", w["start"])),
             "end": float(w.get("cap_end", w["end"])),
             "text": str(w.get("word", w.get("text", ""))).strip()}
            for w in words]


def load_captions(path):
    low = path.lower()
    if low.endswith(".ass"):
        return parse_ass(path)
    if low.endswith(".srt"):
        return parse_srt(path)
    if low.endswith(".json"):
        return parse_words_json(path)
    raise ValueError(f"unsupported caption file (use .ass/.srt/words.json): {path}")


def _norm(w):
    return re.sub(r"[^a-z0-9']", "", w.lower())


def check_captions(caps, max_words=1, min_hold_s=MIN_HOLD_S):
    c = Check("captions")
    c.metrics["captions"] = len(caps)
    if not caps:
        c.add(FAIL, "no captions parsed (missing/empty = FAIL, never a pass)")
        return c
    multi = [x for x in caps if len(x["text"].split()) > max_words]
    empty = [x for x in caps if not x["text"]]
    nonmono = sum(1 for a, b in zip(caps, caps[1:]) if b["start"] < a["start"])
    overlaps = sum(1 for a, b in zip(caps, caps[1:]) if b["start"] < a["end"] - 1e-9)
    holds = [x["end"] - x["start"] for x in caps]
    below = sum(1 for h in holds if h < min_hold_s - 1e-9)
    cps = [len(x["text"]) / h for x, h in zip(caps, holds) if h > 0]
    over_cps = sum(1 for v in cps if v > 30)
    gaps = [b["start"] - a["end"] for a, b in zip(caps, caps[1:])]
    c.metrics.update(multi_word=len(multi), empty=len(empty),
                     non_monotonic=nonmono, overlaps=overlaps,
                     holds_below_min=below, min_hold_s=min_hold_s,
                     hold_ms_min=round(min(holds) * 1000),
                     hold_ms_median=round(statistics.median(holds) * 1000),
                     over_30cps=over_cps,
                     max_gap_s=round(max(gaps), 3) if gaps else 0.0,
                     first_start_s=round(caps[0]["start"], 3),
                     last_end_s=round(caps[-1]["end"], 3))
    if multi:
        c.add(FAIL, f"{len(multi)} caption(s) exceed {max_words} word(s) "
                    f"(e.g. {multi[0]['text']!r} at {multi[0]['start']:.2f}s): "
                    "1-word hard swaps are locked")
    if empty:
        c.add(FAIL, f"{len(empty)} empty caption(s)")
    if nonmono:
        c.add(FAIL, f"{nonmono} non-monotonic caption start(s)")
    if overlaps:
        c.add(FAIL, f"{overlaps} overlapping caption(s): hard swap violated")
    if below:
        c.add(FAIL, f"{below} hold(s) below {min_hold_s*1000:.0f} ms minimum")
    if over_cps:
        c.add(WARN, f"{over_cps} caption(s) over 30 cps (unreadable flash)")
    if c.status == PASS:
        c.add(PASS, f"{len(caps)} captions, max {max_words} word(s), "
                    f"min hold {min(holds)*1000:.0f} ms, monotonic, no overlaps")
    return c


def compare_alignment(caps, reference):
    """Word-start timing error of captions vs reference alignment words,
    matched in sequence by normalized word. INSPECT thresholds above."""
    c = Check("caption_timing_vs_reference")
    ref = [r for r in reference if _norm(r["text"])]
    deltas_ms, unmatched, j = [], 0, 0
    for cap in caps:
        for tok in cap["text"].split():
            while j < len(ref) and _norm(ref[j]["text"]) != _norm(tok):
                j += 1
                unmatched += 1
            if j >= len(ref):
                unmatched += 1
                continue
            deltas_ms.append((cap["start"] - ref[j]["start"]) * 1000)
            j += 1
    if not deltas_ms:
        c.add(FAIL, "no caption words matched the reference alignment")
        return c
    absd = sorted(abs(d) for d in deltas_ms)
    mean = statistics.mean(absd)
    median = statistics.median(absd)
    p90 = absd[min(int(0.9 * len(absd)), len(absd) - 1)]
    c.metrics.update(matched=len(deltas_ms), unmatched=unmatched,
                     mean_abs_ms=round(mean, 1), median_abs_ms=round(median, 1),
                     p90_abs_ms=round(p90, 1), max_abs_ms=round(absd[-1], 1),
                     signed_mean_ms=round(statistics.mean(deltas_ms), 1),
                     pct_within_80ms=round(
                         100 * sum(1 for d in absd if d <= 80) / len(absd), 1))
    if unmatched:
        c.add(WARN, f"{unmatched} unmatched word(s) vs reference: INSPECT")
    if mean > MEAN_INSPECT_MS or median > MEDIAN_INSPECT_MS:
        c.add(WARN, f"INSPECT: mean |delta| {mean:.0f} ms / median {median:.0f} ms "
                    f"(thresholds {MEAN_INSPECT_MS:g}/{MEDIAN_INSPECT_MS:g} ms) — "
                    "listen/waveform-check flagged lines; reference is not an oracle")
    else:
        c.add(PASS, f"timing vs reference mean {mean:.0f} ms, median {median:.0f} ms, "
                    f"p90 {p90:.0f} ms, {c.metrics['pct_within_80ms']:.0f}% within 80 ms")
    c.add(INFO, "PASS does not prove <80 ms intra-line accuracy (gate unproven, "
                "2026-12-19 ground-truth study)")
    return c
