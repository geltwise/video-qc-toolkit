"""Spec + loudness gate, extracted from production qc_gate.py (2026-12-16
audit): 1080x1920 master, 48 kHz audio, bitrate floor, integrated
-14 LUFS +/-1.5 (WARN outside, FAIL with strict), true peak <= -1 dBTP
(FAIL). One loudness target across lanes (checklist §4)."""
import json
import subprocess

from .probe import probe
from .report import Check, PASS, WARN, FAIL


def measure_loudness(path):
    """ffmpeg loudnorm analysis pass. Returns (integrated LUFS, true peak)
    or (None, None). Audio-only decode (-vn)."""
    r = subprocess.run(["ffmpeg", "-hide_banner", "-i", path, "-vn", "-af",
                        "loudnorm=print_format=json", "-f", "null", "-"],
                       capture_output=True, text=True)
    start = r.stderr.rfind('{\n\t"input_i"')
    if start < 0:
        start = r.stderr.rfind("{")
    end = r.stderr.find("}", start)
    try:
        d = json.loads(r.stderr[start:end + 1])
        return float(d["input_i"]), float(d["input_tp"])
    except Exception:
        return None, None


def spec_and_loudness(path, profile="shortform", strict_loudness=False,
                      target_lufs=-14.0, tolerance=1.5, peak_max=-1.0):
    c = Check("spec_loudness")
    d = probe(path)
    fmt = d["format"]
    v = [s for s in d["streams"] if s["codec_type"] == "video"]
    a = [s for s in d["streams"] if s["codec_type"] == "audio"]
    dur = float(fmt["duration"])
    mbps = int(fmt.get("bit_rate") or 0) / 1e6
    c.metrics.update(duration_s=round(dur, 2), bitrate_mbps=round(mbps, 2))
    if not v:
        c.add(FAIL, "no video stream")
    else:
        s = v[0]
        c.metrics.update(width=s.get("width"), height=s.get("height"),
                         fps=s.get("avg_frame_rate"))
        if profile == "shortform" and (s["width"], s["height"]) != (1080, 1920):
            c.add(FAIL, f"resolution {s['width']}x{s['height']} != 1080x1920")
        num, _, den = str(s.get("avg_frame_rate", "0/1")).partition("/")
        if den and int(den) and abs(int(num) / int(den) - 30) > 0.1:
            c.add(WARN, f"fps {s['avg_frame_rate']} != 30")
    if not a:
        c.add(FAIL, "no audio stream")
        return c
    s = a[0]
    c.metrics.update(sample_rate=int(s["sample_rate"]), channels=s["channels"])
    if int(s["sample_rate"]) != 48000:
        c.add(FAIL, f"audio sample_rate {s['sample_rate']} != 48000 "
                    "(loudnorm upsample leak; add -ar 48000)")
    if s["channels"] == 1:
        c.add(WARN, "mono audio (all current lanes; stereo SFX would lift 3D/what-if)")
    if profile == "shortform" and mbps < 3.0:
        c.add(WARN, f"bitrate {mbps:.2f} Mbps < 3.0 floor (upscaled/low-CRF master?)")
    i, tp = measure_loudness(path)
    c.metrics.update(integrated_lufs=i, true_peak_dbtp=tp,
                     target_lufs=target_lufs, peak_max=peak_max)
    if i is None:
        c.add(FAIL, "loudness unmeasurable (missing tool/audio = FAIL, never a pass)")
    else:
        if not (target_lufs - tolerance <= i <= target_lufs + tolerance):
            c.add(FAIL if strict_loudness else WARN,
                  f"integrated {i:.1f} LUFS outside {target_lufs:g}+/-{tolerance:g} target")
        else:
            c.add(PASS, f"integrated {i:.1f} LUFS (target {target_lufs:g})")
        if tp > peak_max:
            c.add(FAIL, f"true peak {tp:.1f} dBTP > {peak_max:g}")
        else:
            c.add(PASS, f"true peak {tp:.1f} dBTP <= {peak_max:g}")
    return c
