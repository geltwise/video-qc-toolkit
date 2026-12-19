"""ffprobe + frame extraction helpers (ffmpeg/ffprobe on PATH required)."""
import glob
import json
import os
import subprocess
import tempfile

import numpy as np
from PIL import Image


class ProbeError(RuntimeError):
    pass


def _run(cmd):
    return subprocess.run(cmd, capture_output=True, text=True)


def probe(path):
    if not os.path.isfile(path):
        raise ProbeError(f"input not found: {path}")
    r = _run(["ffprobe", "-v", "error", "-show_entries",
              "format=duration,size,bit_rate:stream=codec_type,codec_name,"
              "width,height,avg_frame_rate,sample_rate,channels",
              "-of", "json", path])
    if r.returncode != 0:
        raise ProbeError(f"ffprobe failed: {r.stderr.strip()[:200]}")
    d = json.loads(r.stdout)
    if float(d.get("format", {}).get("duration", 0) or 0) <= 0:
        raise ProbeError(f"no readable duration (not a video?): {path}")
    return d


def duration(path):
    return float(probe(path)["format"]["duration"])


def extract_gray(path, fps=12.0, width=270):
    """Return (frames float32 array [n,H,W], fps). Gray, aspect preserved.
    Rawvideo pipe, no temp files: /tmp here is a 512 MB tmpfs and PNG
    extraction of a 65 s video nearly fills it (found 2026-12-19)."""
    d = probe(path)
    v = [s for s in d["streams"] if s["codec_type"] == "video"]
    if not v:
        raise ProbeError(f"no video stream: {path}")
    sw, sh = int(v[0]["width"]), int(v[0]["height"])
    height = max(2, round(width * sh / sw / 2) * 2)
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", path, "-vf",
                        f"fps={fps},scale={width}:{height},format=gray",
                        "-f", "rawvideo", "-"], capture_output=True)
    frame_bytes = width * height
    n = len(r.stdout) // frame_bytes
    if r.returncode != 0 or n < 2:
        raise ProbeError(f"frame extraction failed ({n} frames): "
                         f"{r.stderr.decode(errors='replace').strip()[:200]}")
    frames = (np.frombuffer(r.stdout[:n * frame_bytes], dtype=np.uint8)
              .reshape(n, height, width).astype(np.float32))
    return frames, fps


def sample_gray(path, samples=24, width=270):
    dur = duration(path)
    return extract_gray(path, fps=max(samples / dur, 0.1), width=width)
