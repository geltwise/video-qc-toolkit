"""Synthetic-media tests: fixtures generated with ffmpeg lavfi.
Run: PYTHONPATH=src python3 -m unittest discover -s tests -v
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from video_qc.captions import check_captions, compare_alignment, load_captions
from video_qc.cli import main
from video_qc.frame_audit import audit_video
from video_qc.ghost import ghost_video
from video_qc.loudness import spec_and_loudness
from video_qc.report import PASS, WARN, FAIL
from video_qc.visual_review import review_video

A = ("color=c=0x102040:s=270x480:r=30:d=2,"
     "drawbox=x=20:y=90:w=90:h=90:color=white:t=fill,"
     "drawbox=x=20:y=300:w=200:h=30:color=0x30c0ff:t=fill")
B = ("color=c=0x401010:s=270x480:r=30:d=2,"
     "drawbox=x=160:y=280:w=90:h=90:color=yellow:t=fill,"
     "drawbox=x=50:y=60:w=30:h=200:color=0xff8030:t=fill")


def ff(args, out):
    r = subprocess.run(["ffmpeg", "-v", "error", "-y"] + args +
                       ["-c:v", "libx264", "-pix_fmt", "yuv420p", out],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


_SHARED = {}


class Fixtures(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if _SHARED:  # generate synthetic media once for the whole suite
            for k, v in _SHARED.items():
                setattr(cls, k, v)
            return
        cls.d = tempfile.mkdtemp(prefix="video-qc-test-")
        p = lambda n: os.path.join(cls.d, n)
        cls.ghost, cls.cut, cls.motion = p("ghost.mp4"), p("cut.mp4"), p("motion.mp4")
        cls.frozen, cls.black, cls.bands = p("frozen.mp4"), p("black.mp4"), p("bands.mp4")
        cls.loud, cls.quiet, cls.hot = p("loud.mp4"), p("quiet.mp4"), p("hot.mp4")
        ff(["-f", "lavfi", "-i", A, "-f", "lavfi", "-i", B, "-filter_complex",
            "[0][1]xfade=transition=fade:duration=1:offset=1"], cls.ghost)
        ff(["-f", "lavfi", "-i", A.replace("d=2", "d=1.5"),
            "-f", "lavfi", "-i", B.replace("d=2", "d=1.5"),
            "-filter_complex", "[0][1]concat=n=2:v=1"], cls.cut)
        ff(["-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=3"], cls.motion)
        ff(["-f", "lavfi", "-i", A.replace("d=2", "d=3")], cls.frozen)
        ff(["-f", "lavfi", "-i", "color=c=black:s=270x480:r=30:d=3"], cls.black)
        ff(["-f", "lavfi", "-i",
            "testsrc2=s=270x270:r=30:d=3,pad=270:480:0:105:black"], cls.bands)
        for out, af in ((cls.loud, "loudnorm=I=-14:TP=-1:LRA=11,aresample=48000"),
                        (cls.quiet, "volume=-38dB,aresample=48000"),
                        (cls.hot, "volume=24dB,aresample=48000")):
            ff(["-f", "lavfi", "-i", "testsrc2=s=270x480:r=30:d=4",
                "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=48000:d=4",
                "-af", af, "-ac", "2", "-c:a", "aac", "-shortest"], out)
        _SHARED.update({k: getattr(cls, k) for k in
                        ("d", "ghost", "cut", "motion", "frozen", "black",
                         "bands", "loud", "quiet", "hot")})


class TestGhost(Fixtures):
    def test_ghosted_crossfade_fails(self):
        c = ghost_video(self.ghost)
        self.assertEqual(c.status, FAIL, c.messages)
        self.assertTrue(c.metrics["events"])
        self.assertGreaterEqual(c.metrics["events"][0]["frames"], 3)

    def test_clean_cut_passes(self):
        c = ghost_video(self.cut)
        self.assertNotEqual(c.status, FAIL, c.messages)

    def test_real_motion_passes(self):
        c = ghost_video(self.motion)
        self.assertNotEqual(c.status, FAIL, c.messages)

    def test_slow_dissolve_with_shift_fails(self):
        # Tier 2: segment-long blend whose edges also shift (zoompan),
        # so exact blend-fit fails but residual ratio stays low.
        import numpy as np
        from video_qc.ghost import ghost_frames
        rng = np.random.default_rng(7)
        # Structured (smooth-blob) scenes, not white noise: real keyframes
        # have spatial correlation, which is what blend-fit exploits.
        A = np.repeat(np.repeat(rng.integers(0, 255, (20, 12)), 8, 0), 8, 1).astype(np.float32)
        B = np.repeat(np.repeat(rng.integers(0, 255, (20, 12)), 8, 0), 8, 1).astype(np.float32)
        F = []
        for t in range(72):
            a = t / 71
            F.append(np.roll(a * A + (1 - a) * B, t // 12, axis=1))
        c = ghost_frames(np.stack(F))
        self.assertEqual(c.status, FAIL, c.messages)

    def test_clean_translation_no_fail(self):
        import numpy as np
        from video_qc.ghost import ghost_frames
        rng = np.random.default_rng(7)
        A = np.repeat(np.repeat(rng.integers(0, 255, (20, 12)), 8, 0), 8, 1).astype(np.float32)
        F = np.stack([np.roll(A, t, axis=1) for t in range(72)])
        c = ghost_frames(F)
        self.assertNotEqual(c.status, FAIL, c.messages)


class TestVisual(Fixtures):
    def test_frozen_fails(self):
        self.assertEqual(review_video(self.frozen).status, FAIL)

    def test_black_fails(self):
        c = review_video(self.black)
        self.assertEqual(c.status, FAIL)
        self.assertGreater(c.metrics["black_frame_frac"], 0.9)

    def test_motion_no_fail(self):
        self.assertNotEqual(review_video(self.motion).status, FAIL)


class TestFrameAudit(Fixtures):
    def test_flat_bands_fail(self):
        c = audit_video(self.bands)
        self.assertEqual(c.status, FAIL, c.messages)
        self.assertGreater(c.metrics["flat_row_frac"], 0.25)

    def test_full_frame_no_flat_fail(self):
        c = audit_video(self.motion)
        self.assertLessEqual(c.metrics["flat_row_frac"], 0.25)


class TestLoudness(Fixtures):
    def test_loud_norm_passes_lufs_and_peak(self):
        c = spec_and_loudness(self.loud, profile="generic")
        self.assertAlmostEqual(c.metrics["integrated_lufs"], -14, delta=2.0)
        self.assertLessEqual(c.metrics["true_peak_dbtp"], -0.9)
        self.assertNotEqual(c.status, FAIL, c.messages)

    def test_quiet_warns_strict_fails(self):
        self.assertEqual(spec_and_loudness(self.quiet, profile="generic").status, WARN)
        self.assertEqual(spec_and_loudness(
            self.quiet, profile="generic", strict_loudness=True).status, FAIL)

    def test_hot_peak_fails(self):
        c = spec_and_loudness(self.hot, profile="generic")
        self.assertEqual(c.status, FAIL)
        self.assertTrue(any("true peak" in m for m in c.messages))


GOOD_ASS = """[Script Info]
Title: t
[V4+ Styles]
Format: Name
Style: Default
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.10,0:00:00.40,Default,,0,0,560,,Hello
Dialogue: 0,0:00:00.40,0:00:00.75,Default,,0,0,560,,world
Dialogue: 0,0:00:00.75,0:00:01.10,Default,,0,0,560,,again
"""
BAD_ASS = GOOD_ASS.replace("Hello", "Hello there").replace(
    "0:00:00.75,Default", "0:00:00.45,Default")


class TestCaptions(Fixtures):
    def _write(self, name, text):
        p = os.path.join(self.d, name)
        open(p, "w").write(text)
        return p

    def test_good_ass_passes(self):
        caps = load_captions(self._write("good.ass", GOOD_ASS))
        self.assertEqual(check_captions(caps).status, PASS)

    def test_multiword_and_short_hold_fail(self):
        caps = load_captions(self._write("bad.ass", BAD_ASS))
        c = check_captions(caps)
        self.assertEqual(c.status, FAIL)
        self.assertEqual(c.metrics["multi_word"], 1)

    def test_alignment_delta_inspect(self):
        caps = load_captions(self._write("good2.ass", GOOD_ASS))
        ref = [{"start": s + 0.2, "end": s + 0.4, "text": w} for s, w in
               [(0.10, "Hello"), (0.40, "world"), (0.75, "again")]]
        c = compare_alignment(caps, ref)
        self.assertEqual(c.status, WARN)
        self.assertAlmostEqual(c.metrics["median_abs_ms"], 200, delta=1)

    def test_alignment_close_passes(self):
        caps = load_captions(self._write("good3.ass", GOOD_ASS))
        ref = [{"start": s + 0.03, "end": s + 0.3, "text": w} for s, w in
               [(0.10, "hello"), (0.40, "world"), (0.75, "again")]]
        self.assertEqual(compare_alignment(caps, ref).status, PASS)


class TestCliHardStop(Fixtures):
    def test_ghost_blocks_exit_1(self):
        self.assertEqual(main(["ghost", self.ghost]), 1)

    def test_missing_input_exit_2(self):
        self.assertEqual(main(["ghost", "/nonexistent.mp4"]), 2)

    def test_check_json_report(self):
        out = os.path.join(self.d, "report.json")
        rc = main(["check", self.loud, "--profile", "generic", "--json", out])
        rep = json.load(open(out))
        self.assertEqual(rep["tool"], "video-qc")
        self.assertEqual({c["name"] for c in rep["checks"]},
                         {"spec_loudness", "frame_audit", "visual_review", "ghost"})
        self.assertIn(rc, (0, 3))


if __name__ == "__main__":
    unittest.main()
