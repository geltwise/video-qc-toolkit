"""video-qc CLI. Hard-stop preflight: FAIL blocks (exit 1), WARN blocks
(exit 3) unless --allow-warn "<written justification>" is recorded in
the JSON report. Missing input/tool = FAIL/error, never a silent pass.
Exit 2 = unreadable input / usage. Mirrors qc_hard_gate.py semantics.
"""
import argparse
import json
import sys

from . import __version__
from .captions import load_captions, check_captions, compare_alignment
from .frame_audit import audit_frames, audit_video
from .ghost import ghost_frames, ghost_video, FPS as GHOST_FPS
from .loudness import spec_and_loudness
from .probe import extract_gray, ProbeError
from .report import FAIL, WARN, worst
from .visual_review import review_frames, review_video


def _emit(checks, args, video=None):
    status = worst(checks)
    for c in checks:
        print(f"[{c.status}] {c.name}")
        for m in c.messages:
            print(f"  {m}")
    allow = getattr(args, "allow_warn", None)
    blocked = status == FAIL or (status == WARN and not allow)
    print(f"RESULT {status}" + (" (WARN allowed: " + allow + ")"
                                 if status == WARN and allow else "")
          + (" — BLOCKED" if blocked else ""))
    if getattr(args, "json", None):
        report = {"tool": "video-qc", "version": __version__, "video": video,
                  "result": status, "blocked": blocked,
                  "allow_warn_justification": allow,
                  "checks": [c.to_dict() for c in checks]}
        with open(args.json, "w") as f:
            json.dump(report, f, indent=2)
        print(f"report written: {args.json}")
    return 1 if status == FAIL else (3 if blocked else 0)


def _preflight(args):
    # One shared 12 fps extraction feeds frame/visual/ghost checks.
    F, fps = extract_gray(args.video, fps=GHOST_FPS, width=180)
    step = max(1, len(F) // 24)
    checks = [
        spec_and_loudness(args.video, profile=args.profile,
                          strict_loudness=args.strict_loudness),
        audit_frames(F[::step]),
        review_frames(F, fps=fps),
        ghost_frames(F, fps=fps,
                     severity=FAIL if args.profile == "shortform" else WARN),
    ]
    if args.captions:
        caps = load_captions(args.captions)
        checks.append(check_captions(caps, max_words=args.max_words))
        if args.reference:
            checks.append(compare_alignment(caps, load_captions(args.reference)))
    elif args.require_captions:
        from .report import Check
        checks.append(Check("captions").add(
            FAIL, "--require-captions set but no --captions given: skipped check = FAIL"))
    return _emit(checks, args, video=args.video)


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="video-qc", description=__doc__,
        epilog="Examples:\n"
               "  video-qc check final.mp4 --captions captions.ass \\\n"
               "      --reference words.json --require-captions --json qc.json\n"
               "  video-qc ghost final.mp4        # crossfade ghost only\n"
               "  video-qc loudness final.mp4     # spec + LUFS/peak\n"
               "  video-qc captions captions.ass --reference words.json\n"
               "Exit codes: 0 pass (or WARN with --allow-warn justification), "
               "1 FAIL, 2 unreadable input/usage, 3 WARN blocked.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=__version__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, video=True):
        if video:
            p.add_argument("video")
        p.add_argument("--allow-warn", metavar="JUSTIFICATION",
                       help="allow WARN (recorded); FAIL can never be allowed")
        p.add_argument("--json", metavar="PATH", help="write JSON report")

    p = sub.add_parser("check", help="full hard-stop preflight (default gate)")
    common(p)
    p.add_argument("--captions", help=".ass/.srt/words.json caption file")
    p.add_argument("--reference", help="reference alignment words.json/.ass/.srt")
    p.add_argument("--require-captions", action="store_true")
    p.add_argument("--max-words", type=int, default=1,
                   help="words per caption (locked 1; documentary karaoke justify)")
    p.add_argument("--profile", choices=("shortform", "generic"), default="shortform")
    p.add_argument("--strict-loudness", action="store_true",
                   help="LUFS outside -14+/-1.5 FAILs instead of WARN")

    p = sub.add_parser("frame-audit", help="flat bands + static overlay")
    common(p); p.add_argument("--samples", type=int, default=24)
    p.add_argument("--max-flat", type=float, default=0.25)
    p = sub.add_parser("visual", help="motion thirds / frozen / black / pops")
    common(p)
    p = sub.add_parser("ghost", help="keyframe-crossfade ghost/overlap detection")
    common(p)
    p.add_argument("--profile", choices=("shortform", "generic"), default="shortform")
    p = sub.add_parser("loudness", help="spec + -14 LUFS / peak <= -1 dBTP")
    common(p)
    p.add_argument("--profile", choices=("shortform", "generic"), default="shortform")
    p.add_argument("--strict-loudness", action="store_true")
    p = sub.add_parser("captions", help="1-word caption timing checks")
    common(p, video=False)
    p.add_argument("captions")
    p.add_argument("--reference", help="reference alignment words.json/.ass/.srt")
    p.add_argument("--max-words", type=int, default=1)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "check":
            return _preflight(args)
        if args.cmd == "frame-audit":
            return _emit([audit_video(args.video, args.samples, args.max_flat)],
                         args, args.video)
        if args.cmd == "visual":
            return _emit([review_video(args.video)], args, args.video)
        if args.cmd == "ghost":
            return _emit([ghost_video(
                args.video, severity=FAIL if args.profile == "shortform" else WARN)],
                args, args.video)
        if args.cmd == "loudness":
            return _emit([spec_and_loudness(args.video, args.profile,
                                            args.strict_loudness)], args, args.video)
        if args.cmd == "captions":
            caps = load_captions(args.captions)
            checks = [check_captions(caps, max_words=args.max_words)]
            if args.reference:
                checks.append(compare_alignment(caps, load_captions(args.reference)))
            return _emit(checks, args)
    except (ProbeError, ValueError, OSError, KeyError) as e:
        print(f"FAIL {e}", file=sys.stderr)
        return 2
    return 2


if __name__ == "__main__":
    sys.exit(main())
