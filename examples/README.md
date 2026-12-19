# Examples
```bash
pip install .                       # provides `video-qc`
video-qc --help                     # subcommands + exit codes
video-qc check final.mp4 --captions captions.ass \
    --reference words-stable-perline.json --require-captions \
    --json qc-report.json           # full hard-stop gate
video-qc ghost final.mp4            # keyframe-crossfade ghost/overlap
video-qc frame-audit final.mp4      # flat bands + static overlay
video-qc visual final.mp4           # frozen/black/motion thirds
video-qc loudness final.mp4         # 1080x1920, 48kHz, -14 LUFS, peak
video-qc captions captions.ass --reference words.json
# WARN blocks (exit 3) unless justified in writing (recorded in JSON):
video-qc check final.mp4 --allow-warn "mono VO, approved for this lane"
```
Requires ffmpeg/ffprobe on PATH. PASS is not a visual pass: contact-sheet
and 360px muted read are still required (see README honest limits).
