"""Replay six audited study 1 pairs, then show both studies, including the training means."""
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from PIL import Image, ImageDraw

from stage4.common import ROOT, digest, read
from stage6c.draw import encoded
from stage7 import demo as d
from stage7.archive import _install
from stage7b.recheck import check

DEST = ROOT / "runs/stage7b/confirm"
ARCHIVE = ROOT / "stage7/diagnostic_evidence/demo.json"
HOLD = 10 * d.FPS


def card(study, second):
    im = Image.new("RGB", d.SIZE, d.BG)
    draw = ImageDraw.Draw(im)
    d._banner(draw, "LIBERO    /    SIMULATION ONLY    /    RTX 5080")
    title = "Study 2    /    Does learning add to scripted carry?" if second else "Study 1    /    Matched simulation results"
    d._text(draw, 56, 95, title, 1328, 48, d.WHITE, True)
    subtitle = ("960 fresh layouts. The same frozen model chooses a grasp and predicts placement offsets."
                if second else "640 layouts for the primary comparison. The last three tests each use 160 other layouts.")
    d._text(draw, 56, 175, subtitle, 1328, 26, d.DIM)
    cols = [("fixed", "Fixed 42 mm"), ("script", "Scripted carry"), ("prior", "Training means"), ("full", "Full model")]
    for j, (arm, label) in enumerate(cols):
        d._text(draw, 628+252*j, 262, label, 240, 25, d.TEAL if arm == "full" else d.DIM, True, True)
    panels = ("primary", "clean", "delay") if second else ("primary", *d.PANELS)
    for j, p in enumerate(panels):
        y = 320 + 64*j
        if not j:
            draw.rounded_rectangle((40, y-10, 1400, y+44), radius=10, fill="#203C50")
        if j == 3:
            draw.line((56, y-14, 1384, y-14), fill=d.LINE, width=2)
        table = (study[p] if p == "primary" else study["panels"][p])["arms"]
        d._text(draw, 56, y, "Primary" if not j else d.NAMES[p], 340, 25, d.WHITE, True)
        for k, (arm, _) in enumerate(cols):
            row = table[arm]
            d._text(draw, 628+252*k, y, f"{row['success']} / {row['n']}", 240, 27,
                    d.TEAL if arm == "full" else d.WHITE, True, True)
    if second:
        for k, (arm, name) in enumerate(cols[:2]):
            r = study["primary"]["comparisons"]["full_minus_"+arm]
            lo, hi = r["ci95_pp"]
            label = (f"Full vs {name.lower()}     {r['pp']:+.2f} pp     "
                     f"95% task interval [{lo:+.2f}, {hi:+.2f}]     paired p = {r['p_greater']:.4g}")
            d._text(draw, 56, 552+k*57, label, 1328, 28, d.WHITE, True)
    passed = study["passed"]
    gate = "Passed both registered comparisons" if passed else "Did not pass all registered criteria"
    d._text(draw, 56, 739, gate + f"    /    one-sided level {study['alpha']}", 1328, 31,
            d.TEAL if passed else d.GOLD, True)
    foot = (("Labels are exchanged jointly within each layout across two checkpoints and both closure conditions.",
             "Training means use the observed image and average outcomes per action. This comparison is descriptive.")
            if second else
            ("The registered controls were fixed grasp and direct visual correction. All six replays came from Study 1.",
             "The platform test counts first qualifying contact. All transfer results are descriptive."))
    for j, label in enumerate(foot):
        d._text(draw, 56, 821+47*j, label, 1328, 24, d.DIM)
    return im.tobytes()


def main():
    cv2.setNumThreads(1)
    with TemporaryDirectory(dir=DEST, prefix=".video-") as work:
        target = Path(work)/"demo.mp4"
        commands = d._commands(target)
        d._offline(commands)
        followup = check()
        index, original, manifest, evidence = d.audited()
        archive = read(ARCHIVE)
        d.require(archive["files"] == evidence["files"] and archive["lock"] == evidence["lock"]
                  and digest(d.FOLDER / "demo.mp4") == archive["video_sha256"]
                  and digest(Path(d.__file__)) == archive["script_sha256"], "Study 1 provenance drift")
        keys = d.choose(index)
        clips = []
        replay_n = sum(c["frames"] for c in archive["clips"])

        def stream():
            yield from islice(d._stream(keys, original, manifest, clips), replay_n)
            d.require(clips == archive["clips"], "Different simulation selection or replay")
            for result, second in ((original, False), (followup, True)):
                data = card(result, second)
                for _ in range(HOLD):
                    yield data

        n = d._encode(commands, stream())
        d.require(n == replay_n + 2*HOLD, "Video length mismatch")
        receipt = dict(study1=archive["lock"], study2=digest(ROOT / "stage7b/lock.json"),
                       study1_manifest=digest(ROOT / "stage7/evidence/manifest.json"),
                       study2_manifest=digest(ROOT / "stage7b/evidence/manifest.json"),
                       replay_source=digest(ARCHIVE), replay_frames=replay_n, frames=n,
                       size=d.SIZE, fps=d.FPS, card_frames=HOLD, video_sha256=digest(target),
                       encoder_sha256=digest(commands[0][0]), script_sha256=digest(Path(__file__)))
        _install(DEST/"demo.mp4", target.read_bytes())
        _install(DEST/"demo.json", encoded(receipt))
        print("Verified study 1 replay and two scorecards", n, "frames", n/d.FPS, "seconds")


if __name__ == "__main__":
    main()
