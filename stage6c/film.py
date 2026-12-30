"""Compose the two or three audited 6C pairs at their original 20 Hz."""
import argparse
from pathlib import Path
from unittest.mock import patch

from stage6c import show


def caption(spec):
    """Identify the reference explicitly, even when fixed is not on screen."""
    result = spec["outcomes"]
    if not result["wam"]:
        if result["servo"]:
            return "Servo succeeded. WAM timed out."
        if result["fixed"]:
            return "Both timed out. Fixed succeeded off screen."
        return "Servo and WAM both timed out."
    if not result["servo"] and not result["fixed"]:
        return "WAM beat servo and fixed on this start."
    if not result["grasp"] and spec["arms"]["wam"]["motion"]:
        if result["servo"]:
            return "Both succeeded. Grasp-only timed out off screen."
        return "WAM succeeded. Servo and grasp-only timed out."
    if not result["servo"]:
        return "WAM succeeded. Servo timed out."
    if not result["fixed"]:
        return "Both succeeded. Fixed timed out off screen."
    return "Servo and WAM both succeeded."


def labels(index, spec, pair):
    from stage4.common import OBJECTS
    from stage4.film import AMBER, DIM, TEAL, WHITE, bar, text
    from stage6b.film import annotations

    task, init, seed = (spec[k] for k in ("task", "init", "seed"))
    stress = spec["split"] == "stress"
    condition = "STRESS    /    14-step blocked close" if stress else "NOMINAL    /    No fault"
    wam = pair[1][1]
    motion = wam["motion"]
    placement = ("No placement decision" if motion is None else
                 "Policy placement" if motion == 0 else f"Placement {motion}")
    obj = OBJECTS[task].replace("bbq", "BBQ")
    layers = [
        text("SmolVLA    /    Stage 6C    /    Grasp and placement", 56, 16, 24, TEAL, True),
        text("LIBERO-OBJECT    /    SIMULATION REPLAY    /    20 Hz    /    1x", "w-tw-56", 20, 17, DIM, True),
        text(f"{index+1:02d}    Place the {obj} in the basket", 56, 52, 36, WHITE, True),
        text(condition, "w-tw-56", 62, 22, AMBER if stress else DIM, True),
        bar(56, 100, 1328, 1, "334959"),
        text("Proportional servo", 56, 111, 26, WHITE, True),
        text("Reference", "696-tw", 115, 20, DIM),
        text("Full WAM", 744, 111, 26, WHITE, True),
        text(f"Grasp {wam['option']}   /   {placement}", "1384-tw", 115, 20, DIM),
        bar(56, 881, 1328, 1, "334959"),
        text(f"TASK {task:02d}    /    BANK ROW {init:02d}    /    SEED {seed}    /    MATCHED START",
             56, 899, 18, DIM, True),
        text(caption(spec), "w-tw-56", 897, 20, DIM),
    ]
    for side, (_, record) in enumerate(pair):
        layers.extend(annotations(record, 56 + 688 * side))
    return layers


def verify_specs(specs, rows, evidence, clips, read, sha):
    if specs != show.choose(rows):
        raise ValueError("Selection differs from the audited 6C grid")
    for spec in specs:
        key = tuple(spec[k] for k in ("split", "task", "init", "seed"))
        for arm, info in spec["arms"].items():
            row = rows[(*key, arm)]
            sidecar = read(clips / info["sidecar"])
            video = clips / info["video"]
            expected = dict(evidence, motion=row["motion"], option=row["option"],
                            source_arm=info["source_arm"], reuse=row.get("reuse"),
                            events=row["events"], video_sha256=sha(video))
            if any(k not in sidecar or sidecar[k] != value for k, value in expected.items()):
                raise ValueError(f"Replay provenance mismatch for {video.name}")


def film(output):
    from stage6b import film as compositor
    from stage6c.recheck import read, sha

    clips = show.RUN / "clips"
    specs = read(clips / "comparisons.json")
    rows, evidence = show.checked()
    verify_specs(specs, rows, evidence, clips, read, sha)
    # Reuse 6B's sidecar checks, frame-exact concatenation and ffmpeg validation.
    # These bindings are restored even if replay or encoding raises an error.
    with patch.object(compositor, "ROOT", show.RUN), patch.object(compositor, "labels", labels):
        compositor.film(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    film(parser.parse_args().out)
