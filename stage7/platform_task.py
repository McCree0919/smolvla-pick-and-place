"""Held-out platform transfer on the ten original product slots.

Importing TASKS or adapting an existing bank never imports the simulator. Call
build inside the local simulator worker after its LIBERO environment setup.
"""
from pathlib import Path
import os
import re
from tempfile import NamedTemporaryFile

import numpy as np

from sim.multi_client import OBJECTS

TASKS = tuple(f"pick up the {name} and place it on the platform" for name in OBJECTS)
PAD = Path(__file__).resolve().parent / "assets/pad/landing_pad.xml"
_PAD_CLASS = None


def _slot(task):
    if isinstance(task, bool) or not isinstance(task, (int, np.integer)) or not 0 <= task < len(TASKS):
        raise ValueError("Expected a LIBERO-Object slot in 0..9")
    return int(task)


def adapt(task: int, starts: np.ndarray) -> np.ndarray:
    """Replace only the basket's height and quaternion in pre-warmup states."""
    _slot(task)
    states = np.array(starts, copy=True)
    if (states.ndim not in (1, 2) or states.shape[-1] != 110 or states.size == 0
            or states.dtype != np.dtype("<f8") or not np.isfinite(states).all()
            or np.any(states[..., 0]) or np.any(states[..., 59:])):
        raise ValueError("Expected finite raw LIBERO-Object reset states, float64 (...,110)")
    # time, 9 robot positions, 7 target pose values, 7 destination pose values.
    # Keep sampled XY. Floor is at z=0, pad half-height 20 mm, reset clearance 1 mm.
    states[..., 19:24] = [.021, 1., 0., 0., 0.]
    return states


def _register():
    from libero.libero.envs.base_object import OBJECTS_DICT, register_object
    from robosuite.models.objects import MujocoXMLObject

    global _PAD_CLASS
    if _PAD_CLASS is None:
        if "landing_pad" in OBJECTS_DICT:
            raise RuntimeError("A different landing pad is already registered")

        @register_object
        class LandingPad(MujocoXMLObject):
            def __init__(self, name):
                super().__init__(str(PAD), name=name, joints=[dict(type="free", damping="0.0005")],
                                 obj_type="all", duplicate_collision_geoms=False)
                self.category_name = "landing_pad"
                self.rotation = (0., 0.)
                self.rotation_axis = "z"
                self.object_properties = {"vis_site_names": {}}

        _PAD_CLASS = LandingPad
    if OBJECTS_DICT.get("landing_pad") is not _PAD_CLASS:
        raise RuntimeError("Landing pad registry mismatch")


def _render(task, text):
    name = OBJECTS[task].replace(" ", "_") + "_1"
    # Fail closed if the pinned vendor template no longer has the expected slots.
    if not re.search(rf"\(:objects\s+{name} - \w+\s+basket_1 - basket\s", text):
        raise ValueError("Unexpected source target or destination joint order")
    replacements = (
        (r"\(:language [^()]+\)", f"(:language {TASKS[task]})"),
        (r"\s*\(contain_region\s+\(:target basket_1\)\s*\)", ""),
        (rf"\(In {name} basket_1_contain_region\)", f"(On {name} landing_pad_1)"),
    )
    for pattern, replacement in replacements:
        text, count = re.subn(pattern, replacement, text)
        if count != 1:
            raise ValueError("Unexpected source language, region or goal")
    if text.count("basket_1") != 3 or text.count("basket") != 4 or "contain_region" in text:
        raise ValueError("Unexpected basket references")
    return text.replace("basket", "landing_pad").encode("utf-8")


def _install(path, content):
    """Publish a complete file without ever replacing a pre-existing task."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            tmp.write(content)
        try:
            if os.name == "nt":  # Windows rename fails if another worker published first.
                os.rename(tmp.name, path)
            else:
                os.link(tmp.name, path)
        except FileExistsError:
            pass  # Another worker won the race. Check its exact bytes below.
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    if path.read_bytes() != content:
        raise ValueError(f"Existing task file has different contents: {path}")


def build(task: int, folder: Path) -> tuple[Path, str]:
    """Register the movable platform, then create or verify the offline BDDL."""
    from libero.libero import get_libero_path

    task = _slot(task)
    _register()
    stem = "pick_up_the_" + OBJECTS[task].replace(" ", "_") + "_and_place_it_in_the_basket"
    source = Path(get_libero_path("bddl_files")) / "libero_object" / (stem + ".bddl")
    bddl = Path(folder) / (TASKS[task].replace(" ", "_") + ".bddl")
    _install(bddl, _render(task, source.read_text(encoding="utf-8")))
    return bddl, TASKS[task]
