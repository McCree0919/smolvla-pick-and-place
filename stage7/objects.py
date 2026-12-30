"""Held-out physical targets in native LIBERO-Object source scenes.

Simulator-only code. TASKS is safe to import without robosuite or MuJoCo.
The registered names are internal. Do not pass scene indices, object metadata,
states, meshes, segmentation masks or asset identities to the policy.
"""
from __future__ import annotations

from hashlib import sha256
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING
from xml.etree import ElementTree

if TYPE_CHECKING:
    import numpy as np


# Slot ordering matches the installed LIBERO-Object suite. Every transfer mesh
# appears in both native target regions, in two different source layouts.
SOURCE = ("alphabet_soup", "cream_cheese", "salad_dressing", "bbq_sauce", "ketchup",
          "tomato_sauce", "butter", "milk", "chocolate_pudding", "orange_juice")
MESHES = ("can", "bread", "bottle", "lemon", "bottle",
          "can", "lemon", "cereal", "bread", "cereal")
WORDS = {"can": "soda can", "bread": "loaf of bread", "bottle": "glass bottle",
         "cereal": "cereal box", "lemon": "lemon"}
TASKS = {i: f"pick up the {WORDS[key]} and place it in the basket"
         for i, key in enumerate(MESHES)}
# Approx. 1 mm clearance above the floor. These are -min_z of the scaled
# collision vertices plus clearance, not the larger robosuite sampler offsets.
HEIGHT = {"can": .0413, "bread": .0243, "bottle": .0659, "lemon": .0209, "cereal": .076}
# SHA256 of the concatenated binary SHA256s of XML, mesh and texture, in XML order.
ASSET_HASH = {
    "can": "f14c917771cf6b8c4cce79ad6b399f6189442c5433074a67ae9564b3c1710875",
    "bread": "45a37a86fb41ccd170f38ce87d38198f12c9cffbc01dd790c6349db9f9c7ac5f",
    "bottle": "4c532787f9b19856b19379ea1c55f207446386a0d244dd345e3a42276beffcc8",
    "lemon": "8131c3d8a7b066c9cc129e68d425e7909a2f2704027d01897283f57fa2d719a6",
    "cereal": "56942b082c6461e7e9b94342dc74d99b3f67d48bbec256b8f79be46ae74f27ab",
}


def _mesh(task: int) -> str:
    if type(task) is not int or task not in TASKS:
        raise ValueError("Expected LIBERO-Object scene index 0..9")
    return MESHES[task]


def target_name(task: int) -> str:
    return f"transfer_{_mesh(task)}_1"


def adapt(task: int, starts: np.ndarray) -> np.ndarray:
    """Only adjust target height and attitude in a copy of raw pre-warmup states."""
    import numpy as np

    key = _mesh(task)
    states = np.asarray(starts)
    if (states.ndim != 2 or not states.shape[0] or states.shape[1] != 110
            or states.dtype != np.float64 or not np.isfinite(states).all()
            or states[:, 0].any() or states[:, 59:].any()):
        raise ValueError("Expected finite native pre-step float64 states shaped [N,110]")
    if not np.allclose(np.linalg.norm(states[:, 10:59].reshape(-1, 7)[:, 3:], axis=1),
                       1., atol=1.e-5, rtol=0):
        raise ValueError("Invalid native object quaternion")
    out = states.copy()
    # [time, 7 Panda joints, 2 gripper joints, first object xyz and wxyz, ...].
    # All five alternative meshes are defined upright in local z.
    out[:, 12:17] = (HEIGHT[key], 1., 0., 0., 0.)
    return out


def _register(key: str) -> None:
    # The sim worker has set LIBERO_CONFIG_PATH before constructing any scene.
    from libero.libero.envs.base_object import OBJECTS_DICT, register_object
    from robosuite.models.objects import MujocoXMLObject
    from robosuite.utils.mjcf_utils import xml_path_completion

    xml = Path(xml_path_completion(f"objects/{key}.xml"))
    files = [xml] + [xml.parent / node.attrib["file"]
                     for node in ElementTree.parse(xml).findall(".//*[@file]")]
    digest = sha256(b"".join(sha256(p.read_bytes()).digest() for p in files)).hexdigest()
    if digest != ASSET_HASH[key]:
        raise ValueError(f"Changed robosuite transfer asset {key}")
    name = "transfer_" + key
    if name in OBJECTS_DICT:
        if getattr(OBJECTS_DICT[name], "asset_sha256", None) != digest:
            raise RuntimeError(f"Conflicting LIBERO registration for {name}")
        return

    class Target(MujocoXMLObject):
        asset_sha256 = digest

        def __init__(self, name):
            # The bottle already has a visual mesh. Other XMLs use robosuite's
            # standard non-colliding visual copy of their textured mesh.
            super().__init__(str(xml), name=name, joints=[dict(type="free", damping="0.0005")],
                             obj_type="all", duplicate_collision_geoms=key != "bottle")
            self.category_name = "transfer_" + key
            self.rotation = (0., 0.)
            self.rotation_axis = "z"
            self.object_properties = {"vis_site_names": {}}

    Target.__name__ = "Transfer" + key.capitalize()
    register_object(Target)
    if OBJECTS_DICT.get(name) is not Target:
        raise RuntimeError("LIBERO object registry naming changed")


def _description(task: int, original: str) -> bytes:
    category = "transfer_" + _mesh(task)
    body = target_name(task)
    source = SOURCE[task]
    old = source + "_1"
    declaration = old + " - " + source
    if (original.count(declaration) != 1 or original.count(old) != 4 or
            original.split("(:objects", 1)[-1].lstrip().splitlines()[0].strip() != declaration):
        raise ValueError("Source scene does not declare the expected first free body")
    s = original.replace(declaration, body + " - " + category).replace(old, body)
    s, count = re.subn(r"\(:language [^()]*\)", "(:language " + TASKS[task] + ")", s)
    if (count != 1 or f"(On {body} floor_target_object_region)" not in s or
            f"(In {body} basket_1_contain_region)" not in s):
        raise ValueError("Changed source target region, instruction or goal")
    return s.replace("\r\n", "\n").encode("utf-8")


def _publish(path: Path, data: bytes) -> None:
    """Allow concurrent scene workers to share only an identical complete BDDL."""
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
            tmp = Path(stream.name)
            stream.write(data)
        try:
            if os.name == "nt":
                tmp.rename(path)  # Windows fails atomically if destination exists.
            else:
                os.link(tmp, path)
        except FileExistsError:
            pass
        finally:
            tmp.unlink(missing_ok=True)
    if path.read_bytes() != data:
        raise ValueError(f"Different transfer BDDL already exists at {path}")


def build(task: int, folder: Path) -> tuple[Path, str]:
    """Register the target in this worker and materialize one BDDL per scene."""
    key = _mesh(task)
    from libero.libero import get_libero_path

    _register(key)
    root = Path(get_libero_path("bddl_files")) / "libero_object"
    source = root / f"pick_up_the_{SOURCE[task]}_and_place_it_in_the_basket.bddl"
    dest = Path(folder).resolve() / f"transfer_object_{task}_{key}.bddl"
    _publish(dest, _description(task, source.read_text(encoding="utf-8")))
    return dest, TASKS[task]
