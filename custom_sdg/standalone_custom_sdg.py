# Copyright (c) 2022, NVIDIA CORPORATION.  All rights reserved.
#
#  SPDX-FileCopyrightText: Copyright (c) 2022 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: MIT

# Permission is hereby granted, free of charge, to any person obtaining a
# copy of this software and associated documentation files (the "Software"),
# to deal in the Software without restriction, including without limitation
# the rights to use, copy, modify, merge, publish, distribute, sublicense,
# and/or sell copies of the Software, and to permit persons to whom the
# Software is furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL
# THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
# FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER

from omni.isaac.kit import SimulationApp
import os
import argparse
import random
import glob
from typing import List, Optional, Tuple


def _str_to_bool(value):
    if isinstance(value, bool):
        return value
    value = str(value).strip().lower()
    if value in {"1", "true", "t", "yes", "y"}:
        return True
    if value in {"0", "false", "f", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Cannot interpret '{value}' as boolean.")


def _expand_path(path: str) -> str:
    return os.path.abspath(os.path.expanduser(path))


def _parse_object_scale_arg(value: str) -> tuple:
    """
    Parse an object scale argument into ((minx,miny,minz), (maxx,maxy,maxz)).
    Accepted formats (comma or colon separators):
      - "0.01" -> fixed uniform scale (0.01,0.01,0.01)
      - "0.008,0.015" -> uniform range across axes [min,max]
      - "0.01,0.01,0.01" -> fixed per-axis vector
      - "0.008,0.008,0.008,0.015,0.015,0.015" -> per-axis min,max
    """
    if value is None or value == "":
        raise ValueError("Empty object scale string")
    s = value.replace(" ", "").replace(";", ",")
    # Normalize separators
    s = s.replace(":", ",")
    parts = [p for p in s.split(",") if p != ""]
    try:
        nums = [float(p) for p in parts]
    except Exception:
        raise argparse.ArgumentTypeError(f"--object_scale expects numbers, got: '{value}'")

    if len(nums) == 1:
        a = nums[0]
        return "scalar", a, a
    if len(nums) == 2:
        a, b = nums
        return "scalar", a, b
    if len(nums) == 3:
        x, y, z = nums
        return "vector", (x, y, z), (x, y, z)
    if len(nums) == 6:
        x1, y1, z1, x2, y2, z2 = nums
        return "vector", (x1, y1, z1), (x2, y2, z2)
    raise argparse.ArgumentTypeError(
        "--object_scale accepts 1, 2, 3 or 6 numbers (see README)."
    )


def _parse_vec3_range(value: str, label: str) -> tuple:
    """
    Parse a 3D range specification into ((xmin,ymin,zmin), (xmax,ymax,zmax)).
    Accepted forms (commas or colons):
      - s                      -> fixed (s,s,s)
      - min,max                -> scalar range applied to all axes
      - x,y,z                  -> fixed per-axis
      - x1,y1,z1,x2,y2,z2      -> per-axis min,max
    """
    if value is None or value == "":
        raise ValueError(f"Empty {label} range string")
    s = value.replace(" ", "").replace(";", ",").replace(":", ",")
    parts = [p for p in s.split(",") if p != ""]
    try:
        nums = [float(p) for p in parts]
    except Exception:
        raise argparse.ArgumentTypeError(f"--{label} expects numbers, got: '{value}'")

    if len(nums) == 1:
        a = nums[0]
        return (a, a, a), (a, a, a)
    if len(nums) == 2:
        a, b = nums
        return (a, a, a), (b, b, b)
    if len(nums) == 3:
        x, y, z = nums
        return (x, y, z), (x, y, z)
    if len(nums) == 6:
        x1, y1, z1, x2, y2, z2 = nums
        return (x1, y1, z1), (x2, y2, z2)
    raise argparse.ArgumentTypeError(
        f"--{label} accepts 1, 2, 3 or 6 numbers (see README)."
    )


def _is_unit_scale(mode: str, smin, smax) -> bool:
    """Return True when the resolved scale is exactly 1 on all axes."""
    if mode == "scalar":
        return float(smin) == 1.0 and float(smax) == 1.0
    min_v = tuple(float(v) for v in smin)
    max_v = tuple(float(v) for v in smax)
    return min_v == (1.0, 1.0, 1.0) and max_v == (1.0, 1.0, 1.0)


parser = argparse.ArgumentParser("Dataset generator")
parser.add_argument("--headless", type=_str_to_bool, default=False, help="Launch script headless, default is False")
parser.add_argument("--height", type=int, default=544, help="Height of image")
parser.add_argument("--width", type=int, default=960, help="Width of image")
parser.add_argument("--num_frames", type=int, default=1000, help="Number of frames to record")
parser.add_argument(
    "--distractors",
    type=str,
    default="warehouse",
    help="Options are 'warehouse' (default), 'additional' or None",
)
parser.add_argument(
    "--data_dir",
    type=str,
    default=os.getcwd() + "/_custom_data",
    help="Location where data will be output",
)
parser.add_argument(
    "--asset_paths",
    type=str,
    nargs="+",
    default=None,
    help="One or more USD asset files for the custom object.",
)
parser.add_argument(
    "--asset_dir",
    type=str,
    default=None,
    help="Directory containing USD assets to instantiate (used with --asset_glob).",
)
parser.add_argument(
    "--asset_glob",
    type=str,
    default="*.usd",
    help="Glob used with --asset_dir to collect USD assets.",
)
parser.add_argument(
    "--materials_dir",
    type=str,
    action="append",
    default=None,
    help="Additional directories containing USD material files. Can be provided multiple times.",
)
parser.add_argument(
    "--object_class",
    type=str,
    default="custom",
    help="Semantic class label for the custom object.",
)
parser.add_argument(
    "--object_classes",
    type=str,
    nargs="+",
    default=None,
    help=(
        "Optional multi-class mode: one class per asset (order must match --asset_paths or the files collected by --asset_dir/--asset_glob). "
        "If more than one asset is provided, the number of classes must equal the number of assets."
    ),
)
parser.add_argument(
    "--prim_prefix",
    type=str,
    default="custom",
    help="Prefix used for fallback /World prim paths when Replicator fails.",
)
parser.add_argument(
    "--fallback_count",
    type=int,
    default=2,
    help="Number of fallback USD references per asset when Replicator instances are missing.",
)
parser.add_argument(
    "--object_scale",
    type=str,
    default=None,
    help=(
        "Object scale. Formats: 's' (fixed), 'min,max' (scalar range), 'x,y,z' (fixed per-axis), "
        "or '(x_min,y_min,z_min,x_max,y_max,z_max)' (per-axis ranges). Commas or colons accepted. "
        "Omitted -> fixed 0.01.")
)
parser.add_argument(
    "--cam_pos",
    type=str,
    default=None,
    help=(
        "Camera position range. Formats: 's' (fixed), 'min,max' (scalar range), 'x,y,z' (fixed per-axis), "
        "or '(x_min,y_min,z_min,x_max,y_max,z_max)'.")
)
parser.add_argument(
    "--obj_pos",
    type=str,
    default=None,
    help=(
        "Object group position range. Same formats as --cam_pos.")
)
parser.add_argument(
    "--obj_rot",
    type=str,
    default=None,
    help=(
        "Object group rotation (degrees) range. Same formats as --cam_pos.")
)
parser.add_argument(
    "--dist_pos",
    type=str,
    default=None,
    help=(
        "Distractor group position range. Same formats as --cam_pos.")
)
parser.add_argument(
    "--dist_rot",
    type=str,
    default=None,
    help=(
        "Distractor group rotation (degrees) range. Same formats as --cam_pos.")
)
parser.add_argument(
    "--dist_scale",
    type=str,
    default=None,
    help=(
        "Distractor scale: accepts 's', 'min,max', 'x,y,z' or '(x_min,y_min,z_min,x_max,y_max,z_max)'.")
)
parser.add_argument(
    "--warehouse_robot_paths",
    type=str,
    nargs="*",
    default=None,
    help=(
        "Explicit articulated robot distractor paths under /Isaac/Robots (space-separated). "
        "When provided, this list overrides defaults and config-file robots.")
)
parser.add_argument(
    "--warehouse_robot_config",
    type=str,
    default=None,
    help=(
        "YAML config file defining warehouse robot distractors. "
        "If omitted, uses custom_sdg/warehouse_robots.default.yaml when available.")
)
parser.add_argument(
    "--warehouse_robot_repeat",
    type=int,
    default=None,
    help=(
        "Repeat factor for warehouse robot list (controls crowd density). "
        "If omitted, uses config 'repeat', else defaults to 2.")
)

# Legacy options kept for backward compatibility.
parser.add_argument(
    "--allow_unstable_warehouse_robots",
    type=_str_to_bool,
    default=False,
    help=(
        "Legacy option; ignored when --warehouse_robot_paths or --warehouse_robot_config are used. "
        "If True, include known-problematic articulated robots in legacy built-in list.")
)
parser.add_argument(
    "--franka_distractor_variant",
    type=str,
    default="fr3",
    choices=[
        "panda",
        "panda_instanceable",
        "fr3",
        "factory_franka",
        "factory_franka_instanceable",
        "none",
    ],
    help=(
        "Legacy option for built-in list; ignored when --warehouse_robot_paths or --warehouse_robot_config are used.")
)
parser.add_argument(
    "--extra_warehouse_robot_paths",
    type=str,
    nargs="*",
    default=None,
    help=(
        "Legacy option; appends extra articulated robot distractors to legacy built-in list. "
        "Only existing assets are used.")
)

parser.add_argument(
    "--instances_per_asset",
    type=int,
    default=25,
    help="Copies of each asset placed in the scene.",
)
parser.add_argument(
    "--keep_asset_materials",
    type=_str_to_bool,
    default=False,
    help="Keep each asset's own materials instead of binding random materials (needed when colour is the class).",
)
parser.add_argument(
    "--white_lights",
    type=_str_to_bool,
    default=False,
    help="Randomise light colour only between warm and cool white (needed when colour is the class).",
)
parser.add_argument(
    "--ground_truth_dir",
    type=str,
    default="",
    help="If set, also write metric depth, camera parameters and per-instance 3D poses (BasicWriter) for a test set.",
)

def _float_list(n_min: int, n_max: int, label: str):
    def parse(value: str):
        parts = [p for p in value.replace(" ", "").replace(":", ",").replace("x", ",").split(",") if p]
        try:
            nums = [float(p) for p in parts]
        except ValueError:
            raise argparse.ArgumentTypeError(f"--{label} expects numbers, got: '{value}'")
        if not n_min <= len(nums) <= n_max:
            raise argparse.ArgumentTypeError(f"--{label} expects {n_min}..{n_max} numbers, got: '{value}'")
        return nums
    return parse


# Bin-pile mode (see bin_pile.py): objects dropped into a bin and settled with PhysX, viewed from above.
parser.add_argument(
    "--bin_piles",
    type=_str_to_bool,
    default=False,
    help="Physics bin piles instead of floating objects: drop objects into a bin, settle, render --pile_views views "
         "per pile. --num_frames counts views (piles = ceil(num_frames / pile_views)).",
)
parser.add_argument("--bin_size", type=_float_list(3, 3, "bin_size"), default=[0.40, 0.30, 0.15],
                    help="Bin inner size x,y,z in metres (default 0.40,0.30,0.15).")
parser.add_argument("--pile_objects", type=int, default=30,
                    help="Objects per pile, each sampled uniformly across the assets (default 30).")
parser.add_argument("--pile_views", type=int, default=4, help="Camera views rendered per settled pile (default 4).")
parser.add_argument("--pile_drop_height", type=float, default=0.10,
                    help="Height of the drop zone's lowest point above the bin rim, metres (default 0.10).")
parser.add_argument("--pile_settle_time", type=float, default=4.0,
                    help="Max simulated seconds per settle phase (after the drop, and after removing the drop fence).")
parser.add_argument("--pile_settle_lin_vel", type=float, default=0.005,
                    help="Settled when every object moves slower than this (m/s) ...")
parser.add_argument("--pile_settle_ang_vel", type=float, default=0.5,
                    help="... and rotates slower than this (rad/s).")
parser.add_argument("--pile_physics_hz", type=float, default=120.0, help="PhysX steps per simulated second.")
parser.add_argument("--pile_collision_approx", type=str, default="convexDecomposition",
                    choices=["convexDecomposition", "convexHull"],
                    help="Collider approximation of the object meshes (default convexDecomposition).")
parser.add_argument("--pile_density", type=float, default=360.0,
                    help="Object density kg/m^3 (default 360: about 10 g for a 157 mm x 15 mm marker, 2-3 g for a cap).")
parser.add_argument("--pile_friction", type=float, default=0.5, help="Static friction (dynamic = 0.8x) of objects and bin.")
parser.add_argument("--pile_light_intensity", type=_float_list(2, 2, "pile_light_intensity"), default=[1e4, 6e4],
                    help="Intensity range of the sphere light above the bin (default 1e4,6e4).")
parser.add_argument("--pile_pool_per_asset", type=int, default=0,
                    help="Copies of each asset in the object pool piles are drawn from (0 = auto: "
                         "max(2, ceil(2 * pile_objects / assets))). Scale and visual material are fixed per copy.")
parser.add_argument("--pile_cam_height", type=_float_list(2, 2, "pile_cam_height"), default=[0.35, 0.8],
                    help="Camera height range above the bin floor, metres (default 0.35,0.8).")
parser.add_argument("--pile_cam_max_tilt", type=float, default=25.0,
                    help="Max camera tilt from straight down, degrees (default 25).")
parser.add_argument("--pile_focal_length", type=float, default=24.0,
                    help="Pile camera focal length in mm (horizontal aperture 20.955 mm; default 24).")

args, _ = parser.parse_known_args()


def _gather_asset_paths() -> List[str]:
    candidate_paths: List[str] = []
    seen = set()

    if args.asset_paths:
        for path in args.asset_paths:
            expanded = _expand_path(path)
            if expanded not in seen:
                candidate_paths.append(expanded)
                seen.add(expanded)

    if args.asset_dir:
        base_dir = _expand_path(args.asset_dir)
        pattern = os.path.join(base_dir, args.asset_glob)
        for match in sorted(glob.glob(pattern)):
            expanded = _expand_path(match)
            if os.path.isfile(expanded) and expanded not in seen:
                candidate_paths.append(expanded)
                seen.add(expanded)

    if not candidate_paths:
        raise SystemExit(
            "No asset files resolved. Provide --asset_paths or --asset_dir with matching assets."
        )

    allowed_prefixes = ("omniverse://", "http://", "https://")
    missing = [
        p
        for p in candidate_paths
        if not p.startswith(allowed_prefixes) and not os.path.isfile(p)
    ]
    if missing:
        missing_str = "\n  ".join(missing)
        raise SystemExit(f"The following asset files were not found on disk:\n  {missing_str}")

    return candidate_paths


def _gather_material_dirs(asset_paths: List[str]) -> List[str]:
    dirs: List[str] = []
    seen = set()
    candidates: List[str] = []

    if args.materials_dir:
        candidates.extend(args.materials_dir)
    else:
        for asset_path in asset_paths:
            base_dir = os.path.dirname(asset_path)
            candidates.append(base_dir)
            candidates.append(os.path.join(base_dir, "Materials"))

    for candidate in candidates:
        expanded = _expand_path(candidate)
        if os.path.isdir(expanded) and expanded not in seen:
            dirs.append(expanded)
            seen.add(expanded)

    return dirs


CUSTOM_ASSET_PATHS = _gather_asset_paths()
LOCAL_MATERIAL_DIRS = _gather_material_dirs(CUSTOM_ASSET_PATHS)
OBJECT_CLASS = args.object_class
OBJECT_PRIM_PREFIX = args.prim_prefix
FALLBACK_COUNT = max(1, args.fallback_count)

# Object scale range
try:
    if args.object_scale:
        OBJ_SCALE_MODE, OBJ_SCALE_MIN, OBJ_SCALE_MAX = _parse_object_scale_arg(args.object_scale)
    else:
        # Default fixed uniform scalar (equivalent to (0.01,0.01,0.01))
        OBJ_SCALE_MODE, OBJ_SCALE_MIN, OBJ_SCALE_MAX = "scalar", 0.01, 0.01
except Exception as _exc:
    raise SystemExit(f"Invalid --object_scale value: {args.object_scale} ({_exc})")

# Camera position range
try:
    if args.cam_pos:
        CAM_POS_MIN, CAM_POS_MAX = _parse_vec3_range(args.cam_pos, "cam_pos")
    else:
        CAM_POS_MIN, CAM_POS_MAX = (-0.75, -0.75, 0.75), (0.75, 0.75, 1.0)
except Exception as _exc:
    raise SystemExit(f"Invalid --cam_pos value: {args.cam_pos} ({_exc})")

# Object group position/rotation ranges
try:
    if args.obj_pos:
        OBJ_POS_MIN, OBJ_POS_MAX = _parse_vec3_range(args.obj_pos, "obj_pos")
    else:
        OBJ_POS_MIN, OBJ_POS_MAX = (-0.3, -0.2, 0.35), (0.3, 0.2, 0.5)
except Exception as _exc:
    raise SystemExit(f"Invalid --obj_pos value: {args.obj_pos} ({_exc})")

try:
    if args.obj_rot:
        OBJ_ROT_MIN, OBJ_ROT_MAX = _parse_vec3_range(args.obj_rot, "obj_rot")
    else:
        OBJ_ROT_MIN, OBJ_ROT_MAX = (0, -45, 0), (0, 45, 360)
except Exception as _exc:
    raise SystemExit(f"Invalid --obj_rot value: {args.obj_rot} ({_exc})")

# Distractor position/rotation/scale ranges
try:
    if args.dist_pos:
        DIST_POS_MIN, DIST_POS_MAX = _parse_vec3_range(args.dist_pos, "dist_pos")
    else:
        DIST_POS_MIN, DIST_POS_MAX = (-2, -2, 0), (2, 2, 0)
except Exception as _exc:
    raise SystemExit(f"Invalid --dist_pos value: {args.dist_pos} ({_exc})")

try:
    if args.dist_rot:
        DIST_ROT_MIN, DIST_ROT_MAX = _parse_vec3_range(args.dist_rot, "dist_rot")
    else:
        DIST_ROT_MIN, DIST_ROT_MAX = (0, 0, 0), (0, 30, 360)
except Exception as _exc:
    raise SystemExit(f"Invalid --dist_rot value: {args.dist_rot} ({_exc})")

try:
    if args.dist_scale:
        DIST_SCALE_MODE, DIST_SCALE_MIN, DIST_SCALE_MAX = _parse_object_scale_arg(args.dist_scale)
    else:
        # Warehouse distractors are articulated robot assets; scaling them often
        # creates disjoint joints that PhysX snaps to the origin.
        if str(args.distractors).lower() == "warehouse":
            DIST_SCALE_MODE, DIST_SCALE_MIN, DIST_SCALE_MAX = "scalar", 1.0, 1.0
        else:
            DIST_SCALE_MODE, DIST_SCALE_MIN, DIST_SCALE_MAX = "scalar", 1.0, 1.5
except Exception as _exc:
    raise SystemExit(f"Invalid --dist_scale value: {args.dist_scale} ({_exc})")

if str(args.distractors).lower() == "warehouse" and not _is_unit_scale(
    DIST_SCALE_MODE, DIST_SCALE_MIN, DIST_SCALE_MAX
):
    print(
        "[SDG] Warning: --distractors warehouse uses articulated robots; "
        "non-unit --dist_scale can cause joint snapping/disjointed robots."
    )

# Resolve per-asset classes with strict validation when multi-asset
if len(CUSTOM_ASSET_PATHS) > 1:
    if not args.object_classes:
        raise SystemExit(
            "Multiple assets provided but --object_classes not set. "
            "Provide exactly one class name per asset."
        )
    if len(args.object_classes) != len(CUSTOM_ASSET_PATHS):
        raise SystemExit(
            f"Mismatch: {len(CUSTOM_ASSET_PATHS)} asset(s) but {len(args.object_classes)} class(es). "
            "Provide exactly one class per asset."
        )
    ASSET_CLASSES = list(args.object_classes)
else:
    # Single asset path: default to --object_class (backward compatible)
    ASSET_CLASSES = [OBJECT_CLASS]

# Unique classes in first-seen order (stable ids across splits)
UNIQUE_CLASSES = []
_seen = set()
for c in ASSET_CLASSES:
    if c not in _seen:
        UNIQUE_CLASSES.append(c)
        _seen.add(c)

# App config
CONFIG = {
    "renderer": "RayTracedLighting",
    "headless": args.headless,
    "width": args.width,
    "height": args.height,
    "num_frames": args.num_frames,
}

simulation_app = SimulationApp(launch_config=CONFIG)

# Scene (environment)
ENV_URL = "/Isaac/Environments/Simple_Warehouse/warehouse.usd"

import carb
import omni
import omni.client
import omni.usd
from omni.isaac.core.utils.nucleus import get_assets_root_path
from omni.isaac.core.utils.stage import get_current_stage, open_stage
from pxr import Semantics, Usd, UsdGeom, Sdf, UsdShade, Gf
import omni.replicator.core as rep
from omni.replicator.core import AnnotatorRegistry
from omni.replicator.core.scripts.writers_default import CocoWriter
from omni.isaac.core.utils.semantics import get_semantics  # noqa
import numpy as np

# Replicator settings
rep.settings.carb_settings("/omni/replicator/RTSubframes", 4)


# Your object(s) (resolved at runtime)
def get_custom_asset_paths():
    return CUSTOM_ASSET_PATHS

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WAREHOUSE_ROBOT_CONFIG = os.path.join(SCRIPT_DIR, "warehouse_robots.default.yaml")

# Conservative default articulated distractor set.
DEFAULT_WAREHOUSE_ROBOT_PATHS = [
    "/Isaac/Robots/UniversalRobots/ur3e/ur3e.usd",
    "/Isaac/Robots/Ufactory/lite6/lite6.usd",
    "/Isaac/Robots/Ufactory/uf850/uf850.usd",
    "/Isaac/Robots/Ufactory/xarm6/xarm6.usd",
]

# Legacy controls retained for backward compatibility when no explicit robot list/config is used.
FRANKA_DISTRACTOR_VARIANTS = {
    "panda": "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",
    "panda_instanceable": "/Isaac/Robots/FrankaRobotics/FrankaEmika/panda_instanceable.usd",
    "fr3": "/Isaac/Robots/FrankaRobotics/FrankaFR3/fr3.usd",
    "factory_franka": "/Isaac/Robots/FrankaRobotics/FactoryFranka/factory_franka.usd",
    "factory_franka_instanceable": "/Isaac/Robots/FrankaRobotics/FactoryFranka/factory_franka_instanceable.usd",
    "none": "",
}
WAREHOUSE_UNSTABLE_DISTRACTORS = {
    "/Isaac/Robots/FrankaRobotics/FrankaPanda/franka.usd",
    "/Isaac/Robots/FrankaRobotics/FrankaEmika/panda_instanceable.usd",
    "/Isaac/Robots/FrankaRobotics/FactoryFranka/factory_franka.usd",
    "/Isaac/Robots/FrankaRobotics/FactoryFranka/factory_franka_instanceable.usd",
    "/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd",
    "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd",
    "/Isaac/Robots/Ufactory/xarm_gripper/xarm_gripper.usd",
    "/Isaac/Robots/Ufactory/lite6_gripper/uf_lite_gripper.usd",
}

DISTRACTORS_ADDITIONAL = [
    "/Isaac/Environments/Hospital/Props/Pharmacy_Low.usd",
    "/Isaac/Environments/Hospital/Props/SM_BedSideTable_01b.usd",
    "/Isaac/Environments/Hospital/Props/SM_BooksSet_26.usd",
    "/Isaac/Environments/Hospital/Props/SM_BottleB.usd",
    "/Isaac/Environments/Hospital/Props/SM_BottleA.usd",
    "/Isaac/Environments/Hospital/Props/SM_BottleC.usd",
    "/Isaac/Environments/Hospital/Props/SM_Cart_01a.usd",
    "/Isaac/Environments/Hospital/Props/SM_Chair_02a.usd",
    "/Isaac/Environments/Hospital/Props/SM_Chair_01a.usd",
    "/Isaac/Environments/Hospital/Props/SM_Computer_02b.usd",
    "/Isaac/Environments/Hospital/Props/SM_Desk_04a.usd",
    "/Isaac/Environments/Hospital/Props/SM_DisposalStand_02.usd",
    "/Isaac/Environments/Hospital/Props/SM_FirstAidKit_01a.usd",
    "/Isaac/Environments/Hospital/Props/SM_GasCart_01c.usd",
    "/Isaac/Environments/Hospital/Props/SM_Gurney_01b.usd",
    "/Isaac/Environments/Hospital/Props/SM_HospitalBed_01b.usd",
    "/Isaac/Environments/Hospital/Props/SM_MedicalBag_01a.usd",
    "/Isaac/Environments/Hospital/Props/SM_Mirror.usd",
    "/Isaac/Environments/Hospital/Props/SM_MopSet_01b.usd",
    "/Isaac/Environments/Hospital/Props/SM_SideTable_02a.usd",
    "/Isaac/Environments/Hospital/Props/SM_SupplyCabinet_01c.usd",
    "/Isaac/Environments/Hospital/Props/SM_SupplyCart_01e.usd",
    "/Isaac/Environments/Hospital/Props/SM_TrashCan.usd",
    "/Isaac/Environments/Hospital/Props/SM_Washbasin.usd",
    "/Isaac/Environments/Hospital/Props/SM_WheelChair_01a.usd",
    "/Isaac/Environments/Office/Props/SM_WaterCooler.usd",
    "/Isaac/Environments/Office/Props/SM_TV.usd",
    "/Isaac/Environments/Office/Props/SM_TableC.usd",
    "/Isaac/Environments/Office/Props/SM_Recliner.usd",
    "/Isaac/Environments/Office/Props/SM_Personenleitsystem_Red1m.usd",
    "/Isaac/Environments/Office/Props/SM_Lamp02_162.usd",
    "/Isaac/Environments/Office/Props/SM_Lamp02.usd",
    "/Isaac/Environments/Office/Props/SM_HandDryer.usd",
    "/Isaac/Environments/Office/Props/SM_Extinguisher.usd",
]

# Random floor/wall textures (unchanged)
TEXTURES = [
    "/Isaac/Materials/Textures/Patterns/nv_asphalt_yellow_weathered.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_tile_hexagonal_green_white.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_rubber_woven_charcoal.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_granite_tile.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_tile_square_green.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_marble.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_brick_reclaimed.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_concrete_aged_with_lines.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_wooden_wall.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_stone_painted_grey.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_wood_shingles_brown.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_tile_hexagonal_various.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_carpet_abstract_pattern.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_wood_siding_weathered_green.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_animalfur_pattern_greys.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_artificialgrass_green.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_bamboo_desktop.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_brick_reclaimed.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_brick_red_stacked.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_fireplace_wall.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_fabric_square_grid.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_granite_tile.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_marble.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_gravel_grey_leaves.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_plastic_blue.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_stone_red_hatch.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_stucco_red_painted.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_rubber_woven_charcoal.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_stucco_smooth_blue.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_wood_shingles_brown.jpg",
    "/Isaac/Materials/Textures/Patterns/nv_wooden_wall.jpg",
]

def get_local_material_files():
    """Return list of ALL local USD material file paths discovered under material directories.

    Recursively scans each directory in LOCAL_MATERIAL_DIRS for files ending in `.usd`.
    Note: actual `UsdShade.Material` prims are validated per-file before import.
    """
    paths = []
    seen = set()
    for mat_dir in LOCAL_MATERIAL_DIRS:
        if not os.path.isdir(mat_dir):
            continue
        for root, _dirs, files in os.walk(mat_dir):
            for fname in files:
                if not fname.lower().endswith(".usd"):
                    continue
                p = os.path.join(root, fname)
                if p not in seen:
                    paths.append(p)
                    seen.add(p)
    return paths

# === Online MDL materials to include as well ===
ONLINE_MDL_URLS = [
    "https://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Metals/Cast_Metal_Silver_Vein.mdl",
    "http://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Metals/Aluminum_Polished.mdl",
    "http://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Metals/Steel_Stainless.mdl",
    "http://omniverse-content-production.s3.us-west-2.amazonaws.com/Materials/2023_1/Base/Metals/Copper.mdl",
]

# ---------- helpers ----------

def normalize_asset_path(p: str) -> str:
    """Return a path usable by USD regardless of current stage root."""
    p = os.path.expanduser(p)
    if p.startswith(("file://", "omniverse://", "http://", "https://")):
        return p
    if os.path.isabs(p):
        return "file://" + p
    return p


def update_semantics(stage, keep_semantics=[]):
    """Remove semantics from the stage except for keep_semantic classes."""
    for prim in stage.Traverse():
        if prim.HasAPI(Semantics.SemanticsAPI):
            processed_instances = set()
            for prop in prim.GetProperties():
                if not Semantics.SemanticsAPI.IsSemanticsAPIPath(prop.GetPath()):
                    continue
                instance_name = prop.SplitName()[1]
                if instance_name in processed_instances:
                    continue
                processed_instances.add(instance_name)
                sem = Semantics.SemanticsAPI.Get(prim, instance_name)
                type_attr = sem.GetSemanticTypeAttr()
                data_attr = sem.GetSemanticDataAttr()
                keep = False
                for semantic_class in keep_semantics:
                    if data_attr.Get() == semantic_class:
                        keep = True
                        break
                if not keep:
                    prim.RemoveProperty(type_attr.GetName())
                    prim.RemoveProperty(data_attr.GetName())
                    prim.RemoveAPI(Semantics.SemanticsAPI, instance_name)


_ASSETS_ROOT_PATH = None


def _get_assets_root_cached() -> str:
    global _ASSETS_ROOT_PATH
    if _ASSETS_ROOT_PATH is None:
        _ASSETS_ROOT_PATH = get_assets_root_path()
        if _ASSETS_ROOT_PATH is None:
            raise Exception("Nucleus server not found, could not access Isaac Sim assets folder")
    return _ASSETS_ROOT_PATH


def prefix_with_isaac_asset_server(relative_path: str) -> str:
    return _get_assets_root_cached() + relative_path


def _dedupe_keep_order(items):
    seen = set()
    out = []
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _normalize_robot_asset_path(path: str) -> str:
    p = str(path).strip().strip('"').strip("'")
    if not p:
        return ""
    if p.startswith(("omniverse://", "http://", "https://", "file://")):
        return p
    if p.startswith("/"):
        return p
    return "/" + p


def _resolve_robot_asset_url(path: str) -> str:
    p = _normalize_robot_asset_path(path)
    if not p:
        return ""
    if p.startswith(("omniverse://", "http://", "https://", "file://")):
        return p
    if p.startswith("/Isaac/"):
        return prefix_with_isaac_asset_server(p)
    return prefix_with_isaac_asset_server("/Isaac/" + p.lstrip("/"))


def _resolve_optional_path(path: str) -> str:
    p = _expand_path(path)
    if os.path.isfile(p):
        return p
    if os.path.isabs(path):
        return p
    return os.path.join(SCRIPT_DIR, path)


def _parse_warehouse_robot_config(config_path: str) -> Tuple[List[str], Optional[int]]:
    if not os.path.isfile(config_path):
        raise SystemExit(f"Warehouse robot config file not found: {config_path}")

    robots: List[str] = []
    repeat: Optional[int] = None

    with open(config_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.split("#", 1)[0].strip()
            if not line:
                continue
            if line.startswith("-"):
                item = _normalize_robot_asset_path(line[1:].strip())
                if item:
                    robots.append(item)
                continue
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip().lower()
                value = value.strip()
                if key == "repeat" and value:
                    try:
                        repeat = int(value)
                    except Exception as exc:
                        raise SystemExit(
                            f"Invalid repeat value in warehouse robot config '{config_path}': {value} ({exc})"
                        )
                continue

    return robots, repeat


def _legacy_warehouse_robot_paths() -> List[str]:
    franka_path = FRANKA_DISTRACTOR_VARIANTS.get(args.franka_distractor_variant, "")
    base = [
        "/Isaac/Robots/UniversalRobots/ur3e/ur3e.usd",
        "/Isaac/Robots/UniversalRobots/ur5e/ur5e.usd",
        "/Isaac/Robots/UniversalRobots/ur10e/ur10e.usd",
        "/Isaac/Robots/Ufactory/lite6/lite6.usd",
        "/Isaac/Robots/Ufactory/uf850/uf850.usd",
        "/Isaac/Robots/Ufactory/xarm6/xarm6.usd",
        "/Isaac/Robots/Ufactory/xarm_gripper/xarm_gripper.usd",
        "/Isaac/Robots/Ufactory/lite6_gripper/uf_lite_gripper.usd",
    ]
    if franka_path:
        base.append(franka_path)
    base.extend(_normalize_robot_asset_path(p) for p in (args.extra_warehouse_robot_paths or []))
    base = [p for p in _dedupe_keep_order(base) if p]
    if not args.allow_unstable_warehouse_robots:
        base = [p for p in base if p not in WAREHOUSE_UNSTABLE_DISTRACTORS]
    return base


def _resolve_warehouse_robot_inputs() -> Tuple[List[str], int, str]:
    config_paths: List[str] = []
    config_repeat: Optional[int] = None
    source = "built-in-default"

    config_file = None
    if args.warehouse_robot_config:
        config_file = _resolve_optional_path(args.warehouse_robot_config)
    elif os.path.isfile(DEFAULT_WAREHOUSE_ROBOT_CONFIG):
        config_file = DEFAULT_WAREHOUSE_ROBOT_CONFIG

    if config_file:
        config_paths, config_repeat = _parse_warehouse_robot_config(config_file)
        source = f"config:{config_file}"

    if args.warehouse_robot_paths:
        robot_paths = [_normalize_robot_asset_path(p) for p in args.warehouse_robot_paths]
        source = "cli:--warehouse_robot_paths"
    else:
        legacy_requested = bool(args.extra_warehouse_robot_paths) or args.allow_unstable_warehouse_robots or (
            args.franka_distractor_variant != "fr3"
        )
        if legacy_requested and not args.warehouse_robot_config:
            robot_paths = _legacy_warehouse_robot_paths()
            source = "legacy-options"
        elif config_paths:
            robot_paths = [_normalize_robot_asset_path(p) for p in config_paths]
        else:
            robot_paths = list(DEFAULT_WAREHOUSE_ROBOT_PATHS)

    robot_paths = [p for p in _dedupe_keep_order(robot_paths) if p]
    if not robot_paths:
        robot_paths = list(DEFAULT_WAREHOUSE_ROBOT_PATHS)
        source = "built-in-default(fallback)"

    if args.warehouse_robot_repeat is not None:
        repeat = int(args.warehouse_robot_repeat)
    elif config_repeat is not None:
        repeat = int(config_repeat)
    else:
        repeat = 2
    repeat = max(1, repeat)

    return robot_paths, repeat, source


def _filter_existing_robot_assets(robot_paths: List[str]) -> Tuple[List[str], List[str]]:
    existing_urls = []
    missing = []
    for raw in robot_paths:
        try:
            resolved = _resolve_robot_asset_url(raw)
            if not resolved:
                missing.append(raw)
                continue
            status, _entry = omni.client.stat(resolved)
            if status == omni.client.Result.OK:
                existing_urls.append(resolved)
            else:
                missing.append(raw)
        except Exception:
            missing.append(raw)
    return existing_urls, missing


def full_distractors_list(distractor_type="warehouse"):
    full_dist_list = []
    if distractor_type == "warehouse":
        warehouse_paths, repeat, source = _resolve_warehouse_robot_inputs()
        existing_urls, missing = _filter_existing_robot_assets(warehouse_paths)

        if missing:
            carb.log_warn(
                "[SDG] Skipping %d warehouse robot asset path(s) not available in this Isaac asset source."
                % len(missing)
            )

        if not existing_urls:
            carb.log_error(
                "[SDG] No valid warehouse robot distractor assets available. "
                "Set --warehouse_robot_paths or --warehouse_robot_config."
            )
            return full_dist_list

        carb.log_info(
            "[SDG] Warehouse robots source=%s count=%d repeat=%d"
            % (source, len(existing_urls), repeat)
        )
        for _ in range(repeat):
            full_dist_list.extend(existing_urls)
    elif distractor_type == "additional":
        for d in DISTRACTORS_ADDITIONAL:
            full_dist_list.append(prefix_with_isaac_asset_server(d))
    else:
        print("No Distractors being added to the current scene for SDG")
    return full_dist_list


def full_textures_list():
    return [prefix_with_isaac_asset_server(t) for t in TEXTURES]


def add_custom_objects():
    """Spawn via Replicator first; if nothing appears, fall back to USD references under /World."""
    stage = get_current_stage()
    asset_paths = [normalize_asset_path(p) for p in get_custom_asset_paths()]

    # Warn early if the asset file is missing
    for ap in asset_paths:
        ap_fs = ap.replace("file://", "") if ap.startswith("file://") else ap
        if ap.startswith("http") or ap.startswith("omniverse://"):
            continue
        if not os.path.isfile(ap_fs):
            carb.log_warn(f"[SDG] Model USD not found at {ap_fs}. The object may fail to spawn.")

    rep_obj_list = []
    for p, cls in zip(asset_paths, ASSET_CLASSES):
        rep_obj_list.append(
            rep.create.from_usd(p, semantics=[("class", cls)], count=args.instances_per_asset)
        )
    rep_custom_group = rep.create.group(rep_obj_list)

    for _ in range(10):
        simulation_app.update()

    found_replicator_instances = False
    for prim in stage.Traverse():
        if str(prim.GetPath()).startswith("/Replicator/Ref_Xform"):
            found_replicator_instances = True
            break

    if found_replicator_instances:
        carb.log_info("[SDG] Spawned via Replicator (Ref_Xform found).")
        return rep_custom_group

    carb.log_warn("[SDG] Replicator instances not found; falling back to USD references under /World.")
    # For fallback, reference each asset FALLBACK_COUNT times and tag with its class
    for aidx, (src, cls) in enumerate(zip(asset_paths, ASSET_CLASSES)):
        for k in range(FALLBACK_COUNT):
            path = f"/World/{OBJECT_PRIM_PREFIX}_{aidx:02d}_{k:02d}"
            xform = UsdGeom.Xform.Define(stage, Sdf.Path(path))
            prim = xform.GetPrim()
            prim.GetReferences().ClearReferences()
            prim.GetReferences().AddReference(src)
            sem = Semantics.SemanticsAPI.Apply(prim, f"{cls}_sem")
            sem.GetSemanticTypeAttr().Set("class")
            sem.GetSemanticDataAttr().Set(cls)

    for _ in range(10):
        simulation_app.update()

    return rep.get.prims(path_pattern=f"/World/{OBJECT_PRIM_PREFIX}_*")


def add_distractors(distractor_type="warehouse"):
    full_distractors = full_distractors_list(distractor_type)
    distractors = [rep.create.from_usd(path, count=1) for path in full_distractors]
    return rep.create.group(distractors)


def run_orchestrator():
    rep.orchestrator.run()
    while not rep.orchestrator.get_is_started():
        simulation_app.update()
    while rep.orchestrator.get_is_started():
        simulation_app.update()
    rep.BackendDispatch.wait_until_done()
    rep.orchestrator.stop()
    # stop() only requests the stop; wait_until_complete() reaches STOPPED, which runs
    # Writer.on_final_frame() (final COCO JSON dump) and flushes the backend. Without it,
    # frames after the last periodic dump (every 25 frames) are missing from the JSON.
    rep.orchestrator.wait_until_complete()


class CocoMaskWriter(CocoWriter):
    """CocoWriter that also fills each annotation's `segmentation` with the instance mask.

    The stock CocoWriter (omni.replicator.core 1.12.x, writers_default/coco.py) always writes
    `"segmentation": []`. Here each bounding box is matched by prim path to its instance in the
    `instance_segmentation_fast` annotator; the mask is stored as uncompressed COCO RLE
    (column-major run lengths, starting with background), which is exact for thin/1-px parts.
    """

    def __init__(self, output_dir, **kwargs):
        super().__init__(output_dir, **kwargs)
        self.annotators.append(
            AnnotatorRegistry.get_annotator(
                "instance_segmentation_fast", init_params={"semanticTypes": self.semantic_types}
            )
        )

    def write(self, data: dict):
        # CocoWriter.write() visits the render products in this same order.
        self._instance_data = iter([rp["instance_segmentation_fast"] for rp in data["renderProducts"].values()])
        super().write(data)

    def _write_annotation_segments(self, annotator_dict, image_id):
        first_new = len(self.coco_annotation_dict["annotations"])
        super()._write_annotation_segments(annotator_dict, image_id)
        inst = next(self._instance_data)
        path_to_id = {str(path): int(i) for i, path in inst["idToLabels"].items()}
        new_entries = self.coco_annotation_dict["annotations"][first_new:]
        for entry, prim_path in zip(new_entries, annotator_dict["primPaths"]):
            # The stock writer uses an inclusive x_max/y_max but stores w = x_max - x_min;
            # COCO width/height count pixels, so add 1 (a 1-px object would otherwise be 0 wide).
            entry["bbox"][2] += 1
            entry["bbox"][3] += 1
            entry["area"] = float(entry["bbox"][2] * entry["bbox"][3])
            inst_id = path_to_id.get(str(prim_path))
            if inst_id is not None:
                mask = inst["data"] == inst_id
                entry["segmentation"] = _mask_to_coco_rle(mask)
                entry["area"] = float(mask.sum())  # COCO: area of the mask, not of the box


def _mask_to_coco_rle(mask):
    flat = mask.ravel(order="F").astype(np.uint8)
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    counts = np.diff(np.concatenate(([0], change, [flat.size]))).tolist()
    if flat[0]:
        counts = [0] + counts
    return {"size": [int(mask.shape[0]), int(mask.shape[1])], "counts": counts}


rep.WriterRegistry.register(CocoMaskWriter)


# ---------- material helpers ----------

def ensure_looks_scope(scope_path: str = "/World/Looks"):
    stage = get_current_stage()
    if not stage.GetPrimAtPath(scope_path):
        UsdGeom.Scope.Define(stage, Sdf.Path(scope_path))


def make_mdl_material(mdl_url: str, material_name: str, looks_scope: str = "/World/Looks") -> str:
    """
    Create a USD MDL Material prim and return its path (string).
    Uses CreateMdlMaterialPrimCommand (Kit/Isaac Sim 5.0).
    """
    ensure_looks_scope(looks_scope)
    mat_path = f"{looks_scope}/{material_name}"
    stage = get_current_stage()
    if stage.GetPrimAtPath(mat_path):
        carb.log_info(f"[SDG] Reusing existing MDL material at {mat_path}")
        return mat_path

    try:
        import omni.kit.commands
        omni.kit.commands.execute(
            "CreateMdlMaterialPrimCommand",
            mtl_url=mdl_url,
            mtl_name=material_name,
            mtl_path=mat_path,
        )
        carb.log_info(f"[SDG] Created MDL material: {material_name} from {mdl_url}")
    except Exception as exc:
        carb.log_error(f"[SDG] Failed to create MDL material {material_name}: {exc}")
        return ""
    return mat_path


def import_usd_material(material_usd_path: str, looks_scope: str = "/World/Looks", prim_hint: str = None) -> str:
    """
    Import a UsdShade.Material from a local USD file into the stage under looks_scope.
    Returns the new material prim path (e.g. /World/Looks/Aluminum_Brushed).
    If prim_hint is provided, it is used as the path INSIDE the source file.
    """
    stage = get_current_stage()
    ensure_looks_scope(looks_scope)
    file_url = normalize_asset_path(material_usd_path)

    # open source stage to find a UsdShade.Material prim if no hint
    internal_mat_path = prim_hint
    if internal_mat_path is None:
        src = Usd.Stage.Open(file_url)
        if not src:
            carb.log_error(f"[SDG] Cannot open material file: {file_url}")
            return ""
        dp = src.GetDefaultPrim()
        if dp and dp.IsA(UsdShade.Material):
            internal_mat_path = dp.GetPath().pathString
        else:
            for p in src.Traverse():
                if p.IsA(UsdShade.Material):
                    internal_mat_path = p.GetPath().pathString
                    break
        if internal_mat_path is None:
            carb.log_error(f"[SDG] No UsdShade.Material found in {file_url}")
            return ""

    def _sanitize_prim_name(name: str) -> str:
        # Replace invalid characters and ensure a valid USD identifier
        import re
        # Replace any non-word character with underscore
        s = re.sub(r"[^A-Za-z0-9_]", "_", name)
        # Ensure it does not start with a digit
        if not s or s[0].isdigit():
            s = "M_" + s
        return s

    base = os.path.splitext(os.path.basename(material_usd_path))[0]
    if base.endswith(".Material"):
        base = base[:-9]
    base = _sanitize_prim_name(base)

    # If we were given a specific prim inside the material file, incorporate it
    # into the material name to avoid collisions when a single USD contains
    # multiple UsdShade.Material prims.
    comp = None
    if prim_hint:
        try:
            comp = os.path.basename(str(prim_hint))
        except Exception:
            comp = None
    if comp:
        comp = _sanitize_prim_name(comp)
        mat_name = f"{base}__{comp}"
    else:
        mat_name = base

    mat_path = f"{looks_scope}/{mat_name}"

    if get_current_stage().GetPrimAtPath(mat_path):
        carb.log_info(f"[SDG] Material {mat_path} already exists, reusing.")
        return mat_path

    # Create a Material prim that references the source material prim inside the .usd
    material = UsdShade.Material.Define(get_current_stage(), Sdf.Path(mat_path))
    mprim = get_current_stage().GetPrimAtPath(mat_path)
    mprim.GetReferences().ClearReferences()
    mprim.GetReferences().AddReference(file_url, internal_mat_path)
    carb.log_info(f"[SDG] Imported USD material {base} from {file_url} (prim {internal_mat_path}) to {mat_path}")
    return mat_path


def list_material_prims_in_usd(material_usd_path: str) -> list:
    """Return a list of internal prim paths for all UsdShade.Materials inside the given USD file."""
    file_url = normalize_asset_path(material_usd_path)
    try:
        src = Usd.Stage.Open(file_url)
    except Exception as exc:
        carb.log_error(f"[SDG] Cannot open material file: {file_url} ({exc})")
        return []
    if not src:
        return []
    result = []
    dp = src.GetDefaultPrim()
    if dp and dp.IsA(UsdShade.Material):
        result.append(dp.GetPath().pathString)
    for p in src.Traverse():
        if p.IsA(UsdShade.Material):
            s = p.GetPath().pathString
            if s not in result:
                result.append(s)
    return result


def _find_model_bind_targets():
    """
    Find prims to bind the material to.
    Prefer binding on '/Replicator/Ref_Xform_*/Ref' so it cascades to children.
    Fall back to '/World/<prefix>_*' if we used the manual USD reference path.
    """
    stage = get_current_stage()
    targets = []

    for prim in stage.Traverse():
        p = str(prim.GetPath())
        # prefer the 'Ref' prim placed by Replicator (it holds the reference to the asset)
        if p.startswith("/Replicator/Ref_Xform") and p.endswith("/Ref"):
            targets.append(p)

    if not targets:
        world_prefix = f"/World/{OBJECT_PRIM_PREFIX}_"
        for prim in stage.Traverse():
            p = str(prim.GetPath())
            if p.startswith(world_prefix):
                targets.append(p)

    return targets


def assign_random_materials_to_targets(material_paths):
    """
    Given a list of material prim paths (in-stage, e.g. '/World/Looks/Aluminum_Brushed'),
    assign randomly one to each model target prim (once). This keeps materials constant during a run.
    """
    if not material_paths:
        carb.log_warn("[SDG] No material paths supplied for assignment.")
        return

    stage = get_current_stage()
    targets = _find_model_bind_targets()
    if not targets:
        carb.log_warn("[SDG] No targets found to bind materials.")
        return

    # For each target, pick a random material and bind using UsdShade
    for t in targets:
        chosen = random.choice(material_paths)
        mat = UsdShade.Material.Get(stage, Sdf.Path(chosen))
        if not mat:
            carb.log_warn(f"[SDG] Material not found in stage: {chosen}; skipping target {t}")
            continue
        UsdShade.MaterialBindingAPI(stage.GetPrimAtPath(t)).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    carb.log_info(f"[SDG] Assigned {len(material_paths)} materials randomly to {len(targets)} targets.")


def randomize_environment(textures):
    """Lights and floor/wall materials; call inside a Replicator trigger block."""
    # Lighting randomization
    with rep.get.prims(path_pattern="RectLight"):
        if args.white_lights:  # near-white, warm to cool: object colour stays the class cue
            rep.modify.attribute("color", rep.distribution.uniform((0.85, 0.85, 0.85), (1.0, 1.0, 1.0)))
        else:
            rep.modify.attribute("color", rep.distribution.uniform((0, 0, 0), (1, 1, 1)))
        rep.modify.attribute("intensity", rep.distribution.normal(300_000.0, 700_000.0))
        rep.modify.visibility(rep.distribution.choice([True, False, False, False, False, False, False]))

    # Floor & wall materials (OmniPBR)
    random_mat_floor = rep.create.material_omnipbr(
        diffuse_texture=rep.distribution.choice(textures),
        roughness=rep.distribution.uniform(0, 1),
        metallic=rep.distribution.choice([0, 1]),
        emissive_texture=rep.distribution.choice(textures),
        emissive_intensity=rep.distribution.uniform(0, 1000),
    )
    with rep.get.prims(path_pattern="SM_Floor"):
        rep.randomizer.materials(random_mat_floor)

    random_mat_wall = rep.create.material_omnipbr(
        diffuse_texture=rep.distribution.choice(textures),
        roughness=rep.distribution.uniform(0, 1),
        metallic=rep.distribution.choice([0, 1]),
        emissive_texture=rep.distribution.choice(textures),
        emissive_intensity=rep.distribution.uniform(0, 1000),
    )
    with rep.get.prims(path_pattern="SM_Wall"):
        rep.randomizer.materials(random_mat_wall)


def attach_writers(render_product):
    """COCO (+ optional pose ground truth) writers on the render product."""
    # Writer (COCO for YOLOv8)
    writer = rep.WriterRegistry.get("CocoMaskWriter")
    output_directory = args.data_dir
    print("Outputting data to ", output_directory)

    # COCO categories: build from unique classes with stable ids 1..N
    coco_categories = {
        cls: {"id": i + 1, "name": cls, "color": [255, 0, 0]}
        for i, cls in enumerate(UNIQUE_CLASSES)
    }

    # CocoWriter's keyword is `coco_categories`; unknown kwargs (the former `categories=`,
    # `write_rgb=`, `write_instance=`, ...) are swallowed by **kwargs and silently ignored.
    writer.initialize(
        output_dir=output_directory,
        coco_categories=coco_categories,
    )

    writer.attach(render_product)

    # Optional pose ground truth for the perception test set (P0.3): the same frames as the COCO writer, with
    # metric depth, camera intrinsics/extrinsics and each instance's 3D box with its local-to-world transform.
    if args.ground_truth_dir:
        gt_writer = rep.WriterRegistry.get("BasicWriter")
        gt_writer.initialize(
            output_dir=args.ground_truth_dir,
            rgb=True,
            distance_to_image_plane=True,
            camera_params=True,
            bounding_box_3d=True,
            instance_segmentation=True,
            colorize_instance_segmentation=False,
        )
        gt_writer.attach(render_product)
        print("Outputting pose ground truth to ", args.ground_truth_dir)


def run_bin_piles(stage, textures, material_prim_paths):
    """--bin_piles: per pile, randomize lights/materials/bin colour, drop and settle objects, render several views."""
    import math
    import time
    import bin_pile

    def sample_scale():
        if OBJ_SCALE_MODE == "scalar":
            s = random.uniform(OBJ_SCALE_MIN, OBJ_SCALE_MAX)
            return (s, s, s)
        return tuple(random.uniform(a, b) for a, b in zip(OBJ_SCALE_MIN, OBJ_SCALE_MAX))

    def bind_visual_material(prim):
        if args.keep_asset_materials or not material_prim_paths:
            return
        mat = UsdShade.Material.Get(stage, Sdf.Path(random.choice(material_prim_paths)))
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)

    pile = bin_pile.BinPile(stage, simulation_app, args, [normalize_asset_path(p) for p in CUSTOM_ASSET_PATHS],
                            ASSET_CLASSES, sample_scale, bind_visual_material)
    replicator_root = stage.GetPrimAtPath("/Replicator")
    distractor_prims = [p for p in replicator_root.GetChildren() if p.GetName().startswith("Ref_Xform")] \
        if replicator_root else []

    # Captures are triggered manually (object_based_sdg.py pattern); per-pile randomizers run on a custom event.
    rep.orchestrator.set_capture_on_play(False)
    with rep.trigger.on_custom_event(event_name="randomize_bin_pile_scene"):
        randomize_environment(textures)
        # Bin look per pile: one of three material families (maintainer: bins of different colours and materials).
        bin_plastic = rep.create.material_omnipbr(  # coloured plastic tote, matte to semi-gloss
            diffuse=rep.distribution.uniform((0.02, 0.02, 0.02), (0.9, 0.9, 0.9)),
            roughness=rep.distribution.uniform(0.3, 0.9),
            metallic=0.0,
        )
        bin_metal = rep.create.material_omnipbr(  # stainless or painted steel bin: metallic, reflective
            diffuse=rep.distribution.uniform((0.35, 0.35, 0.35), (0.9, 0.9, 0.9)),
            roughness=rep.distribution.uniform(0.05, 0.45),
            metallic=1.0,
        )
        bin_textured = rep.create.material_omnipbr(  # worn / printed / wooden-looking: the floor texture pool
            diffuse_texture=rep.distribution.choice(textures),
            roughness=rep.distribution.uniform(0.2, 0.9),
            metallic=rep.distribution.choice([0.0, 0.0, 1.0]),
        )
        for look, mat in zip(bin_pile.BIN_LOOKS, (bin_plastic, bin_metal, bin_textured)):
            with rep.get.prims(path_pattern=f"{bin_pile.BIN_VISUAL}/{look}$"):
                rep.randomizer.materials(mat)

    attach_writers(rep.create.render_product(bin_pile.CAMERA, (CONFIG["width"], CONFIG["height"])))
    if distractor_prims:  # Replicator spawns them at the origin, inside the bin: move them out before physics starts
        pile.place_distractors(distractor_prims, DIST_POS_MIN, DIST_POS_MAX, DIST_ROT_MIN, DIST_ROT_MAX)
    bin_pile.start_physics(simulation_app)

    num_frames = CONFIG["num_frames"]
    num_piles = math.ceil(num_frames / args.pile_views)
    frame = 0
    for k in range(num_piles):
        t0 = time.perf_counter()
        if distractor_prims:
            pile.place_distractors(distractor_prims, DIST_POS_MIN, DIST_POS_MAX, DIST_ROT_MIN, DIST_ROT_MAX)
        pile.randomize_light()
        pile.randomize_bin_look()
        stats = pile.build()
        t1 = time.perf_counter()
        for v in range(min(args.pile_views, num_frames - frame)):
            pile.random_view()
            if v == 0:  # per-pile randomizers run inside the next step (object_based_sdg.py pattern)
                rep.utils.send_og_event(event_name="randomize_bin_pile_scene")
            rep.orchestrator.step(delta_time=0.0)
            frame += 1
        carb.log_warn(f"[SDG] Pile {k + 1}/{num_piles}: {stats}; render {time.perf_counter() - t1:.1f} s, "
                      f"pile total {time.perf_counter() - t0:.1f} s, frames {frame}/{num_frames}")
    rep.orchestrator.wait_until_complete()


# ---------- main ----------

def main():
    print(f"Loading Stage {ENV_URL}")
    open_stage(prefix_with_isaac_asset_server(ENV_URL))
    stage = get_current_stage()

    # Allow environment to finish loading
    for i in range(100):
        if i % 10 == 0:
            print(f"App update {i}..")
        simulation_app.update()

    textures = full_textures_list()
    # Bin-pile mode creates its objects per pile (bin_pile.py) instead of one Replicator group.
    rep_custom_group = None if args.bin_piles else add_custom_objects()
    rep_distractor_group = add_distractors(distractor_type=args.distractors)

    # Keep only the requested object semantics (all unique classes)
    update_semantics(stage=stage, keep_semantics=UNIQUE_CLASSES)

    # Camera (bin-pile mode uses its own USD camera above the bin)
    cam = None if args.bin_piles else rep.create.camera(clipping_range=(0.1, 1_000_000))

    # ---- Import & create materials (once) ----
    material_prim_paths = []

    # Import local USD materials (if present) and add them to the list
    local_material_files = get_local_material_files()

    if LOCAL_MATERIAL_DIRS and not local_material_files:
        locations = ", ".join(LOCAL_MATERIAL_DIRS)
        carb.log_warn(
            f"[SDG] No local USD files found under {locations}. Skipping local materials."
        )

    # For each USD file, import all UsdShade.Material prims found inside
    imported_set = set()
    for local_file in local_material_files:
        try:
            prims = list_material_prims_in_usd(local_file)
        except Exception as e:
            carb.log_error(f"[SDG] Error scanning materials in {local_file}: {e}")
            prims = []
        if not prims:
            continue
        for prim_hint in prims:
            try:
                mp = import_usd_material(local_file, prim_hint=prim_hint)
                if mp and mp not in imported_set:
                    material_prim_paths.append(mp)
                    imported_set.add(mp)
            except Exception as e:
                carb.log_error(f"[SDG] Error importing material prim {prim_hint} from {local_file}: {e}")

    # Create MDL materials from online MDL URLs and add them
    for mdlu in ONLINE_MDL_URLS:
        mdl_name = os.path.splitext(os.path.basename(mdlu))[0]
        try:
            mdl_prim_path = make_mdl_material(mdlu, mdl_name)
            if mdl_prim_path:
                material_prim_paths.append(mdl_prim_path)
        except Exception as e:
            carb.log_warn(f"[SDG] Could not create MDL material for {mdlu}: {e}")

    # wait a little for USD composition to settle
    for _ in range(10):
        simulation_app.update()

    # assign one random material from the combined set to each instance (keeps constant during run)
    if args.keep_asset_materials:
        carb.log_info("[SDG] Keeping the assets' own materials (--keep_asset_materials).")
    elif material_prim_paths:
        if not args.bin_piles:  # pile objects get theirs when spawned
            assign_random_materials_to_targets(material_prim_paths)
    else:
        carb.log_warn("[SDG] No materials were successfully created/imported; continuing without material binding.")

    if args.bin_piles:
        run_bin_piles(stage, textures, material_prim_paths)
        return

    # ---- Replicator trigger ----
    # use max_execs (num_frames)
    with rep.trigger.on_frame(max_execs=CONFIG["num_frames"]):

        # Camera motion
        with cam:
            rep.modify.pose(
                position=rep.distribution.uniform(CAM_POS_MIN, CAM_POS_MAX),
                look_at=(0, 0, 0),
            )

        # Object pose randomization (scale from CLI; default fixed 0.01)
        with rep_custom_group:
            _scale_dist = rep.distribution.uniform(OBJ_SCALE_MIN, OBJ_SCALE_MAX)
            rep.modify.pose(
                position=rep.distribution.uniform(OBJ_POS_MIN, OBJ_POS_MAX),
                rotation=rep.distribution.uniform(OBJ_ROT_MIN, OBJ_ROT_MAX),
                scale=_scale_dist,
            )

        # Distractors (if any)
        if args.distractors != "None":
            with rep_distractor_group:
                _dist_scale = (
                    rep.distribution.uniform(DIST_SCALE_MIN, DIST_SCALE_MAX)
                    if DIST_SCALE_MODE == "scalar"
                    else rep.distribution.uniform(DIST_SCALE_MIN, DIST_SCALE_MAX)
                )
                rep.modify.pose(
                    position=rep.distribution.uniform(DIST_POS_MIN, DIST_POS_MAX),
                    rotation=rep.distribution.uniform(DIST_ROT_MIN, DIST_ROT_MAX),
                    scale=_dist_scale,
                )

        randomize_environment(textures)

    render_product = rep.create.render_product(cam, (CONFIG["width"], CONFIG["height"]))
    attach_writers(render_product)

    # Run
    run_orchestrator()
    simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        carb.log_error(f"Exception: {e}")
        import traceback
        traceback.print_exc()
    finally:
        simulation_app.close()
