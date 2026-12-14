"""Standalone Blender 5.3.0 (bpy) retargeting & Unity 6.6 FBX export module."""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

try:
    import bpy  # type: ignore[import-not-found]
except ImportError:
    bpy = None  # type: ignore[assignment]


# Standard Moroccan Dance AI 13-joint BVH skeleton -> common humanoid / Mixamo / Rigify aliases
_BONE_ALIASES: dict[str, tuple[str, ...]] = {
    "Hips": (
        "hips",
        "pelvis",
        "hip",
        "root",
        "mixamorig:hips",
        "def-spine",
        "spine",
        "torso",
    ),
    "Spine": (
        "spine",
        "spine1",
        "spine_01",
        "lowerback",
        "mixamorig:spine",
        "def-spine.001",
        "def-spine.002",
        "spine.001",
    ),
    "Chest": (
        "chest",
        "upperchest",
        "spine2",
        "spine3",
        "spine_02",
        "spine_03",
        "mixamorig:spine2",
        "mixamorig:spine1",
        "def-spine.003",
        "spine.003",
    ),
    "Neck": (
        "neck",
        "neck_01",
        "mixamorig:neck",
        "def-spine.004",
        "def-neck",
    ),
    "Head": (
        "head",
        "mixamorig:head",
        "def-spine.006",
        "def-head",
    ),
    "LeftUpperArm": (
        "leftupperarm",
        "upperarm_l",
        "upper_arm.l",
        "def-upper_arm.l",
        "mixamorig:leftarm",
        "arm_l",
        "l_upperarm",
        "leftarm",
    ),
    "LeftLowerArm": (
        "leftlowerarm",
        "lowerarm_l",
        "forearm.l",
        "def-forearm.l",
        "mixamorig:leftforearm",
        "forearm_l",
        "l_forearm",
        "leftforearm",
    ),
    "RightUpperArm": (
        "rightupperarm",
        "upperarm_r",
        "upper_arm.r",
        "def-upper_arm.r",
        "mixamorig:rightarm",
        "arm_r",
        "r_upperarm",
        "rightarm",
    ),
    "RightLowerArm": (
        "rightlowerarm",
        "lowerarm_r",
        "forearm.r",
        "def-forearm.r",
        "mixamorig:rightforearm",
        "forearm_r",
        "r_forearm",
        "rightforearm",
    ),
    "LeftThigh": (
        "leftthigh",
        "leftupleg",
        "thigh_l",
        "thigh.l",
        "def-thigh.l",
        "mixamorig:leftupleg",
        "upleg_l",
        "l_thigh",
    ),
    "LeftShin": (
        "leftshin",
        "leftleg",
        "calf_l",
        "shin.l",
        "def-shin.l",
        "mixamorig:leftleg",
        "lowerleg_l",
        "l_calf",
    ),
    "RightThigh": (
        "rightthigh",
        "rightupleg",
        "thigh_r",
        "thigh.r",
        "def-thigh.r",
        "mixamorig:rightupleg",
        "upleg_r",
        "r_thigh",
    ),
    "RightShin": (
        "rightshin",
        "rightleg",
        "calf_r",
        "shin.r",
        "def-shin.r",
        "mixamorig:rightleg",
        "lowerleg_r",
        "r_calf",
    ),
}


@dataclass(frozen=True)
class BlenderLaunchConfig:
    """Arguments for launching Blender CLI with a BVH file and optional character rig."""

    bvh_path: Path
    blender_executable: Path | None = None
    character_blend_path: Path | None = None
    output_fbx_path: Path | None = None
    background: bool = False
    play: bool = True
    fps: float | None = None


def _version_sort_key(path: Path) -> tuple[int, ...]:
    """Extract numeric version tuple from a Blender installation directory name."""
    parts = re.findall(r"\d+", path.parent.name)
    return tuple(int(p) for p in parts) if parts else (0,)


def find_blender_executable(preferred_path: Path | str | None = None) -> Path | None:
    """Locate an installed Blender 5.x (or 4.x/3.x) executable on the host system."""
    if preferred_path is not None:
        candidate = Path(preferred_path).expanduser()
        if candidate.is_file():
            return candidate

    for env_var in ("BLENDER_EXECUTABLE", "BLENDER_PATH"):
        env_val = os.environ.get(env_var)
        if env_val:
            candidate = Path(env_val).expanduser()
            if candidate.is_file():
                return candidate

    which_blender = shutil.which("blender")
    if which_blender:
        candidate = Path(which_blender)
        if candidate.is_file():
            return candidate

    search_dirs: list[Path] = []
    if sys.platform.startswith("win"):
        program_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        program_files_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        local_app_data = Path(os.environ.get("LOCALAPPDATA", ""))
        search_dirs.extend(
            [
                program_files / "Blender Foundation",
                program_files_x86 / "Blender Foundation",
                program_files_x86 / "Steam" / "steamapps" / "common" / "Blender",
            ]
        )
        if str(local_app_data):
            search_dirs.append(local_app_data / "Programs" / "Blender Foundation")

        explicit_53 = program_files / "Blender Foundation" / "Blender 5.3" / "blender.exe"
        if explicit_53.is_file():
            return explicit_53

        discovered: list[Path] = []
        for root in search_dirs:
            if not root.exists():
                continue
            direct = root / "blender.exe"
            if direct.is_file():
                discovered.append(direct)
            discovered.extend(p for p in root.glob("Blender */blender.exe") if p.is_file())
        if discovered:
            discovered.sort(key=_version_sort_key, reverse=True)
            return discovered[0]
    else:
        for candidate_str in (
            "/usr/bin/blender",
            "/usr/local/bin/blender",
            "/snap/bin/blender",
            "/Applications/Blender.app/Contents/MacOS/Blender",
        ):
            candidate = Path(candidate_str)
            if candidate.is_file():
                return candidate

    return None


def build_blender_cli_command(config: BlenderLaunchConfig) -> list[str]:
    """Construct the CLI command to launch Blender and execute this retargeting script."""
    blender_exe = (
        Path(config.blender_executable).expanduser()
        if config.blender_executable is not None
        else find_blender_executable()
    )
    if blender_exe is None or not blender_exe.is_file():
        raise FileNotFoundError(
            "Blender executable not found. Install Blender 5.3.0 or set BLENDER_EXECUTABLE."
        )

    cmd: list[str] = [str(blender_exe)]
    if config.background:
        cmd.append("--background")

    cmd.extend(
        [
            "--python",
            str(Path(__file__).resolve()),
            "--",
            "--bvh",
            str(Path(config.bvh_path).resolve()),
        ]
    )

    if config.character_blend_path is not None:
        cmd.extend(["--character", str(Path(config.character_blend_path).resolve())])
    if config.output_fbx_path is not None:
        cmd.extend(["--export_fbx", str(Path(config.output_fbx_path).resolve())])
    if config.play and not config.background:
        cmd.append("--play")
    if config.fps is not None:
        cmd.extend(["--fps", f"{float(config.fps):.4f}"])

    return cmd


def launch_blender_retarget(config: BlenderLaunchConfig) -> subprocess.Popen[str]:
    """Launch Blender non-blockingly using subprocess.Popen for retargeting/playback."""
    cmd = build_blender_cli_command(config)
    popen_kwargs: dict[str, Any] = {"text": True}
    if sys.platform.startswith("win") and config.background:
        create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        if create_no_window:
            popen_kwargs["creationflags"] = create_no_window
    return subprocess.Popen(cmd, **popen_kwargs)


def _require_bpy() -> Any:
    """Return the Blender bpy module or raise a descriptive error outside Blender."""
    if bpy is None:
        raise RuntimeError(
            "bpy is only available inside Blender's Python runtime. "
            "Launch with: blender --python core/blender_retarget.py -- --bvh <file.bvh>"
        )
    return bpy


def _parse_bvh_timing(bvh_path: Path) -> tuple[int, float, float]:
    """Parse Frames and Frame Time metadata from a .bvh file."""
    frame_count = 1
    frame_time = 1.0 / 30.0
    try:
        with Path(bvh_path).open("r", encoding="utf-8", errors="ignore") as handle:
            for line in handle:
                stripped = line.strip()
                if stripped.startswith("Frames:"):
                    frame_count = max(1, int(stripped.split(":", 1)[1].strip()))
                elif stripped.startswith("Frame Time:"):
                    parsed = float(stripped.split(":", 1)[1].strip())
                    if parsed > 1e-6:
                        frame_time = parsed
                    break
    except OSError:
        pass
    fps = 1.0 / frame_time if frame_time > 1e-6 else 30.0
    return frame_count, frame_time, fps


def _normalize_bone_name(name: str) -> str:
    """Normalize bone names across BVH, Mixamo, and Rigify conventions."""
    cleaned = name.strip().lower()
    if ":" in cleaned:
        _, suffix = cleaned.rsplit(":", 1)
        return suffix.replace(" ", "").replace("-", "_")
    return cleaned.replace(" ", "").replace("-", "_")


def _find_armatures() -> list[Any]:
    """Return all Armature objects in the active Blender scene."""
    b = _require_bpy()
    return [obj for obj in b.context.scene.objects if obj.type == "ARMATURE"]


def load_character_asset(character_path: Path) -> str | None:
    """Open a .blend or import an .fbx/.glb character rig and return its armature name."""
    b = _require_bpy()
    path = Path(character_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Character asset not found: {path}")

    suffix = path.suffix.lower()
    if suffix == ".blend":
        b.ops.wm.open_mainfile(filepath=str(path))
        armatures = _find_armatures()
        return armatures[0].name if armatures else None

    before_names = {obj.name for obj in b.data.objects}
    if suffix == ".fbx":
        b.ops.import_scene.fbx(filepath=str(path))
    elif suffix in {".glb", ".gltf"}:
        b.ops.import_scene.gltf(filepath=str(path))
    else:
        raise ValueError(f"Unsupported character asset format: {path.suffix}")

    new_armatures = [
        obj
        for obj in b.context.scene.objects
        if obj.type == "ARMATURE" and obj.name not in before_names
    ]
    if new_armatures:
        return new_armatures[0].name
    armatures = _find_armatures()
    return armatures[0].name if armatures else None


def import_bvh_in_blender(bvh_path: Path, fps: float | None = None) -> str:
    """Import a .bvh animation into the active Blender scene and return armature name."""
    b = _require_bpy()
    path = Path(bvh_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"BVH file not found: {path}")

    frame_count, _, parsed_fps = _parse_bvh_timing(path)
    target_fps = float(fps) if fps and fps > 0 else parsed_fps
    before_names = {obj.name for obj in b.data.objects}

    import_kwargs: dict[str, Any] = {
        "filepath": str(path),
        "target": "ARMATURE",
        "global_scale": 0.01,
        "frame_start": 1,
        "use_fps_scale": True,
        "update_scene_fps": True,
        "update_scene_duration": True,
        "use_cyclic": False,
        "rotate_mode": "NATIVE",
        "axis_forward": "-Z",
        "axis_up": "Y",
    }
    try:
        b.ops.import_anim.bvh(**import_kwargs)
    except TypeError:
        b.ops.import_anim.bvh(filepath=str(path), global_scale=0.01)

    imported_armatures = [
        obj
        for obj in b.context.scene.objects
        if obj.type == "ARMATURE" and obj.name not in before_names
    ]
    if not imported_armatures:
        active = b.context.active_object
        if active is not None and active.type == "ARMATURE":
            imported_armatures = [active]
    if not imported_armatures:
        raise RuntimeError(f"No armature created after importing BVH: {path}")

    armature = imported_armatures[0]
    scene = b.context.scene
    scene.render.fps = max(1, int(round(target_fps)))
    scene.render.fps_base = 1.0
    scene.frame_start = 1
    action = armature.animation_data.action if armature.animation_data else None
    if action is not None:
        end_frame = max(frame_count, int(round(action.frame_range[1])))
        scene.frame_end = max(1, end_frame)
    else:
        scene.frame_end = max(1, frame_count)
    scene.frame_set(scene.frame_start)
    return armature.name


def build_default_bone_map(
    source_armature: Any,
    target_armature: Any,
) -> dict[str, str]:
    """Match source BVH bones to standard humanoid, Mixamo, or Rigify target bones."""
    source_bones = list(source_armature.data.bones.keys())
    target_bones = list(target_armature.data.bones.keys())

    target_by_norm: dict[str, str] = {}
    target_by_exact_lower: dict[str, str] = {}
    for tb in target_bones:
        target_by_exact_lower[tb.lower()] = tb
        norm = _normalize_bone_name(tb)
        target_by_norm.setdefault(norm, tb)

    bone_map: dict[str, str] = {}
    used_targets: set[str] = set()

    for src_name in source_bones:
        src_lower = src_name.lower()
        if src_lower in target_by_exact_lower:
            match = target_by_exact_lower[src_lower]
            if match not in used_targets:
                bone_map[src_name] = match
                used_targets.add(match)
                continue

        aliases = _BONE_ALIASES.get(src_name, (_normalize_bone_name(src_name),))
        for alias in aliases:
            norm_alias = _normalize_bone_name(alias)
            match = target_by_norm.get(norm_alias) or target_by_exact_lower.get(alias.lower())
            if match and match not in used_targets:
                bone_map[src_name] = match
                used_targets.add(match)
                break

    return bone_map


def retarget_bvh_to_character(
    source_armature_name: str,
    target_armature_name: str,
    bone_map: dict[str, str] | None = None,
) -> None:
    """Retarget motion from the imported BVH armature onto a rigged 3D character."""
    b = _require_bpy()
    scene = b.context.scene
    source_obj = b.data.objects.get(source_armature_name)
    target_obj = b.data.objects.get(target_armature_name)

    if source_obj is None or source_obj.type != "ARMATURE":
        raise ValueError(f"Source armature not found: {source_armature_name}")
    if target_obj is None or target_obj.type != "ARMATURE":
        raise ValueError(f"Target armature not found: {target_armature_name}")

    resolved_map = bone_map or build_default_bone_map(source_obj, target_obj)
    if not resolved_map:
        raise RuntimeError(
            f"Could not map any bones from '{source_armature_name}' to '{target_armature_name}'."
        )

    b.ops.object.mode_set(mode="OBJECT")
    b.ops.object.select_all(action="DESELECT")
    target_obj.select_set(True)
    b.context.view_layer.objects.active = target_obj
    b.ops.object.mode_set(mode="POSE")

    for pbone in target_obj.pose.bones:
        pbone.bone.select = False

    constrained_bones: list[str] = []
    root_src_candidates = {"hips", "pelvis", "root"}

    for src_bone_name, dst_bone_name in resolved_map.items():
        if src_bone_name not in source_obj.pose.bones or dst_bone_name not in target_obj.pose.bones:
            continue
        dst_pbone = target_obj.pose.bones[dst_bone_name]
        dst_pbone.bone.select = True
        constrained_bones.append(dst_bone_name)

        rot_constraint = dst_pbone.constraints.new(type="COPY_ROTATION")
        rot_constraint.name = f"MDA_Rot_{src_bone_name}"
        rot_constraint.target = source_obj
        rot_constraint.subtarget = src_bone_name
        rot_constraint.target_space = "WORLD"
        rot_constraint.owner_space = "WORLD"

        if src_bone_name.lower() in root_src_candidates:
            loc_constraint = dst_pbone.constraints.new(type="COPY_LOCATION")
            loc_constraint.name = f"MDA_Loc_{src_bone_name}"
            loc_constraint.target = source_obj
            loc_constraint.subtarget = src_bone_name
            loc_constraint.target_space = "WORLD"
            loc_constraint.owner_space = "WORLD"

    if constrained_bones:
        b.ops.nla.bake(
            frame_start=int(scene.frame_start),
            frame_end=int(scene.frame_end),
            only_selected=True,
            visual_keying=True,
            clear_constraints=True,
            clear_parents=False,
            use_current_action=True,
            clean_curves=False,
            bake_types={"POSE"},
        )

    b.ops.object.mode_set(mode="OBJECT")
    source_obj.hide_set(True)
    source_obj.hide_render = True


def export_unity_fbx(target_armature_name: str, output_fbx_path: Path) -> Path:
    """Export the retargeted character animation as a Unity 6.6-ready FBX asset."""
    b = _require_bpy()
    target_obj = b.data.objects.get(target_armature_name)
    if target_obj is None or target_obj.type != "ARMATURE":
        raise ValueError(f"Target armature not found for FBX export: {target_armature_name}")

    out_path = Path(output_fbx_path).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    b.ops.object.mode_set(mode="OBJECT")
    b.ops.object.select_all(action="DESELECT")
    target_obj.select_set(True)
    for obj in b.context.scene.objects:
        if obj.parent == target_obj and obj.type == "MESH":
            obj.select_set(True)
    b.context.view_layer.objects.active = target_obj

    fbx_kwargs: dict[str, Any] = {
        "filepath": str(out_path),
        "use_selection": True,
        "object_types": {"ARMATURE", "MESH"},
        "apply_scale_options": "FBX_SCALE_UNITS",
        "axis_forward": "-Z",
        "axis_up": "Y",
        "add_leaf_bones": False,
        "bake_anim": True,
        "bake_anim_use_all_bones": True,
        "bake_anim_use_nla_strips": False,
        "bake_anim_use_all_actions": False,
        "bake_anim_force_startend_keying": True,
    }
    try:
        b.ops.export_scene.fbx(**fbx_kwargs)
    except TypeError:
        b.ops.export_scene.fbx(
            filepath=str(out_path),
            use_selection=True,
            object_types={"ARMATURE", "MESH"},
            add_leaf_bones=False,
            bake_anim=True,
        )

    return out_path


def _parse_cli_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse arguments passed after Blender's '--' separator."""
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw_argv:
        raw_argv = raw_argv[raw_argv.index("--") + 1 :]

    parser = argparse.ArgumentParser(
        prog="blender_retarget",
        description="Import Moroccan Dance AI .bvh animations into Blender 5.3.0 and optionally export Unity FBX.",
    )
    parser.add_argument("--bvh", required=True, type=Path, help="Input .bvh motion file.")
    parser.add_argument(
        "--character",
        type=Path,
        default=None,
        help="Optional target character file (.blend, .fbx, .glb, .gltf).",
    )
    parser.add_argument(
        "--export_fbx",
        type=Path,
        default=None,
        help="Optional Unity-ready output .fbx file path.",
    )
    parser.add_argument(
        "--play",
        action="store_true",
        help="Start timeline playback when running in Blender GUI mode.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=None,
        help="Optional FPS override matching the exported BVH sequence.",
    )
    return parser.parse_args(raw_argv)


def _start_gui_playback() -> None:
    """Start Blender timeline playback safely once the UI context is active."""
    b = _require_bpy()
    if b.app.background:
        return

    def _trigger() -> None:
        try:
            screen = b.context.screen
            if screen is not None and not screen.is_animation_playing:
                b.ops.screen.animation_play()
        except Exception:
            pass
        return None

    try:
        _trigger()
        if b.context.screen is None or not b.context.screen.is_animation_playing:
            b.app.timers.register(_trigger, first_interval=0.25)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint executed inside Blender's Python runtime."""
    args = _parse_cli_args(argv)
    b = _require_bpy()

    target_armature_name: str | None = None
    character_path: Path | None = args.character
    if character_path is not None and character_path.suffix.lower() == ".blend":
        target_armature_name = load_character_asset(character_path)

    source_armature_name = import_bvh_in_blender(args.bvh, fps=args.fps)

    if character_path is not None and character_path.suffix.lower() != ".blend":
        target_armature_name = load_character_asset(character_path)

    active_armature = source_armature_name
    if target_armature_name is not None and target_armature_name != source_armature_name:
        retarget_bvh_to_character(source_armature_name, target_armature_name)
        active_armature = target_armature_name

    if args.export_fbx is not None:
        export_unity_fbx(active_armature, args.export_fbx)

    if args.play and not b.app.background:
        _start_gui_playback()

    return 0


__all__ = [
    "BlenderLaunchConfig",
    "build_blender_cli_command",
    "build_default_bone_map",
    "export_unity_fbx",
    "find_blender_executable",
    "import_bvh_in_blender",
    "launch_blender_retarget",
    "load_character_asset",
    "main",
    "retarget_bvh_to_character",
]


if __name__ == "__main__":
    raise SystemExit(main())
