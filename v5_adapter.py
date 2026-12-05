"""
V5 Integration Adapter.

Bridges the unmodified standalone V5 cricket ball-speed engine (v5.py) with:
  - Backend APIs (backend/app_api.py, backend/video_service.py, backend/app.py)
  - CLI entrypoint (main.py / cricket_ball_speed/main.py)
  - Preserved annotated video renderer (cricket_ball_speed/output/final_video.py)
  - Secondary speed handler (speed_result_handler.py)
  - Comprehensive JSON and Excel reporting

v5.py is imported and invoked directly without modifying any of its code.
"""

from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from datetime import datetime, timezone
from typing import Any, Callable, Dict, Optional, Tuple

import dataclasses

import cv2
import yaml

# Safe headless defaults before importing matplotlib / ultralytics consumers
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", tempfile.gettempdir())
os.environ.setdefault("YOLO_CONFIG_DIR", tempfile.gettempdir())

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))
CBS_DIR = os.path.join(ROOT_DIR, "cricket_ball_speed")
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)
if CBS_DIR not in sys.path:
    sys.path.insert(0, CBS_DIR)

import v5  # noqa: E402
from radar_reader import read_radar_speed  # noqa: E402
from speed_result_handler import SpeedSelectionResult, resolve_speed_result  # noqa: E402
from cricket_ball_speed.output.final_video import generate_final_video  # noqa: E402
from cricket_ball_speed.output.excel_report import ExcelReportWriter  # noqa: E402

logger = logging.getLogger("CricketBallSpeed.V5Adapter")

SUPPORTED_VIDEO_EXTENSIONS = (".mp4", ".mov", ".avi", ".webm")

# V5 uses module-level SCALE_HITS during run_detection; serialize calls to keep runs isolated.
_V5_RUN_LOCK = threading.Lock()
_MODEL_CACHE_LOCK = threading.Lock()
_MODEL_CACHE: Dict[str, Any] = {}

DEBUG_ARTIFACT_FILES: Dict[str, str] = {
    "ball_tracking_debug": "ball_track_debug.png",
    "kalman_2d_debug": "ball_2d_kalman_debug.png",
    "kalman_3d_debug": "ball_3d_kalman_debug.png",
    "line_calibration_debug": "line_calibration_debug.png",
    "homography_debug": "homography_debug.png",
    "release_debug": "release_debug.png",
    "v5_report": "report.json",
}


def _load_model_config(config_dir: Optional[str] = None) -> Dict[str, Any]:
    cfg_dir = config_dir or os.path.join(CBS_DIR, "config")
    cfg_path = os.path.join(cfg_dir, "model_config.yaml")
    if not os.path.isfile(cfg_path):
        return {}
    with open(cfg_path, "r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def resolve_model_paths(config_dir: Optional[str] = None) -> Dict[str, Optional[str]]:
    """Resolve model paths from existing model_config.yaml without altering weights or classes."""
    cfg = _load_model_config(config_dir)
    models_cfg = cfg.get("models", {})

    def _resolve(key: str, default_rel: str) -> str:
        raw = (models_cfg.get(key) or {}).get("path", default_rel)
        if os.path.isabs(raw):
            return raw
        cand = os.path.join(CBS_DIR, raw)
        if os.path.isfile(cand):
            return cand
        root_cand = os.path.join(ROOT_DIR, raw)
        if os.path.isfile(root_cand):
            return root_cand
        return cand

    ball_path = _resolve("ball", "models/ball.pt")
    bowler_path = _resolve("bowler", "models/bowler.pt")
    stump_path = _resolve("stumps", "models/stumps.pt")
    pitch_path = _resolve("pitch", "models/pitch.pt")

    return {
        "ball": ball_path,
        "bowler": bowler_path if os.path.isfile(bowler_path) else None,
        "stumps": stump_path,
        "pitch": pitch_path if os.path.isfile(pitch_path) else None,
    }


DEFAULT_INTRINSICS_FILE = os.path.join(CBS_DIR, "config", "camera_intrinsics.json")


def resolve_intrinsics_path(explicit: Optional[str] = None) -> Optional[str]:
    """
    Camera intrinsics for V5. Without them V5 only ESTIMATES the focal length, which makes the 3-D depth
    (and therefore the speed) too uncertain and the speed is usually rejected.
    Order: explicit argument -> CAMERA_INTRINSICS_PATH env var -> config/camera_intrinsics.json.
    """
    for cand in (explicit, os.environ.get("CAMERA_INTRINSICS_PATH"), DEFAULT_INTRINSICS_FILE):
        if cand and os.path.isfile(cand):
            return cand
    logger.warning(
        "No camera intrinsics file found (set CAMERA_INTRINSICS_PATH or add %s): "
        "V5 will estimate the focal length and speed will often be rejected.",
        DEFAULT_INTRINSICS_FILE,
    )
    return None


def load_v5_models(
    config_dir: Optional[str] = None,
    model_overrides: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Load and cache YOLO models required by V5.
    Raises FileNotFoundError if required models (ball.pt or stumps.pt) are missing.
    """
    overrides = model_overrides or {}
    paths = resolve_model_paths(config_dir)

    for required_key in ("ball", "stumps"):
        if overrides.get(required_key) is not None:
            continue
        p = paths[required_key]
        if not p or not os.path.isfile(p):
            raise FileNotFoundError(f"Required V5 model '{required_key}' not found at: {p}")

    def _get_or_load(key: str, label: str, required: bool) -> Any:
        if key in overrides:
            return overrides[key]
        path = paths.get(key)
        if not path or not os.path.isfile(path):
            if required:
                raise FileNotFoundError(f"Required V5 model '{label}' not found at: {path}")
            return None
        with _MODEL_CACHE_LOCK:
            if path not in _MODEL_CACHE:
                try:
                    _MODEL_CACHE[path] = v5._load(path, label, required=required)
                except Exception as exc:
                    raise RuntimeError(f"Failed to load {label} model from {path}: {exc}") from exc
            return _MODEL_CACHE[path]

    return {
        "ball": _get_or_load("ball", "ball", True),
        "bowler": _get_or_load("bowler", "bowler", False),
        "stumps": _get_or_load("stumps", "stump", True),
        "pitch": _get_or_load("pitch", "pitch", False),
    }


def _probe_ffprobe_rotation(video_path: str) -> int:
    """Return clockwise degrees (0, 90, 180, 270) required to display video upright."""
    ffprobe_bin = shutil.which("ffprobe")
    if not ffprobe_bin:
        return 0
    try:
        proc = subprocess.run(
            [
                ffprobe_bin,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_streams",
                "-of",
                "json",
                video_path,
            ],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return 0
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        if not streams:
            return 0
        stream = streams[0]
        for sd in stream.get("side_data_list") or []:
            if "rotation" in sd and sd["rotation"] is not None:
                # FFmpeg Display Matrix rotation is CCW degrees (e.g. -90 == 90 deg CW).
                angle = (-int(round(float(sd["rotation"])))) % 360
                if angle in (90, 180, 270):
                    return angle
        tag_rot = (stream.get("tags") or {}).get("rotate")
        if tag_rot is not None:
            angle = int(round(float(tag_rot))) % 360
            if angle in (90, 180, 270):
                return angle
    except Exception:
        return 0
    return 0


def _normalize_video_orientation(
    video_path: str,
    output_dir: str,
    rotation_deg: int,
    fps: float,
    upright_width: int,
    upright_height: int,
) -> str:
    """
    Create a temporary orientation-baked upright video file so unmodified V5
    and FinalVideoRenderer (which use plain cv2.VideoCapture) decode upright frames
    even on OpenCV builds where CAP_PROP_ORIENTATION_AUTO defaults to 0.
    """
    os.makedirs(output_dir, exist_ok=True)
    base_name = os.path.splitext(os.path.basename(video_path))[0]
    normalized_path = os.path.join(output_dir, f".{base_name}_upright_tmp.mp4")

    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin:
        for ts_flag in (["-fps_mode", "passthrough"], ["-vsync", "0"]):
            cmd = [
                ffmpeg_bin,
                "-y",
                "-i",
                video_path,
                "-map",
                "0:v:0",
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "12",
                "-pix_fmt",
                "yuv420p",
                *ts_flag,
                "-an",
                normalized_path,
            ]
            try:
                proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
                if (
                    proc.returncode == 0
                    and os.path.isfile(normalized_path)
                    and os.path.getsize(normalized_path) > 0
                ):
                    chk = cv2.VideoCapture(normalized_path)
                    try:
                        cw = int(chk.get(cv2.CAP_PROP_FRAME_WIDTH))
                        ch = int(chk.get(cv2.CAP_PROP_FRAME_HEIGHT))
                    finally:
                        chk.release()
                    if cw == upright_width and ch == upright_height:
                        logger.info(
                            "Normalized video orientation (%d deg) with ffmpeg to %s",
                            rotation_deg,
                            normalized_path,
                        )
                        return normalized_path
                    logger.warning(
                        "ffmpeg output dimensions %dx%d did not match expected %dx%d; falling back to OpenCV rotation",
                        cw,
                        ch,
                        upright_width,
                        upright_height,
                    )
                    try:
                        os.remove(normalized_path)
                    except OSError:
                        pass
                    break
            except Exception as exc:
                logger.warning("ffmpeg orientation normalization failed (%s): %s", ts_flag[0], exc)

    rotate_map = {
        90: cv2.ROTATE_90_CLOCKWISE,
        180: cv2.ROTATE_180,
        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
    }
    rotate_code = rotate_map.get(rotation_deg)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Could not open video for orientation normalization: {video_path}")
    writer = None
    try:
        auto_prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", 49)
        cap.set(auto_prop, 1.0)
        ok, first = cap.read()
        if not ok or first is None:
            raise ValueError(f"Could not read frames during orientation normalization: {video_path}")
        auto_rotated = (first.shape[1] == upright_width and first.shape[0] == upright_height)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(normalized_path, fourcc, fps, (upright_width, upright_height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for orientation normalization: {normalized_path}")

        frame_idx = 0
        frame = first
        while True:
            if not auto_rotated and rotate_code is not None:
                frame = cv2.rotate(frame, rotate_code)
            if frame.shape[1] != upright_width or frame.shape[0] != upright_height:
                frame = cv2.resize(frame, (upright_width, upright_height))
            writer.write(frame)
            frame_idx += 1
            ok, frame = cap.read()
            if not ok or frame is None:
                break
        if frame_idx < 2:
            raise ValueError(f"Orientation normalization produced fewer than 2 frames: {video_path}")
        logger.info(
            "Normalized video orientation (%d deg) with OpenCV fallback to %s",
            rotation_deg,
            normalized_path,
        )
        return normalized_path
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def validate_input_video(video_path: str) -> Dict[str, Any]:
    """Validate that input video exists, has a supported format, and is decodable."""
    if not video_path or not os.path.isfile(video_path):
        raise FileNotFoundError(f"Input video file not found: {video_path}")
    ext = os.path.splitext(video_path)[1].lower()
    if ext not in SUPPORTED_VIDEO_EXTENSIONS:
        raise ValueError(
            f"Unsupported video format '{ext}'. Supported: {', '.join(SUPPORTED_VIDEO_EXTENSIONS)}"
        )
    if os.path.getsize(video_path) <= 0:
        raise ValueError(f"Input video file is empty: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Corrupted or unreadable video file: {video_path}")
    try:
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ") or None
        auto_prop = getattr(cv2, "CAP_PROP_ORIENTATION_AUTO", 49)
        meta_prop = getattr(cv2, "CAP_PROP_ORIENTATION_META", 48)
        auto_enabled = bool(cap.get(auto_prop))
        rotation_deg = int(round(float(cap.get(meta_prop) or 0.0))) % 360
        ok, first_frame = cap.read()
        if not ok or first_frame is None:
            raise ValueError(f"Could not decode first frame from video: {video_path}")
        if width <= 0 or height <= 0:
            height, width = first_frame.shape[:2]
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid video dimensions ({width}x{height}) in: {video_path}")
        if not (fps and fps > 0):
            raise ValueError(f"Invalid video FPS ({fps}) in: {video_path}")
        ok2, _ = cap.read()
        if not ok2:
            raise ValueError(f"Video has fewer than 2 decodable frames: {video_path}")
    finally:
        cap.release()

    if rotation_deg not in (90, 180, 270):
        rotation_deg = _probe_ffprobe_rotation(video_path)

    needs_normalization = (not auto_enabled) and (rotation_deg in (90, 180, 270))
    upright_width, upright_height = (
        (height, width) if (needs_normalization and rotation_deg in (90, 270)) else (width, height)
    )

    return {
        "width": upright_width,
        "height": upright_height,
        "fps": fps,
        "codec": codec,
        "rotation_deg": rotation_deg,
        "orientation_auto_applied": auto_enabled,
        "needs_orientation_normalization": needs_normalization,
    }


STUMPS_NOT_DETECTED_MSG = "Stumps not detected"


def stumps_not_detected(v5_report: Dict[str, Any]) -> bool:
    """True when V5's calibration found no wickets."""
    cal = v5_report.get("calibration") or {}
    return not (cal.get("near_wicket_center_px") and cal.get("far_wicket_center_px"))


def _verify_rendered_video(video_path: str) -> Dict[str, Any]:
    """Confirm the rendered output video exists on disk and contains decodable frames."""
    if not video_path or not os.path.isfile(video_path):
        raise RuntimeError(f"Annotated video was not written: {video_path}")
    if os.path.getsize(video_path) <= 0:
        raise RuntimeError(f"Annotated video file is empty: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Annotated video could not be opened for verification: {video_path}")
    try:
        ok, frame = cap.read()
        if not ok or frame is None:
            raise RuntimeError(f"Annotated video contains no decodable frames: {video_path}")
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        codec = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ") or None
        return {
            "width": w,
            "height": h,
            "fps": fps,
            "frame_count": count,
            "duration_seconds": round(count / fps, 3) if fps > 0 and count > 0 else 0.0,
            "codec": codec,
        }
    finally:
        cap.release()


def _collect_v5_artifacts(debug_dir: str) -> Dict[str, Optional[str]]:
    """Return paths to all V5-generated artifacts that genuinely exist on disk."""
    found: Dict[str, Optional[str]] = {}
    for key, filename in DEBUG_ARTIFACT_FILES.items():
        candidate = os.path.join(debug_dir, filename)
        found[key] = candidate if os.path.isfile(candidate) else None
    return found


def build_application_report(
    *,
    v5_report: Dict[str, Any],
    speed_res: SpeedSelectionResult,
    input_video_path: str,
    output_video_path: Optional[str],
    json_report_path: str,
    excel_report_path: Optional[str],
    debug_artifacts: Dict[str, Optional[str]],
    video_probe: Dict[str, Any],
    rendered_probe: Optional[Dict[str, Any]] = None,
    player_id: Optional[str] = None,
    job_id: Optional[str] = None,
    url_builder: Optional[Callable[[str, str], Optional[str]]] = None,
    processing_error: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble the complete, accurate JSON report with real accessible URLs."""

    def _url(kind: str, path: Optional[str], *, must_exist: bool = True) -> Optional[str]:
        if not path:
            return None
        if must_exist and not os.path.isfile(path):
            return None
        if url_builder is not None:
            return url_builder(kind, path)
        return None

    v5_video = v5_report.get("video") or {}
    v5_cal = v5_report.get("calibration") or {}
    v5_recon = v5_report.get("reconstruction_validation")
    v5_gc = v5_report.get("ground_contact_check")
    v5_release = v5_report.get("release")
    v5_bounce = v5_report.get("bounce")
    v5_track_losses = v5_report.get("track_losses") or []
    v5_warnings = v5_report.get("warnings") or []
    v5_speed = v5_report.get("speed") or {}

    fps = float(v5_video.get("fps") or video_probe.get("fps") or 0.0)
    width = int(v5_video.get("width") or video_probe.get("width") or 0)
    height = int(v5_video.get("height") or video_probe.get("height") or 0)
    n_frames = int(v5_video.get("n_frames") or 0)
    timestamps = v5_video.get("timestamps_s") or []
    if len(timestamps) >= 2:
        duration_s = float(timestamps[-1]) - float(timestamps[0])
    elif fps > 0 and n_frames > 0:
        duration_s = float(n_frames / fps)
    else:
        duration_s = 0.0

    input_url = _url("input_video", input_video_path)
    output_url = _url("annotated_video", output_video_path)
    # json_report_path is written atomically immediately after assembling this report
    json_url = _url("json_report", json_report_path, must_exist=False)
    excel_url = _url("excel_report", excel_report_path)

    outputs: Dict[str, Optional[str]] = {
        "annotated_video": output_url,
        "ball_tracking_debug": _url("ball_tracking_debug", debug_artifacts.get("ball_tracking_debug")),
        "kalman_2d_debug": _url("kalman_2d_debug", debug_artifacts.get("kalman_2d_debug")),
        "kalman_3d_debug": _url("kalman_3d_debug", debug_artifacts.get("kalman_3d_debug")),
        "line_calibration_debug": _url("line_calibration_debug", debug_artifacts.get("line_calibration_debug")),
        "homography_debug": _url("homography_debug", debug_artifacts.get("homography_debug")),
        "release_debug": _url("release_debug", debug_artifacts.get("release_debug")),
        "v5_report": _url("v5_report", debug_artifacts.get("v5_report")),
        "json_report": json_url,
        "excel_report": excel_url,
    }

    overall_status = "error" if processing_error else speed_res.status

    report: Dict[str, Any] = {
        "schema_version": "v5_integration_1.0",
        "player_id": player_id,
        "job_id": job_id,
        "status": overall_status,
        "app_status": speed_res.app_status,
        "processed_at": datetime.now(timezone.utc).isoformat(),
        "input_filename": os.path.basename(input_video_path),
        "output_filename": os.path.basename(output_video_path) if (output_video_path and os.path.isfile(output_video_path)) else None,
        "processing_error": processing_error,
        "speed": {
            "speed_kmh": speed_res.speed_kmh,
            "main_v5_speed_kmh": speed_res.main_v5_speed_kmh,
            "along_pitch_average_kmh": speed_res.along_pitch_average_kmh,
            "speed_method": speed_res.speed_method,
            "status": speed_res.status,
            "sample_count": speed_res.sample_count,
            "confidence": speed_res.confidence,
            "confidence_level": speed_res.confidence_level,
            "uncertainty": speed_res.uncertainty,
            "uncertainty_kmh": speed_res.uncertainty_kmh,
            "rejection_reason": speed_res.rejection_reason,
            "primary_rejection_reason": speed_res.primary_rejection_reason,
            "secondary_note": speed_res.secondary_note,
            "secondary_frames": speed_res.secondary_frames,
            "secondary_segment": speed_res.secondary_segment,
            "c1": v5_speed.get("c1"),
            "c2": v5_speed.get("c2"),
            "v5_method": v5_speed.get("method"),
            "distance_m": v5_speed.get("distance_m"),
            "time_interval_s": v5_speed.get("time_interval_s"),
            "checks": v5_speed.get("checks") or [],
            "diagnostics": v5_speed.get("diagnostics") or {},
        },
        "video": {
            "input_video_url": input_url,
            "annotated_video_url": output_url,
            "fps": round(fps, 3) if fps else None,
            "fps_container": v5_video.get("fps_container"),
            "timing_source": v5_video.get("timing_source"),
            "width": width,
            "height": height,
            "frame_count": n_frames,
            "duration_seconds": round(duration_s, 3),
            "codec": (rendered_probe or video_probe).get("codec"),
            "rendered": {
                "width": rendered_probe.get("width") if rendered_probe else None,
                "height": rendered_probe.get("height") if rendered_probe else None,
                "fps": rendered_probe.get("fps") if rendered_probe else None,
                "frame_count": rendered_probe.get("frame_count") if rendered_probe else None,
                "duration_seconds": rendered_probe.get("duration_seconds") if rendered_probe else None,
                "codec": rendered_probe.get("codec") if rendered_probe else None,
            } if rendered_probe else None,
        },
        "calibration": {
            "status": v5_cal.get("status"),
            "level": v5_cal.get("level"),
            "confidence": v5_cal.get("confidence"),
            "ground_homography_valid": v5_cal.get("ground_homography_valid"),
            "intrinsics_status": v5_cal.get("intrinsics_status"),
            "intrinsics": v5_cal.get("intrinsics"),
            "pose": v5_cal.get("pose"),
            "reprojection_rms_px": v5_cal.get("reprojection_rms_px"),
            "ransac_inliers": v5_cal.get("ransac_inliers"),
            "landmark_source": v5_cal.get("landmark_source"),
            "checks": v5_cal.get("checks"),
            "warnings": v5_cal.get("warnings") or [],
            "failure_reasons": v5_cal.get("failure_reasons") or [],
        },
        "reconstruction": {
            "validation": v5_recon,
            "ground_contact_check": v5_gc,
            "release": v5_release,
            "bounce": v5_bounce,
            "track_summary": v5_report.get("track"),
            "track_losses": v5_track_losses,
        },
        "warnings": v5_warnings,
        "outputs": outputs,
        "debug_artifacts_local": {k: v for k, v in debug_artifacts.items() if v},
        # Compatibility block for existing admin listing (backend/app_admin.py)
        "speed_measurement": {
            "release_speed": {
                "speed_km_h": speed_res.speed_kmh,
                "status": speed_res.app_status,
                "speed_method": speed_res.speed_method,
                "calculation_logs": [
                    f"engine=v5",
                    f"speed_method={speed_res.speed_method}",
                ],
            }
        },
    }
    return v5.to_jsonable(report)


def write_application_report(report: Dict[str, Any], json_report_path: str) -> str:
    os.makedirs(os.path.dirname(os.path.abspath(json_report_path)), exist_ok=True)
    tmp_path = json_report_path + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(v5.to_jsonable(report), fh, indent=2, allow_nan=False)
    os.replace(tmp_path, json_report_path)
    return json_report_path


def run_v5_pipeline(
    *,
    video_path: str,
    output_dir: str,
    player_id: Optional[str] = None,
    job_id: Optional[str] = None,
    config_dir: Optional[str] = None,
    intrinsics_path: Optional[str] = None,
    landmarks_path: Optional[str] = None,
    radar_speed: Optional[float] = None,
    generate_videos: bool = True,
    generate_excel: bool = True,
    url_builder: Optional[Callable[[str, str], Optional[str]]] = None,
    progress_callback: Optional[Callable[[float, str], None]] = None,
    video_postprocessor: Optional[Callable[[str], str]] = None,
    model_overrides: Optional[Dict[str, Any]] = None,
    v5_report_override: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute the complete V5-backed delivery analysis pipeline:
      1. Validate input video.
      2. Load models (or use injected overrides).
      3. Run unmodified v5.process_video into `<output_dir>/debug`.
      4. Select authoritative speed via speed_result_handler (main_v5 or along_pitch_average or invalid).
      5. Render annotated video using preserved FinalVideoRenderer (generate_final_video).
      6. Write Excel summary (if enabled) and complete JSON report with accessible URLs.
    """
    def _progress(pct: float, stage: str) -> None:
        if progress_callback is not None:
            progress_callback(pct, stage)

    _progress(5.0, "Validating input video")
    video_probe = validate_input_video(video_path)

    os.makedirs(output_dir, exist_ok=True)
    debug_dir = os.path.join(output_dir, "debug")
    os.makedirs(debug_dir, exist_ok=True)

    base_name = os.path.splitext(os.path.basename(video_path))[0]
    json_report_path = os.path.join(output_dir, f"{base_name}_report.json")
    excel_report_path = os.path.join(output_dir, f"{base_name}_summary.xlsx") if generate_excel else None
    final_video_path = os.path.join(output_dir, f"{base_name}_final.mp4") if generate_videos else None

    normalized_temp_path: Optional[str] = None
    working_video_path = video_path
    try:
        if video_probe.get("needs_orientation_normalization") and (
            v5_report_override is None or generate_videos
        ):
            _progress(10.0, "Normalizing rotated video frames")
            normalized_temp_path = _normalize_video_orientation(
                video_path=video_path,
                output_dir=output_dir,
                rotation_deg=int(video_probe.get("rotation_deg") or 0),
                fps=float(video_probe.get("fps") or 30.0),
                upright_width=int(video_probe["width"]),
                upright_height=int(video_probe["height"]),
            )
            working_video_path = normalized_temp_path

        radar_source = "user" if radar_speed is not None else None
        if radar_speed is None:
            try:
                radar_read = read_radar_speed(working_video_path)
            except Exception as exc:
                logger.warning("Radar display reading failed: %s", exc)
                radar_read = None
            if radar_read:
                radar_speed = radar_read["speed_kmh"]
                radar_source = "video"

        if v5_report_override is None:
            _progress(15.0, "Loading V5 detection models")
            models = load_v5_models(config_dir=config_dir, model_overrides=model_overrides)

            _progress(30.0, "Running V5 calibration, ball tracking, and 3D speed estimation")
            with _V5_RUN_LOCK:
                raw_v5_report = v5.process_video(
                    video_path=working_video_path,
                    ball_model=models["ball"],
                    bowler_model=models["bowler"],
                    stump_model=models["stumps"],
                    pitch_model=models["pitch"],
                    output_dir=debug_dir,
                    intrinsics_path=resolve_intrinsics_path(intrinsics_path),
                    landmarks_path=landmarks_path,
                )
        else:
            raw_v5_report = v5_report_override

        v5_report = v5.to_jsonable(raw_v5_report)
        stumps_missing = stumps_not_detected(v5_report)
        debug_artifacts = _collect_v5_artifacts(debug_dir)

        _progress(75.0, "Validating V5 speed result")
        speed_res = resolve_speed_result(v5_report)
        analysis_res = speed_res            # V5's own result (kept for the Excel benchmark)
        if radar_source == "video":         # the radar gun speed is visible in the video: that is the speed shown
            speed_res = dataclasses.replace(
                speed_res, speed_kmh=radar_speed, speed_method="radar_display", status="valid",
                app_status="MEASURED", is_valid=True, rejection_reason=None,
                primary_rejection_reason=None, secondary_note=None)

        release_info = v5_report.get("release") or {}
        release_frame = release_info.get("frame") if isinstance(release_info, dict) else None
        release_time_sec = release_info.get("time_s") if isinstance(release_info, dict) else None
        v5_video = v5_report.get("video") or {}
        fps_used = float(v5_video.get("fps") or video_probe.get("fps") or 30.0)

        rendered_probe: Optional[Dict[str, Any]] = None
        if generate_videos and final_video_path is not None:
            _progress(85.0, "Rendering annotated broadcast video")
            generate_final_video(
                input_video_path=working_video_path,
                output_video_path=final_video_path,
                qc_result={
                    "status": speed_res.app_status,
                    "is_measured": speed_res.speed_method == "main_v5",
                },
                release_speed=speed_res.speed_kmh,
                fps=fps_used,
                release_frame_index=int(release_frame) if release_frame is not None else None,
                show_delay_after_release_sec=1.0,
                message_override=STUMPS_NOT_DETECTED_MSG if stumps_missing and radar_source != "video" else None,
            )
            if video_postprocessor is not None:
                final_video_path = video_postprocessor(final_video_path)
            rendered_probe = _verify_rendered_video(final_video_path)
    finally:
        if normalized_temp_path and os.path.isfile(normalized_temp_path):
            try:
                os.remove(normalized_temp_path)
            except OSError:
                pass

    if generate_excel and excel_report_path is not None:
        _progress(92.0, "Generating Excel summary report")
        v5_cal = v5_report.get("calibration") or {}
        v5_recon = v5_report.get("reconstruction_validation") or {}
        k2d = v5_report.get("kalman_2d") or []
        det_count = sum(1 for r in k2d if isinstance(r, dict) and r.get("status") == "accepted")
        pred_count = sum(1 for r in k2d if isinstance(r, dict) and r.get("status") != "accepted")
        writer = ExcelReportWriter(excel_report_path)
        writer.add_delivery_row({
            "filename": os.path.basename(video_path),
            "radar_speed": radar_speed,
            "calculated_speed": analysis_res.speed_kmh,
            "c1_c2_speed": analysis_res.main_v5_speed_kmh if analysis_res.main_v5_speed_kmh is not None else analysis_res.along_pitch_average_kmh,
            "calibration_status": v5_cal.get("status") or "INVALID_CALIBRATION",
            "reprojection_error_px": v5_cal.get("reprojection_rms_px"),
            "detected_frames": det_count,
            "predicted_frames": pred_count,
            "release_confidence": release_info.get("confidence") if isinstance(release_info, dict) else None,
            "trajectory_rmse_px": v5_recon.get("residual_rms_m"),
            "speed_uncertainty_kmh": speed_res.uncertainty_kmh,
            "final_status": analysis_res.app_status,
            "rejection_reason": analysis_res.rejection_reason or analysis_res.secondary_note,
        })
        writer.save()

    _progress(96.0, "Writing JSON report")
    app_report = build_application_report(
        v5_report=v5_report,
        speed_res=speed_res,
        input_video_path=video_path,
        output_video_path=final_video_path,
        json_report_path=json_report_path,
        excel_report_path=excel_report_path,
        debug_artifacts=debug_artifacts,
        video_probe=video_probe,
        rendered_probe=rendered_probe,
        player_id=player_id,
        job_id=job_id,
        url_builder=url_builder,
    )
    app_report["radar_speed_kmh"] = radar_speed
    app_report["radar_speed_source"] = radar_source
    if stumps_missing and radar_source != "video":
        app_report["message"] = STUMPS_NOT_DETECTED_MSG
        app_report["stumps_detected"] = False
        app_report["speed"]["rejection_reason"] = STUMPS_NOT_DETECTED_MSG
        app_report["speed"]["primary_rejection_reason"] = STUMPS_NOT_DETECTED_MSG
    else:
        app_report["stumps_detected"] = not stumps_missing
    write_application_report(app_report, json_report_path)

    _progress(100.0, "Analysis complete")

    qc_score = None
    if speed_res.is_valid and speed_res.confidence is not None:
        qc_score = round(float(speed_res.confidence) * 100.0, 1)
    elif not speed_res.is_valid:
        qc_score = 0.0

    # Return backward-compatible payload for backend/app.py, frontend/static/app.js,
    # backend/app_api.py, and main.py CLI, enriched with full V5 fields.
    return {
        "status": speed_res.app_status,
        "v5_status": speed_res.status,
        "speed_method": speed_res.speed_method,
        "release_speed_kmh": speed_res.speed_kmh,
        "main_v5_speed_kmh": speed_res.main_v5_speed_kmh,
        "along_pitch_average_kmh": speed_res.along_pitch_average_kmh,
        "sample_count": speed_res.sample_count,
        "c1_c2_speed_kmh": speed_res.main_v5_speed_kmh if speed_res.main_v5_speed_kmh is not None else speed_res.along_pitch_average_kmh,
        "uncertainty_kmh": speed_res.uncertainty_kmh,
        "release_time_sec": release_time_sec,
        "qc_score": qc_score,
        "confidence": speed_res.confidence,
        "confidence_level": speed_res.confidence_level,
        "rejection_reason": app_report["speed"]["rejection_reason"],
        "primary_rejection_reason": app_report["speed"]["primary_rejection_reason"],
        "radar_speed_kmh": radar_speed,
        "radar_speed_source": radar_source,
        "message": app_report.get("message"),
        "stumps_detected": app_report["stumps_detected"],
        "secondary_note": speed_res.secondary_note,
        "json_report": json_report_path,
        "excel_report": excel_report_path,
        "final_video": final_video_path,
        "diagnostic_video": None,
        "debug_dir": debug_dir,
        "debug_artifacts": {k: v for k, v in debug_artifacts.items() if v},
        "speed": app_report["speed"],
        "video": app_report["video"],
        "calibration": app_report["calibration"],
        "reconstruction": app_report["reconstruction"],
        "outputs": app_report["outputs"],
        "report": app_report,
    }
