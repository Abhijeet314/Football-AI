"""Browser-compatible H.264 video output and sampled-FPS-to-display-FPS conversion."""
from __future__ import annotations
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any


def _ffmpeg_exe() -> str:
    system_ffmpeg = shutil.which("ffmpeg")
    if system_ffmpeg:
        return system_ffmpeg
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:
        raise RuntimeError("FFmpeg is required to convert annotated videos for browser playback. Install FFmpeg or imageio-ffmpeg.") from exc


def _supports_encoder(ffmpeg: str, encoder: str) -> bool:
    try:
        result = subprocess.run([ffmpeg, "-hide_banner", "-encoders"], check=False,
                                capture_output=True, text=True, timeout=20)
        return encoder in (result.stdout or "")
    except Exception:
        return False


def convert_video_to_browser_mp4(
    source_path: str | Path,
    target_path: str | Path,
    output_fps: float,
    *,
    include_audio: bool = False,
    interpolation: str | None = None,
    preferred_encoder: str | None = None,
    delete_source: bool = False,
) -> dict[str, Any]:
    """Transcode to H.264/yuv420p/faststart, optionally upsampling low-FPS annotation frames.

    Default `duplicate` cadence converts e.g. 5 analysed frames/sec to 25 display frames/sec by
    duplicating frames, preserving duration without expensive optical flow. It fixes low container
    FPS and browser codec compatibility, but object positions still update at analysis FPS.
    `optical` asks FFmpeg's minterpolate filter for smoother in-between motion and is slower.
    """
    source_path, target_path = Path(source_path), Path(target_path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Video to convert was not found: {source_path}")
    target_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _ffmpeg_exe()
    requested_encoder = (preferred_encoder or os.getenv("VIDEO_ENCODER", "auto")).lower()
    interpolation = (interpolation or os.getenv("VIDEO_INTERPOLATION", "duplicate")).lower()
    target_fps = max(1.0, float(output_fps or 25.0))

    system_has_nvenc = _supports_encoder(ffmpeg, "h264_nvenc")
    encoders = []
    if requested_encoder in {"auto", "nvenc", "h264_nvenc"} and system_has_nvenc:
        encoders.append("h264_nvenc")
    if requested_encoder not in {"nvenc", "h264_nvenc"}:
        encoders.append("libx264")
    if not encoders:
        encoders = ["libx264"]
    errors = []
    temp = target_path.with_name(target_path.stem + ".encoding.tmp.mp4")
    for encoder in encoders:
        for mode in (["optical", "duplicate"] if interpolation in {"optical", "minterpolate"} else ["duplicate"]):
            if mode == "optical":
                video_filter = f"minterpolate=fps={target_fps:g}:mi_mode=mci:mc_mode=aobmc:me_mode=bidir:vsbmc=1"
            else:
                video_filter = f"fps={target_fps:g}"
            cmd = [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", str(source_path),
                   "-map", "0:v:0"]
            if include_audio:
                cmd += ["-map", "0:a?", "-c:a", "aac", "-b:a", "128k"]
            else:
                cmd += ["-an"]
            cmd += ["-vf", video_filter, "-r", f"{target_fps:g}", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
            if encoder == "h264_nvenc":
                cmd += ["-c:v", "h264_nvenc", "-preset", "p4", "-cq", "25", "-b:v", "0"]
            else:
                cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "23"]
            cmd += [str(temp)]
            try:
                run = subprocess.run(cmd, check=False, capture_output=True, text=True, timeout=None)
                if run.returncode == 0 and temp.is_file() and temp.stat().st_size > 0:
                    temp.replace(target_path)
                    if delete_source and source_path.resolve() != target_path.resolve():
                        try:
                            source_path.unlink()
                        except OSError:
                            pass
                    return {"path": str(target_path), "encoder": encoder, "interpolation": mode,
                            "output_fps": target_fps, "codec": "h264", "pixel_format": "yuv420p"}
                errors.append(f"{encoder}/{mode}: {(run.stderr or '').strip()[-1500:]}")
            except Exception as exc:
                errors.append(f"{encoder}/{mode}: {type(exc).__name__}: {exc}")
            finally:
                try:
                    temp.unlink(missing_ok=True)
                except Exception:
                    pass
    raise RuntimeError("Could not create browser-compatible H.264 video. " + " | ".join(errors[-4:]))
