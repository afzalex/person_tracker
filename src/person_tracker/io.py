
from pathlib import Path
import json
import shutil
import subprocess
import cv2

from person_tracker.video import VideoInfo

def inspect_video(video_path: str | Path) -> VideoInfo:
    """Read basic metadata and fail early if the input cannot be decoded."""
    path = Path(video_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Input video does not exist: {path}")

    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"OpenCV could not open: {path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if width <= 0 or height <= 0 or fps <= 0 or frame_count <= 0:
        raise RuntimeError(
            "Video metadata is invalid: "
            f"{width=} {height=} {fps=} {frame_count=}"
        )

    return VideoInfo(
        path=str(path),
        width=width,
        height=height,
        fps=fps,
        frame_count=frame_count,
        duration_seconds=frame_count / fps,
    )

def ffmpeg_available() -> bool:
    """Check if FFmpeg is available on the system PATH."""
    return shutil.which("ffmpeg") is not None

def probe_video_color(video_path: str | Path) -> dict[str, str | None]:
    """Return the source video's declared colour characteristics."""
    path = Path(video_path).expanduser().resolve()
    command = [
        "ffprobe",
        "-v", "error",
        "-select_streams", "v:0",
        "-show_entries",
        "stream=color_range,color_space,color_transfer,color_primaries",
        "-of", "json",
        str(path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"FFprobe could not inspect video colour metadata:\n"
            f"{completed.stderr[-4000:]}"
        )

    streams = json.loads(completed.stdout).get("streams", [])
    if not streams:
        raise RuntimeError(f"No video stream was found in {path}")

    stream = streams[0]
    return {
        "range": stream.get("color_range"),
        "space": stream.get("color_space"),
        "transfer": stream.get("color_transfer"),
        "primaries": stream.get("color_primaries"),
    }

def video_is_hdr(color_metadata: dict[str, str | None]) -> bool:
    """Return whether FFprobe metadata identifies an HDR transfer function."""
    return color_metadata.get("transfer") in {
        "arib-std-b67",
        "smpte2084",
    }

def _nvenc_available() -> bool:
    command = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-f", "lavfi",
        "-i", "color=size=128x128:rate=1",
        "-frames:v", "1",
        "-an",
        "-c:v", "h264_nvenc",
        "-f", "null",
        "-",
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    return completed.returncode == 0

def prepare_opencv_video(
    video_path: str | Path,
    output_path: str | Path,
    *,
    normalize_hdr: bool = True,
    encoder: str = "auto",
    crf: int = 14,
    cpu_preset: str = "veryfast",
    nvenc_cq: int = 16,
    nvenc_preset: str = "p4",
    progress_callback=None,
) -> dict:
    """Create and cache an SDR BT.709 input suitable for OpenCV processing."""
    if encoder not in {"auto", "nvenc", "x264"}:
        raise ValueError("encoder must be 'auto', 'nvenc', or 'x264'")
    if not 0 <= crf <= 51 or not 0 <= nvenc_cq <= 51:
        raise ValueError("crf and nvenc_cq must be between 0 and 51")
    if not ffmpeg_available() or shutil.which("ffprobe") is None:
        raise RuntimeError("FFmpeg and FFprobe must be available on PATH")

    source = Path(video_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    source_info = inspect_video(source)
    source_color = probe_video_color(source)
    source_is_hdr = video_is_hdr(source_color)

    if not normalize_hdr or not source_is_hdr:
        return {
            "path": source,
            "created": False,
            "cached": False,
            "normalized": False,
            "encoder": None,
            "source_color": source_color,
        }

    if encoder == "auto":
        selected_encoder = "nvenc" if _nvenc_available() else "x264"
    else:
        selected_encoder = encoder

    source_stat = source.stat()
    cache_data = {
        "version": 1,
        "source": str(source),
        "source_size": source_stat.st_size,
        "source_mtime_ns": source_stat.st_mtime_ns,
        "source_color": source_color,
        "tone_map": "hable",
        "desaturation": 2,
        "target": "sdr_bt709_limited_yuv420p",
        "encoder": selected_encoder,
        "crf": crf,
        "cpu_preset": cpu_preset,
        "nvenc_cq": nvenc_cq,
        "nvenc_preset": nvenc_preset,
    }
    cache_path = output.with_suffix(output.suffix + ".json")

    if output.exists() and cache_path.exists():
        try:
            existing_cache = json.loads(cache_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            existing_cache = None

        if existing_cache == cache_data:
            return {
                "path": output,
                "created": False,
                "cached": True,
                "normalized": True,
                "encoder": selected_encoder,
                "source_color": source_color,
            }

    output.parent.mkdir(parents=True, exist_ok=True)
    video_filter = (
        "zscale=transfer=linear:npl=100,"
        "format=gbrpf32le,"
        "zscale=primaries=bt709,"
        "tonemap=tonemap=hable:desat=2,"
        "zscale=transfer=bt709:matrix=bt709:range=limited,"
        "format=yuv420p"
    )
    encoder_options = (
        [
            "-c:v", "h264_nvenc",
            "-preset", nvenc_preset,
            "-cq", str(nvenc_cq),
            "-b:v", "0",
        ]
        if selected_encoder == "nvenc"
        else [
            "-c:v", "libx264",
            "-preset", cpu_preset,
            "-crf", str(crf),
        ]
    )
    command = [
        "ffmpeg",
        "-y",
        "-loglevel", "error",
        "-i", str(source),
        "-map", "0:v:0",
        "-an",
        "-vf", video_filter,
        *encoder_options,
        "-pix_fmt", "yuv420p",
        "-color_range", "tv",
        "-colorspace", "bt709",
        "-color_primaries", "bt709",
        "-color_trc", "bt709",
        "-fps_mode", "passthrough",
        "-movflags", "+faststart",
        "-progress", "pipe:1",
        "-nostats",
        str(output),
    ]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    if process.stdout is None:
        raise RuntimeError("Could not read FFmpeg normalization progress")

    for line in process.stdout:
        key, separator, value = line.strip().partition("=")
        if separator and key == "out_time_us" and progress_callback is not None:
            processed_seconds = int(value) / 1_000_000
            progress_callback(
                min(processed_seconds, source_info.duration_seconds),
                source_info.duration_seconds,
            )

    return_code = process.wait()
    error_text = process.stderr.read() if process.stderr is not None else ""
    if return_code != 0:
        output.unlink(missing_ok=True)
        raise RuntimeError(
            f"FFmpeg could not create the SDR BT.709 analysis video:\n"
            f"{error_text[-4000:]}"
        )

    cache_path.write_text(
        json.dumps(cache_data, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    if progress_callback is not None:
        progress_callback(source_info.duration_seconds, source_info.duration_seconds)

    return {
        "path": output,
        "created": True,
        "cached": False,
        "normalized": True,
        "encoder": selected_encoder,
        "source_color": source_color,
    }

def read_nth_frame(video_path, frame_no):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_no)

    ok, frame = cap.read()
    cap.release()

    if not ok:
        raise RuntimeError(f"Could not read frame {frame_no}")

    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

def create_browser_preview(
    video_path: str | Path,
    output_path: str | Path,
    *,
    width: int = 360,
) -> Path:
    """Create a small H.264 preview suitable for embedding in a notebook."""
    if not ffmpeg_available():
        raise RuntimeError("FFmpeg was not found on PATH")
    if width < 120:
        raise ValueError("Browser preview width must be at least 120 pixels")
    if width % 2:
        width -= 1

    source = Path(video_path).expanduser().resolve()
    output = Path(output_path).expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(source),
        "-vf",
        f"scale={width}:-2",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "27",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "96k",
        "-movflags",
        "+faststart",
        str(output),
    ]
    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        raise RuntimeError(
            f"FFmpeg could not create the browser preview:\n{completed.stderr[-4000:]}"
        )
    return output
