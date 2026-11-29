"""Stage 4: render the final video with ffmpeg.

Per scene: the still image is scaled/cropped to the target canvas and given a
slow zoom-in (zoompan). Scene clips are then joined with 0.5s xfade
crossfades, with each scene's narration clip as its audio. No captions or
subtitles are burned in.
"""

import subprocess
from pathlib import Path

FPS = 30
XFADE = 0.5  # seconds of crossfade between scenes

CANVASES = {
    "16:9": (1280, 720),
    "9:16": (720, 1280),
    "1:1": (1080, 1080),
}


def normalize_ratio(ratio: str) -> str:
    for key in CANVASES:
        if ratio.strip().startswith(key):
            return key
    raise ValueError(f"Unsupported aspect ratio: {ratio!r}")


def _run(cmd: list[str]) -> None:
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            "ffmpeg failed:\n" + " ".join(cmd) + "\n" + proc.stderr[-3000:]
        )


def probe_duration(path: Path) -> float:
    proc = subprocess.run(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(path),
        ],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(f"ffprobe failed for {path}: {proc.stderr[-500:]}")
    return float(proc.stdout.strip())


def _render_segment(image: Path, audio: Path, duration: float,
                    width: int, height: int, out: Path) -> None:
    frames = max(1, round(duration * FPS))
    big_w, big_h = width * 2, height * 2
    vf = (
        f"[0:v]scale={big_w}:{big_h}:force_original_aspect_ratio=increase,"
        f"crop={big_w}:{big_h},"
        f"zoompan=z='min(zoom+0.0012,1.18)':x='iw/2-(iw/zoom/2)':"
        f"y='ih/2-(ih/zoom/2)':d={frames}:s={width}x{height}:fps={FPS},"
        f"format=yuv420p[v];"
        f"[1:a]aresample=44100,apad,atrim=0:{duration:.3f}[a]"
    )
    _run([
        "ffmpeg", "-y", "-i", str(image), "-i", str(audio),
        "-filter_complex", vf,
        "-map", "[v]", "-map", "[a]", "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k", str(out),
    ])


def render_video(images: list[Path], audios: list[Path],
                 durations: list[float], ratio: str, out_path: Path) -> Path:
    """Render scenes + narration into out_path (H.264 + AAC mp4)."""
    if not (len(images) == len(audios) == len(durations)):
        raise ValueError("images, audios and durations must have equal length")
    if len(images) < 1:
        raise ValueError("at least one scene is required")

    ratio = normalize_ratio(ratio)
    width, height = CANVASES[ratio]
    workdir = out_path.parent
    workdir.mkdir(parents=True, exist_ok=True)

    segments: list[Path] = []
    for i, (img, aud, dur) in enumerate(zip(images, audios, durations)):
        seg = workdir / f"segment_{i}.mp4"
        _render_segment(img, aud, dur, width, height, seg)
        segments.append(seg)

    if len(segments) == 1:
        _run(["ffmpeg", "-y", "-i", str(segments[0]),
              "-c", "copy", "-movflags", "+faststart", str(out_path)])
        return out_path

    # Chain xfade / acrossfade joins. Join k (1-based) starts at
    # sum(durations of segments before it) - k * XFADE in the merged timeline.
    cmd: list[str] = ["ffmpeg", "-y"]
    for seg in segments:
        cmd += ["-i", str(seg)]

    filters: list[str] = []
    v_label, a_label = "[0:v]", "[0:a]"
    elapsed = durations[0]
    for k in range(1, len(segments)):
        offset = elapsed - XFADE
        v_out = f"[vx{k}]"
        a_out = f"[ax{k}]"
        filters.append(
            f"{v_label}[{k}:v]xfade=transition=fade:duration={XFADE}:"
            f"offset={offset:.3f}{v_out}"
        )
        filters.append(f"{a_label}[{k}:a]acrossfade=d={XFADE}{a_out}")
        v_label, a_label = v_out, a_out
        elapsed += durations[k] - XFADE

    cmd += [
        "-filter_complex", ";".join(filters),
        "-map", v_label, "-map", a_label,
        "-c:v", "libx264", "-preset", "medium", "-crf", "20",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", str(out_path),
    ]
    _run(cmd)
    return out_path
