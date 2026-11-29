"""The 5-stage generation pipeline.

Every stage does real work and reports real progress through the job object:
  1. Writing your script with Gemini
  2. Creating the voiceover          (edge-tts, one mp3 per scene)
  3. Generating the scene images     (Imagen, pollinations.ai fallback)
  4. Rendering the video             (ffmpeg, see render.py)
  5. Preparing your video            (meta.json + finalize)
"""

import asyncio
import base64
import json
import os
import re
import shutil
import urllib.parse
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path

import requests
from PIL import Image

from render import CANVASES, normalize_ratio, probe_duration, render_video

STAGES = [
    "Writing your script with Gemini",
    "Creating the voiceover",
    "Generating the scene images",
    "Rendering the video",
    "Preparing your video",
]

STYLE_PROMPTS = {
    "Dark Cinematic Mascot": (
        "dark cinematic flat illustration, cute mascot character with full "
        "hair, deep teal and warm orange palette, dramatic lighting, no text"
    ),
    "Flat 2D Illustration": (
        "flat 2D vector illustration, clean shapes, bold solid colors, "
        "minimal shading, cheerful mood, no text"
    ),
    "3D Cartoon": (
        "3D cartoon render, Pixar-style characters, soft studio lighting, "
        "smooth textures, vibrant colors, no text"
    ),
    "Stick Figure": (
        "minimalist stick figure doodle drawing, black marker lines on a "
        "clean whiteboard background, simple and playful, no text"
    ),
    "Anime": (
        "anime style illustration, vibrant colors, cel shading, expressive "
        "characters, detailed background, no text"
    ),
    "Realistic": (
        "photorealistic cinematic image, natural lighting, shallow depth of "
        "field, high detail, no text"
    ),
}

GEMINI_MODEL = "gemini-3-flash-preview"
GEMINI_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_MODEL}:generateContent"
)
IMAGEN_MODEL = "imagen-4.0-fast-generate-001"
IMAGEN_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{IMAGEN_MODEL}:predict"
)
TTS_VOICE = "en-US-ChristopherNeural"
NUM_SCENES = 5


class PipelineError(Exception):
    pass


# --------------------------------------------------------------------------
# Stage 1 — script with Gemini
# --------------------------------------------------------------------------

def _script_prompt(idea: str, style: str, ratio: str) -> str:
    style_text = STYLE_PROMPTS[style]
    return f"""You are the script engine of an automatic YouTube video system.

IDEA: {idea}
VIDEO: 30 seconds, aspect ratio {ratio}, English narration.
VISUAL STYLE (use these exact words at the start of every image prompt):
{style_text}

First create ONE main character and write a CHARACTER CARD: his name, age,
hair style and color, face, skin tone, clothes and their colors, and one
object he carries. The character card text must be repeated WORD FOR WORD
inside every scene's image prompt.

Then write exactly {NUM_SCENES} scenes. Each scene has:
- "narration": one or two short spoken English sentences. All narrations
  together must total about 78 words (for a 30-second video).
- "image_prompt": ONE detailed image prompt that begins with the visual
  style words above, then repeats the CHARACTER CARD word for word, then
  describes the scene's action and setting.

Also write an SEO "title" for the video.

Reply with ONLY a JSON object in exactly this shape, no markdown fences:
{{"character_card": "...", "title": "...", "scenes": [{{"narration": "...", "image_prompt": "..."}}]}}
"""


def _parse_script_json(text: str) -> dict:
    """Parse Gemini's JSON reply, tolerating fences and surrounding prose."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass
    start, end = cleaned.find("{"), cleaned.rfind("}")
    if start != -1 and end > start:
        try:
            return json.loads(cleaned[start:end + 1])
        except json.JSONDecodeError:
            pass
    # Last resort: pull NARRATION:/IMAGE PROMPT: style blocks out of prose.
    scenes = []
    blocks = re.split(r"SCENE\s*\d+\s*[:\-]?", cleaned, flags=re.IGNORECASE)
    for block in blocks[1:]:
        narr = re.search(r"NARRATION\s*:\s*(.+?)(?=IMAGE PROMPT\s*:|$)",
                         block, flags=re.IGNORECASE | re.DOTALL)
        img = re.search(r"IMAGE PROMPT\s*:\s*(.+)$", block,
                        flags=re.IGNORECASE | re.DOTALL)
        if narr and img:
            scenes.append({
                "narration": " ".join(narr.group(1).split()),
                "image_prompt": " ".join(img.group(1).split()),
            })
    title_match = re.search(r"TITLE\s*:\s*(.+)", cleaned, flags=re.IGNORECASE)
    if scenes:
        return {
            "character_card": "",
            "title": title_match.group(1).strip() if title_match else "",
            "scenes": scenes,
        }
    raise PipelineError("Could not parse the script returned by Gemini.")


def stage_script(job, idea: str, style: str, ratio: str) -> dict:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise PipelineError("GEMINI_API_KEY not set")
    job.update(0, 5)
    resp = requests.post(
        GEMINI_URL,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json={
            "contents": [{"parts": [{"text": _script_prompt(idea, style, ratio)}]}],
            "generationConfig": {
                "temperature": 0.8,
                "maxOutputTokens": 3000,
                "responseMimeType": "application/json",
            },
        },
        timeout=120,
    )
    if resp.status_code != 200:
        raise PipelineError(
            f"Gemini script request failed (HTTP {resp.status_code}): "
            f"{resp.text[:400]}"
        )
    data = resp.json()
    try:
        text = data["candidates"][0]["content"]["parts"][0]["text"]
    except (KeyError, IndexError, TypeError) as exc:
        raise PipelineError(f"Unexpected Gemini response shape: {exc}")
    script = _parse_script_json(text)
    scenes = script.get("scenes") or []
    if len(scenes) < NUM_SCENES:
        raise PipelineError(
            f"Gemini returned only {len(scenes)} scenes, expected {NUM_SCENES}."
        )
    script["scenes"] = scenes[:NUM_SCENES]
    (job.dir / "script.json").write_text(
        json.dumps(script, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    job.update(0, 20)
    return script


# --------------------------------------------------------------------------
# Stage 2 — voiceover with edge-tts
# --------------------------------------------------------------------------

async def _tts_all(scenes: list[dict], job) -> list[Path]:
    import edge_tts

    paths: list[Path] = []
    for i, scene in enumerate(scenes):
        out = job.dir / f"voice_{i + 1}.mp3"
        communicate = edge_tts.Communicate(scene["narration"], TTS_VOICE)
        await communicate.save(str(out))
        if not out.exists() or out.stat().st_size == 0:
            raise PipelineError(f"edge-tts produced no audio for scene {i + 1}")
        paths.append(out)
        job.update(1, 20 + int(16 * (i + 1) / len(scenes)))
    return paths


def stage_voiceover(job, scenes: list[dict]) -> tuple[list[Path], list[float]]:
    paths = asyncio.run(_tts_all(scenes, job))
    durations = [probe_duration(p) for p in paths]
    job.update(1, 40)
    return paths, durations


# --------------------------------------------------------------------------
# Stage 3 — scene images (Imagen, pollinations.ai fallback)
# --------------------------------------------------------------------------

def _imagen_image(prompt: str, ratio: str, api_key: str) -> bytes:
    resp = requests.post(
        IMAGEN_URL,
        headers={"Content-Type": "application/json", "x-goog-api-key": api_key},
        json={
            "instances": [{"prompt": prompt}],
            "parameters": {"sampleCount": 1, "aspectRatio": ratio},
        },
        timeout=180,
    )
    if resp.status_code != 200:
        raise PipelineError(
            f"Imagen failed (HTTP {resp.status_code}): {resp.text[:300]}"
        )
    predictions = resp.json().get("predictions") or []
    if not predictions or "bytesBase64Encoded" not in predictions[0]:
        raise PipelineError("Imagen returned no image data.")
    return base64.b64decode(predictions[0]["bytesBase64Encoded"])


def _pollinations_image(prompt: str, width: int, height: int) -> bytes:
    url = (
        "https://image.pollinations.ai/prompt/"
        + urllib.parse.quote(prompt, safe="")
        + f"?width={width}&height={height}&nologo=true"
    )
    resp = requests.get(url, timeout=180)
    if resp.status_code != 200 or len(resp.content) < 5000:
        raise PipelineError(
            f"Fallback image service failed (HTTP {resp.status_code})."
        )
    return resp.content


def stage_images(job, scenes: list[dict], ratio: str) -> list[Path]:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise PipelineError("GEMINI_API_KEY not set")
    width, height = CANVASES[ratio]
    paths: list[Path] = []
    for i, scene in enumerate(scenes):
        prompt = scene["image_prompt"]
        try:
            raw = _imagen_image(prompt, ratio, api_key)
        except Exception:
            raw = _pollinations_image(prompt, width, height)
        out = job.dir / f"{i + 1}.png"
        with Image.open(BytesIO(raw)) as img:
            img.convert("RGB").save(out, format="PNG")
        paths.append(out)
        job.update(2, 40 + int(16 * (i + 1) / len(scenes)))
    job.update(2, 60)
    return paths


# --------------------------------------------------------------------------
# Stage 4 + 5 — render and finalize
# --------------------------------------------------------------------------

def stage_render(job, images: list[Path], audios: list[Path],
                 durations: list[float], ratio: str) -> Path:
    job.update(3, 65)
    out = job.dir / "final.mp4"
    render_video(images, audios, durations, ratio, out)
    if not out.exists() or out.stat().st_size == 0:
        raise PipelineError("Rendering produced no video file.")
    job.update(3, 85)
    return out


def stage_finalize(job, script: dict, idea: str, style: str, ratio: str) -> None:
    job.update(4, 92)
    final = job.dir / "final.mp4"
    served = job.dir / "video.mp4"
    shutil.copyfile(final, served)
    meta = {
        "idea": idea,
        "style": style,
        "ratio": ratio,
        "title": script.get("title", ""),
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
    (job.dir / "meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    job.update(4, 100)


# --------------------------------------------------------------------------
# Orchestration
# --------------------------------------------------------------------------

def run_pipeline(job, idea: str, style: str, ratio: str) -> None:
    """Run all 5 stages; job state is updated as real work completes."""
    ratio = normalize_ratio(ratio)
    script = stage_script(job, idea, style, ratio)
    audios, durations = stage_voiceover(job, script["scenes"])
    images = stage_images(job, script["scenes"], ratio)
    stage_render(job, images, audios, durations, ratio)
    stage_finalize(job, script, idea, style, ratio)
    job.title = script.get("title", "")
