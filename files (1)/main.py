import os
import json
import uuid
import subprocess
import asyncio
import anthropic
import whisper
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
import shutil
from typing import AsyncGenerator

app = FastAPI(title="ClipFire API v2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = "uploads"
OUTPUT_DIR = "outputs"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)

app.mount("/clips", StaticFiles(directory=OUTPUT_DIR), name="clips")

# In-memory job store (use Redis for production)
job_status: dict = {}

print("Loading Whisper model...")
whisper_model = whisper.load_model("base")
print("Whisper ready.")

anthropic_client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))


# ─────────────────────────────────────────────
# UTILITIES
# ─────────────────────────────────────────────

def get_video_info(video_path: str) -> tuple[float, int, int]:
    """Returns (duration_secs, width, height)."""
    result = subprocess.run([
        "ffprobe", "-v", "error",
        "-select_streams", "v:0",
        "-show_entries", "stream=width,height",
        "-show_entries", "format=duration",
        "-of", "json", video_path
    ], capture_output=True, text=True)
    data = json.loads(result.stdout)
    duration = float(data["format"]["duration"])
    width = data["streams"][0]["width"]
    height = data["streams"][0]["height"]
    return duration, width, height


def parse_timestamp(ts: str) -> float:
    parts = ts.strip().split(":")
    if len(parts) == 3:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    return int(parts[0]) * 60 + float(parts[1])


def format_srt_time(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    ms = int((seconds % 1) * 1000)
    return f"{h:02}:{m:02}:{s:02},{ms:03}"


def set_status(job_id: str, step: str, detail: str = "", progress: int = 0):
    if job_id not in job_status:
        job_status[job_id] = {}
    job_status[job_id].update({"step": step, "detail": detail, "progress": progress})


# ─────────────────────────────────────────────
# AUDIO ENERGY ANALYSIS
# ─────────────────────────────────────────────

def extract_audio_energy(video_path: str) -> list[dict]:
    """Compute RMS energy per second. Returns top energy peaks."""
    audio_path = video_path + "_audio.wav"
    try:
        subprocess.run([
            "ffmpeg", "-y", "-i", video_path,
            "-ac", "1", "-ar", "16000", "-vn", audio_path
        ], capture_output=True, check=True)

        result = subprocess.run([
            "ffmpeg", "-y", "-i", audio_path,
            "-f", "s16le", "-ac", "1", "-ar", "16000", "pipe:1"
        ], capture_output=True)

        samples = np.frombuffer(result.stdout, dtype=np.int16).astype(np.float32)
        sr = 16000
        hop = sr // 2  # 0.5s hop

        peaks = []
        for i in range(0, len(samples) - sr, hop):
            chunk = samples[i:i + sr]
            rms = float(np.sqrt(np.mean(chunk ** 2)))
            peaks.append({"time": i / sr, "energy": rms})

        peaks.sort(key=lambda x: x["energy"], reverse=True)
        return peaks[:50]
    except Exception as e:
        print(f"Audio energy: {e}")
        return []
    finally:
        if os.path.exists(audio_path):
            os.remove(audio_path)


# ─────────────────────────────────────────────
# SCENE DETECTION (via FFmpeg built-in)
# ─────────────────────────────────────────────

def detect_scene_changes(video_path: str) -> list[float]:
    """Find timestamps where scene changes occur."""
    try:
        result = subprocess.run([
            "ffmpeg", "-i", video_path,
            "-vf", "select='gt(scene,0.35)',showinfo",
            "-f", "null", "-"
        ], capture_output=True, text=True)

        scenes = []
        for line in result.stderr.split("\n"):
            if "pts_time:" in line:
                try:
                    pts = line.split("pts_time:")[1].split(" ")[0]
                    scenes.append(float(pts))
                except:
                    pass
        return scenes
    except Exception as e:
        print(f"Scene detect: {e}")
        return []


# ─────────────────────────────────────────────
# WHISPER FULL TRANSCRIPT
# ─────────────────────────────────────────────

def transcribe_full_video(video_path: str) -> dict:
    """Transcribe entire video. Returns text + timestamped segments."""
    result = whisper_model.transcribe(video_path, word_timestamps=True, verbose=False)
    return {
        "text": result["text"].strip(),
        "segments": [
            {
                "start": round(seg["start"], 2),
                "end": round(seg["end"], 2),
                "text": seg["text"].strip()
            }
            for seg in result["segments"]
        ]
    }


def build_transcript_context(segments: list, max_chars: int = 8000) -> str:
    lines = []
    for seg in segments:
        m = int(seg["start"] // 60)
        s = int(seg["start"] % 60)
        lines.append(f"[{m}:{s:02}] {seg['text']}")
    full = "\n".join(lines)
    if len(full) > max_chars:
        half = max_chars // 2
        full = full[:half] + "\n...[middle trimmed for length]...\n" + full[-half:]
    return full


# ─────────────────────────────────────────────
# CLAUDE ANALYSIS (with real transcript + signals)
# ─────────────────────────────────────────────

def analyze_with_claude(
    filename: str, duration_secs: float,
    duration_pref: str, platform: str, num_clips: int,
    transcript_context: str = "",
    energy_peaks: list = None,
    scene_changes: list = None
) -> list:
    mins = int(duration_secs // 60)
    secs = int(duration_secs % 60)
    duration_str = f"{mins}:{secs:02}"

    platform_map = {
        "tiktok": "TikTok", "reels": "Instagram Reels",
        "shorts": "YouTube Shorts", "all": "TikTok, Instagram Reels, and YouTube Shorts"
    }
    dur_map = {
        "30-45": "30–45 seconds", "45-60": "45–60 seconds",
        "30-60": "30–60 seconds (pick most viral length)"
    }

    transcript_section = ""
    if transcript_context:
        transcript_section = f"""
FULL TRANSCRIPT (timestamped):
{transcript_context}

Base your selections on REAL moments from the transcript above.
"""

    energy_section = ""
    if energy_peaks:
        peak_times = ", ".join([
            f"{int(p['time']//60)}:{int(p['time']%60):02}"
            for p in energy_peaks[:10]
        ])
        energy_section = f"\nHIGHEST AUDIO ENERGY (loudest moments): {peak_times}\n"

    scene_section = ""
    if scene_changes:
        scene_times = ", ".join([
            f"{int(t//60)}:{int(t%60):02}" for t in scene_changes[:15]
        ])
        scene_section = f"\nSCENE CHANGES AT: {scene_times}\n"

    prompt = f"""You are a world-class viral content strategist with billions of views under your belt.

Video: "{filename}" | Duration: {duration_str} | Target: {platform_map.get(platform,'TikTok')} | Clip length: {dur_map.get(duration_pref,'30-60s')}
{transcript_section}{energy_section}{scene_section}
Find the {num_clips} BEST viral moments. Prioritize: strong hooks in first 3s, emotional resonance, surprise, quotable lines, satisfying arcs.

{"Use ACTUAL quotes and moments from the transcript." if transcript_context else "Use the audio energy and scene data to estimate best moments."}

For each clip:
- title: punchy curiosity-driven title
- start: M:SS timestamp
- end: M:SS timestamp
- score: 70-99
- reason: specific reason it will go viral (reference actual content if transcript available)
- hook: one of [Emotional Peak, Hot Take, Surprising Reveal, Laugh Moment, Quotable Line, Mic Drop, Story Arc, Controversy]
- hashtags: 3 platform-specific hashtags
- suggested_caption: 1-sentence social post caption using best quote from the moment

ALL timestamps must be within 0:00 to {duration_str}. Avoid overlapping clips.

Return ONLY valid JSON, no markdown:
{{"clips":[{{"title":"","start":"0:14","end":"1:02","score":94,"reason":"","hook":"","hashtags":[],"suggested_caption":""}}]}}"""

    message = anthropic_client.messages.create(
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        messages=[{"role": "user", "content": prompt}]
    )
    text = message.content[0].text.strip().replace("```json", "").replace("```", "").strip()
    return json.loads(text)["clips"]


# ─────────────────────────────────────────────
# VIDEO TRIMMING + VERTICAL CROP (9:16)
# ─────────────────────────────────────────────

def trim_clip(source: str, start_sec: float, end_sec: float, out_path: str,
              vertical_crop: bool = False, width: int = 1920, height: int = 1080):
    duration = end_sec - start_sec
    filters = []

    if vertical_crop:
        # Center-crop to 9:16
        target_w = int(height * 9 / 16)
        target_w = target_w if target_w % 2 == 0 else target_w - 1
        x_offset = max(0, (width - target_w) // 2)
        filters.append(f"crop={target_w}:{height}:{x_offset}:0")
        filters.append("scale=1080:1920")
    else:
        filters.append("scale=trunc(iw/2)*2:trunc(ih/2)*2")

    subprocess.run([
        "ffmpeg", "-y",
        "-ss", str(start_sec), "-i", source,
        "-t", str(duration),
        "-vf", ",".join(filters),
        "-c:v", "libx264", "-preset", "fast", "-crf", "22",
        "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart",
        out_path
    ], check=True, capture_output=True)


def burn_captions(clip_path: str, out_path: str, segments: list):
    """Burn pre-computed caption segments into clip."""
    srt_path = clip_path + ".srt"
    with open(srt_path, "w", encoding="utf-8") as f:
        for i, seg in enumerate(segments):
            if seg["text"].strip():
                f.write(f"{i+1}\n{format_srt_time(seg['start'])} --> {format_srt_time(seg['end'])}\n{seg['text'].strip()}\n\n")

    style = "FontName=Arial,FontSize=20,PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H80000000,Outline=2,Shadow=1,Bold=1,Alignment=2,MarginV=40"
    srt_escaped = srt_path.replace("\\", "/")

    subprocess.run([
        "ffmpeg", "-y", "-i", clip_path,
        "-vf", f"subtitles={srt_escaped}:force_style='{style}'",
        "-c:a", "copy", out_path
    ], check=True, capture_output=True)

    os.remove(srt_path)


# ─────────────────────────────────────────────
# BACKGROUND JOB
# ─────────────────────────────────────────────

async def process_video_job(job_id, input_path, original_filename,
                            duration_pref, platform, num_clips,
                            add_captions, vertical_crop):
    try:
        set_status(job_id, "measuring", "Getting video info...", 5)
        video_duration, vid_w, vid_h = get_video_info(input_path)

        # 1. Full Whisper transcription
        set_status(job_id, "transcribing", f"Transcribing audio ({int(video_duration/60)} min video — please wait)...", 10)
        transcript_data = await asyncio.get_event_loop().run_in_executor(
            None, transcribe_full_video, input_path
        )
        transcript_context = build_transcript_context(transcript_data["segments"])

        # 2. Audio energy
        set_status(job_id, "analyzing_audio", "Detecting loudest/most energetic moments...", 40)
        energy_peaks = await asyncio.get_event_loop().run_in_executor(
            None, extract_audio_energy, input_path
        )

        # 3. Scene changes
        set_status(job_id, "detecting_scenes", "Finding scene changes...", 50)
        scene_changes = await asyncio.get_event_loop().run_in_executor(
            None, detect_scene_changes, input_path
        )

        # 4. Claude analysis with real signals
        set_status(job_id, "claude_analysis", "Claude is reading the transcript and selecting viral moments...", 58)
        clips = await asyncio.get_event_loop().run_in_executor(
            None,
            lambda: analyze_with_claude(
                filename=original_filename,
                duration_secs=video_duration,
                duration_pref=duration_pref,
                platform=platform,
                num_clips=num_clips,
                transcript_context=transcript_context,
                energy_peaks=energy_peaks,
                scene_changes=scene_changes
            )
        )

        # 5. Trim + caption each clip
        results = []
        for i, clip in enumerate(clips):
            prog = 62 + int((i / len(clips)) * 30)
            set_status(job_id, "trimming", f"Trimming clip {i+1}/{len(clips)}...", prog)

            try:
                start_sec = parse_timestamp(clip["start"])
                end_sec = parse_timestamp(clip["end"])
                start_sec = max(0, min(start_sec, video_duration - 5))
                end_sec = max(start_sec + 10, min(end_sec, video_duration))

                raw_path = os.path.join(OUTPUT_DIR, f"{job_id}_clip{i+1}_raw.mp4")
                final_path = os.path.join(OUTPUT_DIR, f"{job_id}_clip{i+1}.mp4")

                await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda s=start_sec, e=end_sec, r=raw_path: trim_clip(
                        input_path, s, e, r, vertical_crop, vid_w, vid_h
                    )
                )

                # Clip-relative transcript segments
                clip_segs = [
                    {**seg, "start": seg["start"] - start_sec, "end": seg["end"] - start_sec}
                    for seg in transcript_data["segments"]
                    if seg["start"] >= start_sec - 0.5 and seg["end"] <= end_sec + 0.5
                ]

                clip_text = " ".join(s["text"] for s in clip_segs).strip()

                if add_captions and clip_segs:
                    set_status(job_id, "captioning", f"Burning captions into clip {i+1}...", prog + 3)
                    await asyncio.get_event_loop().run_in_executor(
                        None, lambda r=raw_path, f=final_path, s=clip_segs: burn_captions(r, f, s)
                    )
                    if os.path.exists(raw_path):
                        os.remove(raw_path)
                else:
                    os.rename(raw_path, final_path)

                results.append({
                    **clip,
                    "rank": i + 1,
                    "download_url": f"/clips/{job_id}_clip{i+1}.mp4",
                    "duration_secs": round(end_sec - start_sec, 1),
                    "transcript": clip_text,
                    "vertical": vertical_crop
                })

            except Exception as e:
                results.append({**clip, "rank": i + 1, "error": str(e), "download_url": None})

        set_status(job_id, "done", "All clips ready!", 100)
        job_status[job_id]["results"] = {
            "job_id": job_id,
            "clips": results,
            "video_duration": video_duration,
            "transcript_available": bool(transcript_context),
            "scenes_detected": len(scene_changes),
            "energy_peaks_found": len(energy_peaks)
        }

    except Exception as e:
        set_status(job_id, "error", str(e), 0)
    finally:
        if os.path.exists(input_path):
            os.remove(input_path)


# ─────────────────────────────────────────────
# ROUTES
# ─────────────────────────────────────────────

@app.post("/analyze")
async def analyze_video(
    file: UploadFile = File(...),
    duration_pref: str = Form("45-60"),
    platform: str = Form("reels"),
    num_clips: int = Form(3),
    add_captions: bool = Form(False),
    vertical_crop: bool = Form(False)
):
    job_id = str(uuid.uuid4())[:8]
    ext = os.path.splitext(file.filename)[1] or ".mp4"
    input_path = os.path.join(UPLOAD_DIR, f"{job_id}{ext}")

    set_status(job_id, "uploading", "Receiving large file...", 1)

    # Chunked write — handles 1.8GB+ files without memory issues
    with open(input_path, "wb") as f:
        while True:
            chunk = await file.read(8 * 1024 * 1024)  # 8MB chunks
            if not chunk:
                break
            f.write(chunk)

    set_status(job_id, "queued", "File received!", 5)
    asyncio.create_task(process_video_job(
        job_id, input_path, file.filename,
        duration_pref, platform, num_clips,
        add_captions, vertical_crop
    ))

    return {"job_id": job_id, "status": "processing"}


@app.get("/status/{job_id}")
async def get_status(job_id: str):
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    return job_status[job_id]


@app.get("/results/{job_id}")
async def get_results(job_id: str):
    if job_id not in job_status:
        raise HTTPException(status_code=404, detail="Job not found")
    s = job_status[job_id]
    if s["step"] == "error":
        raise HTTPException(status_code=500, detail=s["detail"])
    if s["step"] != "done":
        raise HTTPException(status_code=202, detail=s["step"])
    return s.get("results", {})


@app.get("/stream/{job_id}")
async def stream_progress(job_id: str):
    """Server-Sent Events — real-time progress stream."""
    step_labels = {
        "uploading": "📤 Receiving file...",
        "queued": "⏳ Queued...",
        "measuring": "📐 Reading video metadata...",
        "transcribing": "🎤 Transcribing with Whisper (may take a few minutes)...",
        "analyzing_audio": "🔊 Analysing audio energy peaks...",
        "detecting_scenes": "🎬 Detecting scene changes...",
        "claude_analysis": "🤖 Claude reading transcript & selecting viral moments...",
        "trimming": "✂️ Trimming clips with FFmpeg...",
        "captioning": "💬 Burning captions...",
        "done": "✅ All done!",
        "error": "❌ Error"
    }

    async def generator() -> AsyncGenerator[str, None]:
        last = -1
        timeout = 0
        while timeout < 1800:  # 30 min max
            if job_id in job_status:
                s = job_status[job_id]
                if s["progress"] != last or s["step"] in ("done", "error"):
                    last = s["progress"]
                    payload = json.dumps({
                        "step": s["step"],
                        "label": step_labels.get(s["step"], s["step"]),
                        "detail": s.get("detail", ""),
                        "progress": s["progress"]
                    })
                    yield f"data: {payload}\n\n"
                    if s["step"] in ("done", "error"):
                        break
            await asyncio.sleep(1)
            timeout += 1

    return StreamingResponse(
        generator(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "whisper": "loaded",
        "ffmpeg": bool(shutil.which("ffmpeg")),
        "ffprobe": bool(shutil.which("ffprobe"))
    }
