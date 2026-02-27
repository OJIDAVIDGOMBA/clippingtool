# 🔥 ClipFire v2 — Setup Guide

## What's New in v2
- ✅ **Real Whisper transcript fed to Claude** — actual speech analysis, not guessing
- ✅ **Audio energy detection** — finds loudest/most energetic moments via numpy RMS
- ✅ **Scene change detection** — uses FFmpeg's built-in scene filter (no extra lib needed)
- ✅ **9:16 vertical crop** — center-crops to portrait for TikTok/Reels
- ✅ **Large file support** — chunked upload handles 1.8GB+ files without memory issues
- ✅ **Real-time progress** — Server-Sent Events stream shows every step live
- ✅ **Suggested captions** — Claude writes a social post caption using real quotes
- ✅ **Copy caption button** — one click to clipboard

---

## What You Need (All Free)

| Tool | Purpose | Install |
|------|---------|---------|
| Python 3.10+ | Backend runtime | python.org |
| FFmpeg | Trim clips + scene detection | See below |
| Whisper | Local transcription + captions | pip |
| Anthropic API key | Viral moment selection | console.anthropic.com |

---

## Step 1 — Install FFmpeg

**Mac:** `brew install ffmpeg`

**Windows:** https://ffmpeg.org/download.html → Add to PATH

**Linux:** `sudo apt install ffmpeg`

---

## Step 2 — Python setup

```bash
cd backend

python -m venv venv
source venv/bin/activate        # Mac/Linux
# venv\Scripts\activate         # Windows

pip install -r requirements.txt
```

> **Note:** First run downloads the Whisper model (~145MB for "base"). PyTorch is included.

---

## Step 3 — Set API key

```bash
export ANTHROPIC_API_KEY=sk-ant-your-key-here
# Windows:
# set ANTHROPIC_API_KEY=sk-ant-your-key-here
```

---

## Step 4 — Increase upload size limit (for 1.8GB files)

Start the server with a high body size limit:

```bash
uvicorn main:app --reload --port 8000 --timeout-keep-alive 600
```

Also edit `main.py` startup if you want to set a hard limit — by default FastAPI has no size limit.

For very large files (1GB+), consider running with:
```bash
uvicorn main:app --reload --port 8000 --timeout-keep-alive 600 --limit-max-requests 10
```

---

## Step 5 — Open the frontend

Open `frontend/index.html` in your browser.
Click **Test** next to the backend URL — should show "Online ✓"

---

## How the v2 Pipeline Works

```
[Your 1.8GB Video]
        │
        ▼ (chunked 8MB at a time)
[FastAPI — saved to disk]
        │
        ▼
[ffprobe — duration + dimensions]
        │
        ▼
[Whisper — full transcript with timestamps]  ← NEW ✨
        │
        ▼
[NumPy — RMS audio energy per second]        ← NEW ✨
        │
        ▼
[FFmpeg — scene change detection]            ← NEW ✨
        │
        ▼
[Claude — reads REAL transcript + signals]   ← UPGRADED ✨
   → Picks viral moments based on actual words
   → Scores each moment
   → Writes suggested captions with real quotes
        │
        ▼
[FFmpeg — trims real MP4 clips]
   + optional 9:16 vertical crop             ← NEW ✨
        │
        ▼
[Whisper — burns captions into clips]        ← UPGRADED ✨
   (reuses pre-computed segments)
        │
        ▼
[Download your clips! 🎬]
```

---

## Performance Notes for Large Files (1.8GB+)

| Step | Time estimate (1.8GB ~60min video) |
|------|-------------------------------------|
| Upload (local) | ~10–30 seconds |
| Whisper transcription | 5–15 minutes (base model) |
| Audio energy | ~30 seconds |
| Scene detection | ~2 minutes |
| Claude analysis | ~5 seconds |
| FFmpeg trimming (3 clips) | ~30 seconds |
| Caption burning (optional) | ~2 minutes |

**Speed tip:** Switch Whisper to `"tiny"` model in `main.py` for ~3x faster transcription at slightly lower accuracy.

---

## Whisper Model Options

In `main.py`: `whisper_model = whisper.load_model("base")`

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| `tiny` | 75MB | ⚡⚡⚡ Fastest | OK |
| `base` | 145MB | ⚡⚡ Fast | Good ← **default** |
| `small` | 465MB | ⚡ Medium | Better |
| `medium` | 1.5GB | 🐢 Slow | Best |

---

## Free Hosting (when ready to deploy)

| Platform | Notes |
|----------|-------|
| **Railway.app** | Best for Python + large uploads |
| **Render.com** | Free tier, 750hrs/month |
| **Fly.io** | Docker-based, generous free tier |

For any platform: add `ANTHROPIC_API_KEY` as an env var and use a Docker image with FFmpeg pre-installed (e.g. `jrottenberg/ffmpeg` as base).
