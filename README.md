# Papers Summary Shorts 🎬📄

[![CI](https://github.com/giordanabucci/papers-summary-shorts/actions/workflows/ci.yml/badge.svg)](https://github.com/giordanabucci/papers-summary-shorts/actions/workflows/ci.yml)

An automated AI pipeline that transforms recent Computer Science papers from **arXiv** into high-retention vertical **YouTube Shorts** (`1080×1920`, ~2m–2m30s), running local speech synthesis and word-level transcription on **Apple Silicon (MLX)**.

---

## Key Features

- **Multimodal Storyboarding (Gemini 2.5 Flash)**: Reads the paper text *and* inspects extracted figure thumbnails to write a structured scene-by-scene JSON storyboard (`workspace/storyboard.json`) with synchronized visuals and emphasis cues.
- **100% Local Natural Voice (Kokoro-82M via MLX)**: Synthesizes each scene separately on Apple Silicon GPU (`mlx-audio`, `mlx-community/Kokoro-82M-bf16`) for exact millisecond-level speech-to-visual synchronization. All model weights cache locally in `.cache/huggingface` (ideal for external drives).
- **Layered Visual Composition**:
  - **Scrolling Paper Background**: Real PDF pages slowly panning in the background with smooth crossfades and dark top/bottom gradients for legibility.
  - **Synchronized Animated Overlays**: Extracted figures, quantitative stat callouts (`+67.5%`), and structured concept cards pop in precisely when referenced in the narration.
  - **Dynamic Word-Level Subtitles**: Transcribed with `mlx-whisper` (`word_timestamps=True`), highlighting the active word in cyan and enlarging high-impact metrics/phrases in gold with a subtle pop effect.
- **Studio Audio Post-Processing**: Automatic voice EQ/compression/loudness normalization (`-14 LUFS`), subtle ambient background music (`-24 dB`), and soft card-entry SFX.
- **Ready-to-Publish Outputs**: Exports `output/<arxiv_id>_<slug>.mp4` alongside `output/<arxiv_id>_<slug>_post.txt` with YouTube title, description, arXiv link, and hashtags.

---

## Architecture

```mermaid
flowchart LR
    A["1. fetch_paper.py"] -->|"PDF + Pages PNG + Figures + Manifest"| B["2. generate_script.py"]
    B -->|"Gemini 2.5 Flash (Multimodal) -> storyboard.json"| C["3. build_video.py"]
    C --> D["tts_kokoro.py (MLX)"]
    D --> E["subtitles.py (mlx-whisper)"]
    D --> F["audio_post.py (-14 LUFS + BGM + SFX)"]
    E --> G["Layered 1080x1920 Compositor"]
    F --> G
    G --> H["output/<id>_<slug>.mp4 + _post.txt"]
```

---

## Quickstart (macOS Apple Silicon)

### 1. Prerequisites
```bash
brew install ffmpeg espeak-ng
```

### 2. Virtual Environment & Dependencies
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Configure Environment
```bash
cp .env.example .env
# Edit .env and set your GEMINI_API_KEY
```

### 4. Run the Pipeline
```bash
# Full pipeline (pauses after storyboard generation for optional review)
python main.py

# Hands-free run with custom voice & speed
python main.py --no-pause --voice am_michael --speed 1.22

# Run individual stages
python main.py --step fetch --query "cat:cs.LG OR cat:cs.AI"
python main.py --step script
python main.py --step video --bgm auto
```

---

## CLI Options

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--step` | `all` | Stage to run: `all`, `fetch`, `script`, `verify`, or `video` |
| `--track` | `auto` | AI/ML curation track: `auto`, `daily_hot`, `recent_5y`, or `classic_impact` |
| `--arxiv` | `None` | Specific arXiv ID or URL (overrides `--track`) |
| `--pdf` | `None` | Local PDF file path (overrides `--track`) |
| `--history` | `false` | Print recorded papers from SQLite history and exit |
| `--buffer-status` | `false` | Print ready video buffer count, SQLite stats, and next track |
| `--fill-buffer` | `false` | Refill `output/ready_queue/` up to `buffer_target` with auto-retry |
| `--dry-run` | `false` | Preview `--fill-buffer` candidate selection without rendering |
| `--skip-factcheck` | `false` | Skip automatic fact-checking during `--step all` |
| `--strict-factcheck` | `false` | Abort if unverified numeric claims remain after auto-correction |
| `--query` | `cat:cs.LG OR cat:cs.AI` | arXiv search query |
| `--voice` | `am_michael` | Kokoro-82M voice ID (e.g., `am_michael`, `am_fenrir`, `af_heart`) |
| `--speed` | `1.22` | Narration speaking speed |
| `--bgm` | `auto` | Background music: `auto` (`assets/bgm.mp3` or generated ambient pad), path to audio file, or `none` |
| `--no-sfx` | `false` | Disable subtle card-entry sound effects |
| `--no-pause` | `false` | Skip manual storyboard review pause |
| `--keep-workspace` | `false` | Preserve intermediate files in `workspace/` |

---

## Running Tests

```bash
pytest -v
```

---

## Version History & Documentation

See [CHANGELOG.md](CHANGELOG.md) for a summary, or explore each release's architecture and evolution:

- [v1.0.0 — Initial Working MVP](docs/v1.0.0.md)
- [v2.0.0 — Local Kokoro-82M TTS, Multimodal Storyboard & Dynamic Subtitles](docs/v2.0.0.md)
- [v2.1.0 — Production Polish, Concept Cards, Studio Audio & CI](docs/v2.1.0.md)
- [v3.0.0 — Visual Upgrade, Tech Dark Design System & Fast Render](docs/v3.0.0.md)
- [v3.1.0 — Visual Finishing Touches (Count-Up Stats, Section Tags & Outro Card)](docs/v3.1.0.md)
- [v4.0.0 — Two-Layer Scientific Fact-Checking & Auto-Correction](docs/v4.0.0.md)
- [v5.0.0 — Multi-Track AI/ML Curation & SQLite Deduplication](docs/v5.0.0.md)
- [v5.1.0 — Continuous Orchestrator, Video Buffer, Retry & macOS Scheduler](docs/v5.1.0.md)

---

## Project Structure

```text
├── main.py                    # CLI entrypoint
├── requirements.txt           # Python dependencies
├── src/
│   ├── theme.py               # Centralized Tech Dark Mode palette, fonts & safe zones
│   ├── history_db.py          # Lightweight SQLite history & strict deduplication
│   ├── curator.py             # 3-track AI/ML curator (daily_hot, recent_5y, classic_impact)
│   ├── fetch_paper.py         # arXiv/local PDF downloader, page renderer & figure cropper
│   ├── generate_script.py     # Multimodal Gemini storyboard generator
│   ├── fact_check.py          # Two-layer numeric grounding + LLM auditor & auto-fixer
│   ├── tts_kokoro.py          # Local Kokoro-82M (MLX) scene-by-scene synthesizer
│   ├── audio_post.py          # Studio voice EQ/loudnorm, ambient BGM & card SFX mixer
│   ├── subtitles.py           # Word-level mlx-whisper & emphasis subtitle renderer
│   └── build_video.py         # Layered 1080x1920 compositor & VideoToolbox exporter
└── tests/                     # Fast offline unit tests (CI-enabled)
```
