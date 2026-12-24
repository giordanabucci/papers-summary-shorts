# Changelog

All notable changes to **Papers Summary Shorts** are documented in this file.
Each release also has a dedicated architectural document under `docs/`.

---

## [v5.1.0] — Continuous Orchestrator, Video Buffer, Retry & macOS Scheduler

Detailed doc: [docs/v5.1.0.md](docs/v5.1.0.md)

### Added
- **Pipeline Scale Config (`config/pipeline.json`)**: Centralized configuration for `daily_target` (1/day → 3/day), `buffer_target`, `max_retries_per_slot`, `track_rotation`, and `schedule_hours`.
- **Resilient Buffer Orchestrator (`src/orchestrator.py`)**: Maintains ready-to-publish videos in `output/ready_queue/`, verifies external drive mount, and retries with automatic candidate fallback on failure.
- **CLI Commands (`main.py`)**: Added `--buffer-status`, `--fill-buffer`, `--max-videos`, and `--dry-run`.
- **macOS `launchd` Scheduler (`scripts/`)**: Added `scripts/run_scheduled.sh` and `scripts/com.papersshorts.runner.plist` template with logging to `logs/scheduler.log`.
- **Unit Tests**: Added `tests/test_orchestrator.py` covering buffer skip, flaky candidate retry, max retries, and mount verification.

---

## [v5.0.0] — Multi-Track AI/ML Curation & SQLite Deduplication

Detailed doc: [docs/v5.0.0.md](docs/v5.0.0.md)

### Added
- **Lightweight SQLite History & Deduplication (`src/history_db.py`)**: Stores canonical arXiv IDs (version-agnostic) and normalized titles in `data/papers_history.db` so no paper is ever repeated; automatically rotates curation tracks.
- **3-Track AI/ML Curator (`src/curator.py`)**:
  - `daily_hot`: Top daily AI/ML papers via Hugging Face Daily Papers API (with arXiv fallback).
  - `recent_5y`: High-velocity AI/ML papers from the last 5 years via OpenAlex API (`citations_per_year`).
  - `classic_impact`: High-impact foundational AI/ML papers via OpenAlex composite `impact_score`.
- **Flexible Paper Inputs (`src/fetch_paper.py`, `main.py`)**: Added `--track`, `--arxiv <id/url>`, `--pdf <path>`, and `--history` CLI options.
- **Unit Tests**: Added `tests/test_curation_and_history.py` covering deduplication, track rotation, impact scoring, candidate skipping, and local PDF ingestion.

---

## [v4.0.0] — Two-Layer Scientific Fact-Checking & Auto-Correction

Detailed doc: [docs/v4.0.0.md](docs/v4.0.0.md)

### Added
- **Two-Layer Fact-Checking (`src/fact_check.py`)**:
  - **Layer 1 (Deterministic)**: Extracts percentages, ratios, multipliers, and decimals from narration and overlays and verifies them against page-indexed PDF text.
  - **Layer 2 (LLM Auditor + Auto-Fix)**: Audits every scene at `temperature=0.1`, collects verbatim evidence quotes + page numbers, and automatically corrects exaggerated/inaccurate scenes.
- **Audit Report Export**: Saves `output/<arxiv_id>_<slug>_factcheck.md` alongside the video, thumbnail, and post metadata.
- **CLI Controls**: Added `--step verify`, `--skip-factcheck`, and `--strict-factcheck` flags in `main.py`.
- **Unit Tests**: Added `tests/test_fact_check.py` covering numeric extraction, grounding, auto-fix application, and Markdown export.

---

## [v3.1.0] — Visual Finishing Touches (Count-Up Stats, Section Tags & Outro Card)

Detailed doc: [docs/v3.1.0.md](docs/v3.1.0.md)

### Added
- **Count-Up Animation on `stat_callout`**: Smoothly animates numeric metrics (`0 -> target` in `0.48s`) on entry.
- **Narrative Section Pill Tags**: Displays contextual stage labels (`PROBLEM`, `THE GAP`, `METHOD`, `RESULTS`, `LIMITATION`) on figure, stat, and concept cards.
- **Automatic Outro Card**: Renders a *Tech Dark Mode* closing card on the final `takeaway` scene with the closing reflection and arXiv link CTA.

---

## [v3.0.0] — Visual Upgrade, Tech Dark Design System & Fast Render

Detailed doc: [docs/v3.0.0.md](docs/v3.0.0.md)

### Added
- **Centralized Design System (`src/theme.py`)**: Unified Tech Dark Mode palette, font stacks, and YouTube Shorts safe-zone layout constants.
- **Progressive Bullet Reveals**: `concept_card` overlays now reveal bullets one by one across the scene, highlighting the active point in white/gold.
- **Vector Figure Extraction (`src/fetch_paper.py`)**: Detects `Figure N:` captions via PyMuPDF and crops vector TikZ/Matplotlib diagrams at 220 DPI.
- **Automatic Vertical Shorts Thumbnail**: Generates `output/<arxiv_id>_<slug>_thumb.png` (`1080×1920`) ready for YouTube Shorts cover art.

### Changed
- **~2.5× Faster Video Rendering**: Replaced full-screen RGBA gradient overlay with compact top/bottom strips and moved page crossfades into a single-pass NumPy background track with page caching.

---

## [v2.1.0] — Polish, Concept Cards, Studio Audio & CI (PR #1)

Detailed doc: [docs/v2.1.0.md](docs/v2.1.0.md)

### Added
- **Concept Cards (`concept_card`)**: Structured dark cards with a title and 2–3 bullet points for explanatory scenes without figures.
- **Studio Audio Post-Processing (`src/audio_post.py`)**: Voice EQ (`highpass=80Hz`), gentle compression, YouTube-standard loudness normalization (`-14 LUFS`), subtle ambient background music (`-24 dB`, supports `assets/bgm.mp3` or procedural ambient pad), and soft card-entry SFX.
- **Top & Bottom Dark Gradients**: Smooth edge gradients improving contrast for both the header and dynamic subtitles over scrolling PDF pages.
- **Top Progress Bar**: Thin cyan progress indicator spanning the full video duration.
- **Crossfades Between Pages**: `0.25s` crossfade transitions between consecutive scrolling paper scenes.
- **Publishing-Ready Outputs**: Named outputs `output/<arxiv_id>_<slug>.mp4` plus `output/<arxiv_id>_<slug>_post.txt` with YouTube title, description, authors, arXiv URL, and hashtags.
- **Automated Testing & CI**: Offline `pytest` unit test suite (`tests/`), `pytest.ini`, and GitHub Actions CI workflow (`.github/workflows/ci.yml`).

### Changed
- **Faster Pacing**: Increased default Kokoro-82M speaking speed from `1.0x` to `1.22x`, tuned inter-scene pauses to `0.125s` (preserving natural breath between sentences), and expanded storyboard target to 9–12 scenes (310–380 words) with an energetic, conversational tone.
- **Faithful Paper Header**: Replaced category badge and LLM summary title with `arXiv • <year>` and the original paper title.
- **Safer arXiv Fetching**: Reduced `arxiv.Client` page size to `5` with retry backoff and moved workspace cleanup to happen *after* successful PDF download.

---

## [v2.0.0] — Local Kokoro-82M TTS, Multimodal Storyboard & Dynamic Subtitles

Detailed doc: [docs/v2.0.0.md](docs/v2.0.0.md)

### Added
- **Local Kokoro-82M TTS (`src/tts_kokoro.py`)**: Natural English narration running locally on Apple Silicon GPU via `mlx-audio` (`mlx-community/Kokoro-82M-bf16`), synthesized scene-by-scene for exact audio-visual sync, with Hugging Face cache stored on the external drive (`.cache/huggingface`).
- **Multimodal Storyboarding (`src/generate_script.py`)**: Sends paper text + figure thumbnails to Gemini 2.5 Flash to generate structured `workspace/storyboard.json` (~1m30s–2m30s) pairing each scene with background pages, figures, stat callouts, and emphasis phrases.
- **Scrolling Paper Background (`src/build_video.py`)**: Renders PDF pages (`workspace/pages/`) and animates smooth alternating camera pans behind rounded figure cards and bold metric callouts.
- **Word-Level Dynamic Subtitles (`src/subtitles.py`)**: Uses `mlx-whisper` with `word_timestamps=True`, grouping 2–4 words with active-word cyan highlight and enlarged gold pop-in emphasis for metrics and key phrases.

---

## [v1.0.0] — Initial Working MVP

Detailed doc: [docs/v1.0.0.md](docs/v1.0.0.md)

### Added
- Basic 3-step pipeline (`fetch_paper.py`, `generate_script.py`, `build_video.py`, `main.py`).
- arXiv PDF download (`requests` + `pymupdf`) and raster figure extraction with page-render fallback.
- Single-block narration script generation (~45–55s) with Gemini 2.5 Flash.
- macOS native `say -v Samantha` TTS, `mlx-whisper` segment-level transcription, static figure slideshow, and Pillow subtitle rendering exported via `h264_videotoolbox`.
