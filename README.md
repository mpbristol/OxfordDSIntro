# audio-notes

Convert audio and video recordings into structured text notes — **100 % locally**, with no cloud APIs, no telemetry, and no internet connection required at runtime.

---

## Features

| Capability | Details |
|---|---|
| **Formats accepted** | `.mp3`, `.wav`, `.m4a`, `.mp4`, `.mov` |
| **Output formats** | `.txt` (raw transcript), `.md` (structured notes), `.json` (machine-readable) |
| **Transcription** | `faster-whisper` (CTranslate2 — fast CPU inference, optional GPU) |
| **Voice activity detection** | Silero VAD built into faster-whisper (trims silence, reduces hallucination) |
| **Note generation** | Extractive (sumy + yake, no model needed) **or** local LLM (optional) |
| **Batch mode** | Process an entire folder recursively |
| **Desktop GUI** | Lightweight tkinter UI (ships with Python) |
| **Privacy** | No outbound network calls at runtime; all models loaded from local disk |

---

## Requirements

### System dependencies

| Dependency | Install |
|---|---|
| **Python 3.10+** | [python.org](https://www.python.org/downloads/) |
| **ffmpeg** | Windows: `winget install Gyan.FFmpeg` · macOS: `brew install ffmpeg` · Linux: `sudo apt install ffmpeg` |

### Python packages (CPU — default)

```bash
pip install -r requirements.txt
```

### Python packages (NVIDIA GPU — optional)

```bash
pip install -r requirements-gpu.txt
```

---

## First-time setup: download models

You need an internet connection **once** to download the Whisper model.  After that the tool works entirely offline.

```bash
# Download the default "base" model (~145 MB)
python main.py download-models

# Download a larger model for better quality (~485 MB)
python main.py download-models --whisper small

# Also download a local summarisation model (optional, ~1.6 GB)
python main.py download-models --whisper base --summariser facebook/bart-large-cnn
```

Models are saved under `./models/`:

```
models/
  whisper/
    base/          ← CTranslate2 model files
      model.bin
      config.json
      ...
  summarizer/      ← only if --summariser was used
    facebook_bart-large-cnn/
      ...
```

---

## Usage

### Transcribe a single file

```bash
python main.py transcribe meeting.mp3
```

### Transcribe a folder (batch mode)

```bash
python main.py transcribe ./recordings
```

### Common options

```bash
# Force English (skip auto-detection)
python main.py transcribe meeting.mp3 --language en

# Use a larger model for better quality
python main.py transcribe meeting.mp3 --model-size small

# Use GPU (requires CUDA + requirements-gpu.txt)
python main.py transcribe meeting.mp3 --device cuda

# Write output to a specific folder
python main.py transcribe meeting.mp3 --output-dir ./notes

# Use a custom config file
python main.py transcribe meeting.mp3 --config ./my-config.yaml
```

### Launch the desktop GUI

```bash
python main.py ui
```

### Full CLI reference

```
python main.py --help
python main.py transcribe --help
python main.py download-models --help
```

---

## Output files

For each input file `meeting.mp3`, three files are written to `./output/`:

| File | Contents |
|---|---|
| `meeting.txt` | Timestamped raw transcript — `[MM:SS → MM:SS]  segment text` |
| `meeting.md` | Structured notes: summary, decisions, action items, risks, questions, highlights |
| `meeting.json` | Full machine-readable result (metadata, notes, all transcript segments) |

### Markdown note structure

```
# <Title>

## Metadata
## Executive Summary
## Key Discussion Points
## Decisions
## Action Items
## Risks / Issues
## Open Questions
## Important Quoted Lines
## Timestamped Highlights
## Full Transcript
```

> **Note:** The tool never invents decisions or action items.  If a section
> yields no matches in the transcript, it says so explicitly rather than
> fabricating content.

---

## Configuration

Edit `config.yaml` to change defaults without passing CLI flags every time.

```yaml
transcription:
  model_size: "base"          # tiny | base | small | medium | large-v2 | large-v3
  model_path: "./models/whisper/base"
  device: "cpu"               # cpu | cuda
  compute_type: "int8"        # int8 (cpu) | float16 (cuda)
  language: null              # null = auto-detect, or e.g. "en"
  beam_size: 5
  vad_filter: true

note_generation:
  llm_model_path: null        # path to local HuggingFace summariser, or null
  extractive_num_sentences: 6

output:
  output_dir: "./output"
  formats: [txt, md, json]
```

---

## Optional: local LLM summarisation

By default, the note generator uses extractive summarisation (no model required).
For higher-quality executive summaries you can configure a local HuggingFace model:

1. Download a model:
   ```bash
   python main.py download-models --summariser facebook/bart-large-cnn
   ```
2. Set the path in `config.yaml`:
   ```yaml
   note_generation:
     llm_model_path: "./models/summarizer/facebook_bart-large-cnn"
   ```

The `transformers` package must also be installed:
```bash
pip install transformers
```

---

## Supported Whisper model sizes

| Size | Disk | RAM (approx) | Speed (CPU) | Quality |
|---|---|---|---|---|
| `tiny` | 75 MB | ~1 GB | Fastest | Basic |
| `base` | 145 MB | ~1 GB | Fast | Good |
| `small` | 485 MB | ~2 GB | Moderate | Better |
| `medium` | 1.5 GB | ~5 GB | Slow | Very good |
| `large-v2` | 3.1 GB | ~10 GB | Slowest | Best |
| `large-v3` | 3.1 GB | ~10 GB | Slowest | Best |

**Recommendation:** start with `base` for quick results; use `small` or `medium`
for important recordings where quality matters.

---

## Project structure

```
.
├── main.py                  # CLI entry point (typer)
├── config.yaml              # Default configuration
├── requirements.txt         # CPU dependencies
├── requirements-gpu.txt     # NVIDIA GPU dependencies
├── audio_notes/
│   ├── __init__.py
│   ├── audio_handler.py     # ffmpeg conversion, duration utilities
│   ├── config_loader.py     # Pydantic config model + YAML loader
│   ├── pipeline.py          # Orchestration: file and batch processing
│   ├── transcriber.py       # faster-whisper inference
│   ├── note_generator.py    # Extractive + LLM note generation
│   ├── output_writer.py     # .txt / .md / .json writers
│   └── ui.py                # tkinter desktop GUI
├── scripts/
│   └── download_models.py   # One-time model download helper
└── models/                  # Created by download-models command
    └── whisper/
        └── base/            # CTranslate2 model files
```

---

## Troubleshooting

### `ffmpeg is not installed or not on PATH`
Install ffmpeg and restart your terminal.  See the system requirements table above.

### `Whisper model not found at: ./models/whisper/base`
Run `python main.py download-models` to download the model.

### The transcript looks garbled / wrong language
Pass `--language en` (or the correct ISO-639-1 code) to force the language.

### Very slow on CPU
Use `--model-size tiny` for speed.  For large files, a GPU reduces time significantly.

### `tkinter` not available
On Linux: `sudo apt install python3-tk`.  On Windows/macOS it ships with the official Python installer.

---

## Privacy

- No audio, transcripts, or metadata are sent anywhere.
- All ML inference runs on your local machine.
- No telemetry, crash reporting, or analytics of any kind.
- The only outbound connection ever made is the one-time model download via `download-models`.
