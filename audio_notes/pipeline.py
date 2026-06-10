"""End-to-end processing pipeline.

audio file  ──►  WAV conversion  ──►  transcription  ──►  note generation
                                                        └──►  output files

All processing is local.  The pipeline exposes two public functions:
  • process_file()  — process a single audio/video file
  • process_batch() — process every supported file in a folder
"""
from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .audio_handler import SUPPORTED_FORMATS, convert_to_wav, validate_input
from .config_loader import AppConfig
from .note_generator import StructuredNotes, generate_notes
from .output_writer import write_outputs
from .transcriber import TranscriptResult, transcribe


# ─── Single-file pipeline ─────────────────────────────────────────────────────

def process_file(
    input_path: Path,
    cfg: AppConfig,
    language_override: Optional[str] = None,
    output_dir_override: Optional[Path] = None,
    progress_callback: Optional[Callable[..., None]] = None,
) -> Dict[str, Any]:
    """
    Run the full pipeline on a single audio/video file.

    Parameters
    ----------
    input_path:
        Path to the source audio/video file.
    cfg:
        Loaded AppConfig (from config_loader.load_config).
    language_override:
        ISO-639-1 language code to force (overrides config).  None = auto-detect.
    output_dir_override:
        Write output files here instead of cfg.output.output_dir.
    progress_callback:
        Optional callable for progress reporting.  Called as::

            callback(stage="converting"|"transcribing"|"notes"|"done",
                     message="human-readable status",
                     progress=0.0..1.0,   # optional
                     **extra_kwargs)

    Returns
    -------
    dict with keys:
        ``input``      – Path to the source file
        ``outputs``    – dict[format → Path] of written files
        ``transcript`` – TranscriptResult
        ``notes``      – StructuredNotes
        ``error``      – None (or an exception string if called from process_batch)
    """
    validate_input(input_path)

    output_dir = output_dir_override or Path(cfg.output.output_dir)

    def _cb(**kwargs: Any) -> None:
        if progress_callback:
            progress_callback(**kwargs)

    # ── Step 1: convert to normalised mono WAV ────────────────────────────────
    _cb(stage="converting", message=f"Converting {input_path.name} to WAV…")

    # Use a TemporaryDirectory so the WAV is cleaned up automatically on exit
    with tempfile.TemporaryDirectory() as tmp_dir:
        wav_path = Path(tmp_dir) / f"{input_path.stem}.wav"
        convert_to_wav(input_path, wav_path)

        # ── Step 2: transcribe ────────────────────────────────────────────────
        _cb(stage="transcribing", message="Transcribing audio…")

        def _transcription_progress(current_sec: float, total_sec: Optional[float]) -> None:
            if progress_callback and total_sec and total_sec > 0:
                pct = min(current_sec / total_sec, 1.0)
                progress_callback(
                    stage="transcribing",
                    message=f"Transcribing… {pct:.0%}",
                    progress=pct,
                )

        transcript: TranscriptResult = transcribe(
            wav_path,
            cfg.transcription,
            language=language_override,
            progress_callback=_transcription_progress,
        )

    # WAV temp file is deleted here — only transcript text is retained in memory

    # ── Step 3: generate notes ────────────────────────────────────────────────
    _cb(stage="notes", message="Generating notes…")
    notes: StructuredNotes = generate_notes(transcript, input_path, cfg.note_generation)

    # ── Step 4: write output files ────────────────────────────────────────────
    _cb(stage="writing", message="Writing output files…")
    written = write_outputs(
        transcript,
        notes,
        output_dir,
        input_path.stem,
        cfg.output.formats,
    )

    _cb(stage="done", message="Done.")

    return {
        "input": input_path,
        "outputs": written,
        "transcript": transcript,
        "notes": notes,
        "error": None,
    }


# ─── Batch pipeline ───────────────────────────────────────────────────────────

def collect_audio_files(folder: Path) -> List[Path]:
    """Return a sorted list of all supported audio/video files under *folder*."""
    found: List[Path] = []
    for ext in SUPPORTED_FORMATS:
        found.extend(folder.rglob(f"*{ext}"))
        found.extend(folder.rglob(f"*{ext.upper()}"))
    return sorted(set(found))


def process_batch(
    input_folder: Path,
    cfg: AppConfig,
    language_override: Optional[str] = None,
    output_dir_override: Optional[Path] = None,
    progress_callback: Optional[Callable[..., None]] = None,
) -> List[Dict[str, Any]]:
    """
    Process every supported audio file found (recursively) in *input_folder*.

    Files that fail are captured with ``error`` set to the exception message so
    that the rest of the batch can continue.

    Returns
    -------
    List of result dicts, one per file found (same structure as process_file).
    """
    files = collect_audio_files(input_folder)

    if not files:
        raise ValueError(
            f"No supported audio files found in: {input_folder}\n"
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )

    results: List[Dict[str, Any]] = []

    for idx, file_path in enumerate(files):
        if progress_callback:
            progress_callback(
                stage="batch",
                message=f"[{idx + 1}/{len(files)}] {file_path.name}",
                file_index=idx,
                total_files=len(files),
            )

        try:
            result = process_file(
                file_path,
                cfg,
                language_override=language_override,
                output_dir_override=output_dir_override,
                progress_callback=progress_callback,
            )
        except Exception as exc:  # noqa: BLE001
            result = {
                "input": file_path,
                "outputs": {},
                "transcript": None,
                "notes": None,
                "error": str(exc),
            }

        results.append(result)

    return results
