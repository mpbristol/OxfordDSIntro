"""Speech-to-text using faster-whisper loaded from a local model directory.

faster-whisper is chosen over openai-whisper because:
  • It uses CTranslate2 for 2–4× faster CPU inference.
  • It supports int8 quantisation, which halves memory usage with negligible
    quality loss on CPU — ideal for laptop use.
  • Its built-in Silero VAD filter skips silence reliably without a separate
    VAD installation step.
  • Local model directories are first-class: you can pass a path directly
    and set local_files_only=True to guarantee zero network calls at runtime.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, List, Optional

from .config_loader import TranscriptionConfig


# ─── Data classes ─────────────────────────────────────────────────────────────

@dataclass
class TranscriptSegment:
    """One timestamped chunk returned by faster-whisper."""
    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0


@dataclass
class TranscriptResult:
    """Full result of a transcription run."""
    segments: List[TranscriptSegment] = field(default_factory=list)
    language: str = "unknown"
    language_probability: float = 0.0
    duration: float = 0.0
    processing_time: float = 0.0

    # ── Derived properties ────────────────────────────────────────────────────

    @property
    def full_text(self) -> str:
        return " ".join(seg.text.strip() for seg in self.segments)

    def is_empty(self) -> bool:
        return not self.segments or not self.full_text.strip()

    def is_poor_quality(self) -> bool:
        """
        Heuristic quality flag.
        Returns True when the transcript looks unreliable — high no-speech
        probability or very negative average log-probability across segments.
        """
        if not self.segments:
            return True
        n = len(self.segments)
        avg_logprob = sum(s.avg_logprob for s in self.segments) / n
        high_no_speech_ratio = sum(
            1 for s in self.segments if s.no_speech_prob > 0.7
        ) / n
        return avg_logprob < -1.5 or high_no_speech_ratio > 0.5


# ─── Model resolution ─────────────────────────────────────────────────────────

def _resolve_model_path(cfg: TranscriptionConfig) -> Path:
    """
    Return the local CTranslate2 model directory.  Raises FileNotFoundError
    with actionable guidance when the directory is absent.
    """
    model_dir = Path(cfg.model_path)

    if not model_dir.exists():
        raise FileNotFoundError(
            f"\n\n[ERROR] Whisper model not found at: {model_dir.resolve()}\n\n"
            f"To download the '{cfg.model_size}' model run (requires internet once):\n\n"
            f"    python main.py download-models --whisper {cfg.model_size}\n\n"
            f"The model will be saved to:\n"
            f"    {model_dir.resolve()}\n\n"
            f"After that the tool works entirely offline.\n"
            f"Alternatively, download manually from:\n"
            f"    https://huggingface.co/Systran/faster-whisper-{cfg.model_size}\n"
            f"and place the directory contents at the path above.\n"
        )

    # Sanity-check for a key file that must be present
    if not (model_dir / "model.bin").exists():
        raise FileNotFoundError(
            f"\n\n[ERROR] The directory {model_dir.resolve()} exists but does not\n"
            f"contain 'model.bin'.  The CTranslate2 model files may be incomplete.\n\n"
            f"Re-download with:\n"
            f"    python main.py download-models --whisper {cfg.model_size}\n"
        )

    return model_dir


# ─── Main transcription function ──────────────────────────────────────────────

def transcribe(
    wav_path: Path,
    cfg: TranscriptionConfig,
    language: Optional[str] = None,
    progress_callback: Optional[Callable[[float, Optional[float]], None]] = None,
) -> TranscriptResult:
    """
    Transcribe *wav_path* using a locally stored faster-whisper model.

    Parameters
    ----------
    wav_path:
        Path to a mono 16-kHz WAV file (output of audio_handler.convert_to_wav).
    cfg:
        Transcription configuration.
    language:
        ISO-639-1 language code to force (overrides cfg.language).
        Pass None to auto-detect.
    progress_callback:
        Optional callable(current_seconds, total_seconds) for progress reporting.

    Returns
    -------
    TranscriptResult
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError as exc:
        raise ImportError(
            "faster-whisper is not installed.  Run:\n"
            "    pip install faster-whisper"
        ) from exc

    model_dir = _resolve_model_path(cfg)
    effective_language = language or cfg.language

    t_start = time.perf_counter()

    # Load model from local directory — local_files_only=True prevents any
    # attempt to reach HuggingFace Hub at runtime.
    model = WhisperModel(
        str(model_dir),
        device=cfg.device,
        compute_type=cfg.compute_type,
        local_files_only=True,
    )

    # Build keyword arguments for transcribe()
    transcribe_kwargs: dict = {
        "beam_size": cfg.beam_size,
        "vad_filter": cfg.vad_filter,
        "word_timestamps": False,
    }

    if cfg.vad_filter:
        transcribe_kwargs["vad_parameters"] = {
            "threshold": cfg.vad_parameters.threshold,
            "min_speech_duration_ms": cfg.vad_parameters.min_speech_duration_ms,
            "min_silence_duration_ms": cfg.vad_parameters.min_silence_duration_ms,
        }

    if effective_language:
        transcribe_kwargs["language"] = effective_language

    segments_iter, info = model.transcribe(str(wav_path), **transcribe_kwargs)

    # Materialise the generator so we can report progress
    segments: List[TranscriptSegment] = []
    for seg in segments_iter:
        segments.append(
            TranscriptSegment(
                start=seg.start,
                end=seg.end,
                text=seg.text,
                avg_logprob=getattr(seg, "avg_logprob", 0.0),
                no_speech_prob=getattr(seg, "no_speech_prob", 0.0),
            )
        )
        if progress_callback:
            total = info.duration if info.duration else None
            progress_callback(seg.end, total)

    processing_time = time.perf_counter() - t_start

    return TranscriptResult(
        segments=segments,
        language=info.language or "unknown",
        language_probability=getattr(info, "language_probability", 0.0),
        duration=info.duration if info.duration else 0.0,
        processing_time=processing_time,
    )
