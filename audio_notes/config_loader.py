"""Configuration loading and Pydantic model validation."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from pydantic import BaseModel, Field


# ─── Sub-models ──────────────────────────────────────────────────────────────

class VADParameters(BaseModel):
    threshold: float = 0.5
    min_speech_duration_ms: int = 250
    min_silence_duration_ms: int = 2000


class TranscriptionConfig(BaseModel):
    model_size: str = "base"
    model_path: str = "./models/whisper/base"
    device: str = "cpu"
    compute_type: str = "int8"
    language: Optional[str] = None
    beam_size: int = 5
    vad_filter: bool = True
    vad_parameters: VADParameters = Field(default_factory=VADParameters)


class NoteGenerationConfig(BaseModel):
    llm_model_path: Optional[str] = None
    max_summary_length: int = 256
    extractive_num_sentences: int = 6


class OutputConfig(BaseModel):
    output_dir: str = "./output"
    formats: List[str] = Field(default_factory=lambda: ["txt", "md", "json"])


class AppConfig(BaseModel):
    transcription: TranscriptionConfig = Field(default_factory=TranscriptionConfig)
    note_generation: NoteGenerationConfig = Field(default_factory=NoteGenerationConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)


# ─── Loader ──────────────────────────────────────────────────────────────────

def load_config(config_path: Optional[str] = None) -> AppConfig:
    """
    Load config from a YAML file.  Falls back to built-in defaults if no file
    is found.  The optional *config_path* argument takes precedence; otherwise
    the function looks for ``config.yaml`` next to the current working directory
    and in ``~/.audio_notes/config.yaml``.
    """
    resolved: Optional[Path] = None

    if config_path:
        resolved = Path(config_path)
        if not resolved.exists():
            raise FileNotFoundError(f"Config file not found: {resolved}")
    else:
        candidates = [
            Path("config.yaml"),
            Path.home() / ".audio_notes" / "config.yaml",
        ]
        for candidate in candidates:
            if candidate.exists():
                resolved = candidate
                break

    if resolved is None:
        return AppConfig()

    with open(resolved, "r", encoding="utf-8") as fh:
        raw: Dict[str, Any] = yaml.safe_load(fh) or {}

    return AppConfig(**raw)
