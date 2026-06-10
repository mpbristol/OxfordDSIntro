"""Audio file loading, format conversion, and duration utilities.

All conversion is done locally via ffmpeg (which must be installed on the OS).
No audio data is sent anywhere.
"""
from __future__ import annotations

import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

# ─── Constants ────────────────────────────────────────────────────────────────

SUPPORTED_FORMATS: frozenset[str] = frozenset(
    {".mp3", ".wav", ".m4a", ".mp4", ".mov", ".ogg", ".flac", ".webm"}
)
TARGET_SAMPLE_RATE = 16_000  # Whisper expects 16 kHz mono PCM


# ─── ffmpeg helpers ───────────────────────────────────────────────────────────

def _require_ffmpeg() -> str:
    """Return the path to the ffmpeg binary or raise a helpful RuntimeError."""
    path = shutil.which("ffmpeg")
    if path is None:
        raise RuntimeError(
            "\n[ERROR] ffmpeg is not installed or not on PATH.\n\n"
            "Install it with:\n"
            "  Windows : winget install Gyan.FFmpeg\n"
            "             OR download from https://ffmpeg.org/download.html\n"
            "  macOS   : brew install ffmpeg\n"
            "  Linux   : sudo apt install ffmpeg\n\n"
            "After installation, restart your terminal so PATH is updated."
        )
    return path


def _require_ffprobe() -> Optional[str]:
    """Return ffprobe path if available (not strictly required)."""
    return shutil.which("ffprobe")


# ─── Public API ───────────────────────────────────────────────────────────────

def validate_input(path: Path) -> None:
    """
    Raise a descriptive error if *path* is not a usable audio/video input.
    Folders are always accepted; file extension is validated for single files.
    """
    if not path.exists():
        raise FileNotFoundError(f"Input path does not exist: {path}")
    if path.is_file() and path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported file format: '{path.suffix}'\n"
            f"Supported formats: {', '.join(sorted(SUPPORTED_FORMATS))}"
        )


def get_audio_duration(file_path: Path) -> float:
    """Return audio duration in seconds.  Returns 0.0 on failure."""
    ffprobe = _require_ffprobe()
    if ffprobe is None:
        return 0.0

    result = subprocess.run(
        [
            ffprobe,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            str(file_path),
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    try:
        return float(result.stdout.strip())
    except (ValueError, AttributeError):
        return 0.0


def convert_to_wav(
    input_path: Path,
    output_path: Optional[Path] = None,
    sample_rate: int = TARGET_SAMPLE_RATE,
) -> Path:
    """
    Convert *input_path* to a normalised, mono, 16-kHz PCM WAV file.

    If *output_path* is None a temporary file is created; the caller is
    responsible for deleting it when done (or use a ``TemporaryDirectory``).

    Raises
    ------
    RuntimeError
        If ffmpeg is not installed or the conversion fails.
    """
    ffmpeg = _require_ffmpeg()

    if output_path is None:
        tmp = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
        output_path = Path(tmp.name)
        tmp.close()

    cmd = [
        ffmpeg,
        "-y",                        # overwrite output if it exists
        "-i", str(input_path),       # input file
        "-vn",                       # strip video tracks
        "-ac", "1",                  # downmix to mono
        "-ar", str(sample_rate),     # resample to target rate
        "-acodec", "pcm_s16le",      # 16-bit signed PCM
        "-af", "loudnorm",           # EBU R128 loudness normalisation
        str(output_path),
    ]

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)

    if result.returncode != 0:
        # Trim stderr to last 2 000 chars to keep messages readable
        raise RuntimeError(
            f"ffmpeg failed to convert '{input_path}'.\n\n"
            f"ffmpeg output (last 2000 chars):\n{result.stderr[-2000:]}"
        )

    return output_path


def load_audio_numpy(wav_path: Path) -> Tuple[np.ndarray, int]:
    """
    Load a WAV file as a float32 numpy array.

    Returns
    -------
    (audio_array, sample_rate)
    """
    try:
        import soundfile as sf
    except ImportError as exc:
        raise ImportError(
            "soundfile is not installed.  Run: pip install soundfile"
        ) from exc

    audio, sr = sf.read(str(wav_path), dtype="float32", always_2d=False)
    return audio, sr
