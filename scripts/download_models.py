"""Model download helper.

Run ONCE with an internet connection.  After this the tool works entirely
offline.

Usage (via main.py):
    python main.py download-models
    python main.py download-models --whisper small
    python main.py download-models --whisper base --summariser facebook/bart-large-cnn

This script downloads:
  1. A faster-whisper CTranslate2 model from Hugging Face.
  2. (Optional) A HuggingFace summarisation model for abstractive summaries.

All files are stored locally.  Nothing is sent to any telemetry service.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

# ─── HuggingFace model IDs ────────────────────────────────────────────────────

# Maps whisper model size → official Systran CTranslate2 repo on HuggingFace
WHISPER_HF_REPOS: dict[str, str] = {
    "tiny":     "Systran/faster-whisper-tiny",
    "base":     "Systran/faster-whisper-base",
    "small":    "Systran/faster-whisper-small",
    "medium":   "Systran/faster-whisper-medium",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
}

# Approximate download sizes (MiB) — shown to the user before download starts
WHISPER_SIZES_MIB: dict[str, int] = {
    "tiny": 75,
    "base": 145,
    "small": 485,
    "medium": 1530,
    "large-v2": 3100,
    "large-v3": 3100,
}


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _require_huggingface_hub() -> None:
    try:
        import huggingface_hub  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "huggingface_hub is not installed.  Install it with:\n"
            "    pip install huggingface-hub\n"
            "This is only needed for the one-time model download."
        ) from exc


def _confirm_download(model_name: str, size_mib: int, console: object) -> bool:
    """Ask the user to confirm before downloading.  Returns True to proceed."""
    try:
        from rich.console import Console as RichConsole
        if isinstance(console, RichConsole):
            console.print(  # type: ignore[union-attr]
                f"\n[yellow]About to download:[/yellow] {model_name} "
                f"(~{size_mib} MiB)"
            )
    except Exception:
        print(f"\nAbout to download: {model_name} (~{size_mib} MiB)")

    answer = input("Continue? [Y/n]: ").strip().lower()
    return answer in ("", "y", "yes")


def _hf_snapshot_download(repo_id: str, local_dir: Path, console: object) -> None:
    """
    Download all files from a HuggingFace repo to *local_dir*.
    Uses huggingface_hub.snapshot_download which handles resuming.
    """
    _require_huggingface_hub()
    from huggingface_hub import snapshot_download

    _print(console, f"  Downloading [bold]{repo_id}[/bold] → {local_dir}")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        # Ignore large files that are not needed for CTranslate2 inference
        ignore_patterns=["*.msgpack", "*.h5", "flax_*", "tf_*", "rust_*"],
    )

    _print(console, f"  [green]✓[/green] Saved to {local_dir}")


def _hf_model_download(repo_id: str, local_dir: Path, console: object) -> None:
    """
    Download a full HuggingFace model (for transformers pipeline use).
    """
    _require_huggingface_hub()
    from huggingface_hub import snapshot_download

    _print(console, f"  Downloading summariser [bold]{repo_id}[/bold] → {local_dir}")

    snapshot_download(
        repo_id=repo_id,
        local_dir=str(local_dir),
        local_dir_use_symlinks=False,
        ignore_patterns=["*.msgpack", "*.h5", "flax_*", "tf_*", "rust_model.ot"],
    )

    _print(console, f"  [green]✓[/green] Saved to {local_dir}")


def _print(console: object, msg: str) -> None:
    """Print via rich console if available, else plain print."""
    try:
        console.print(msg)  # type: ignore[union-attr]
    except Exception:
        # Strip basic rich markup for plain output
        import re
        plain = re.sub(r"\[/?[^\]]+\]", "", msg)
        print(plain)


# ─── Public entry point ───────────────────────────────────────────────────────

def download_all(
    whisper_size: str,
    models_dir: Path,
    summariser_id: Optional[str],
    console: object,
) -> None:
    """
    Download all requested models to *models_dir*.

    Parameters
    ----------
    whisper_size:
        Whisper model size string (e.g. "base", "small").
    models_dir:
        Root directory where models are stored.
        Whisper models go to: models_dir/whisper/<size>/
        Summariser models go to: models_dir/summarizer/<model_name>/
    summariser_id:
        HuggingFace model ID for an optional summariser
        (e.g. "facebook/bart-large-cnn").  Pass None to skip.
    console:
        A rich.console.Console instance (or any object with a .print method).
    """
    models_dir = models_dir.resolve()

    _print(console, "\n[bold cyan]audio-notes  ·  Model Downloader[/bold cyan]")
    _print(console, "=" * 55)
    _print(console, "Internet access is required for this step only.")
    _print(console, "After download, the tool works 100 % offline.\n")

    # ── 1. Whisper model ──────────────────────────────────────────────────────
    if whisper_size not in WHISPER_HF_REPOS:
        valid = ", ".join(WHISPER_HF_REPOS.keys())
        raise ValueError(
            f"Unknown Whisper model size: '{whisper_size}'\n"
            f"Valid options: {valid}"
        )

    repo_id = WHISPER_HF_REPOS[whisper_size]
    whisper_dir = models_dir / "whisper" / whisper_size

    if (whisper_dir / "model.bin").exists():
        _print(console, f"[green]✓ Whisper '{whisper_size}' already present at {whisper_dir}[/green]")
    else:
        size_mib = WHISPER_SIZES_MIB.get(whisper_size, 0)
        if not _confirm_download(repo_id, size_mib, console):
            _print(console, "[yellow]Skipped Whisper download.[/yellow]")
        else:
            whisper_dir.mkdir(parents=True, exist_ok=True)
            try:
                _hf_snapshot_download(repo_id, whisper_dir, console)
            except Exception as exc:
                _print(console, f"[red]ERROR downloading Whisper model:[/red] {exc}")
                _print(
                    console,
                    "\nAlternatively, download manually from:\n"
                    f"  https://huggingface.co/{repo_id}\n"
                    f"and place the files in:\n  {whisper_dir}",
                )
                sys.exit(1)

    # ── 2. Optional summariser model ──────────────────────────────────────────
    if summariser_id:
        model_name = summariser_id.replace("/", "_")
        summariser_dir = models_dir / "summarizer" / model_name

        if (summariser_dir / "config.json").exists():
            _print(
                console,
                f"[green]✓ Summariser '{summariser_id}' already present at "
                f"{summariser_dir}[/green]",
            )
        else:
            if not _confirm_download(summariser_id, 0, console):
                _print(console, "[yellow]Skipped summariser download.[/yellow]")
            else:
                summariser_dir.mkdir(parents=True, exist_ok=True)
                try:
                    _hf_model_download(summariser_id, summariser_dir, console)
                    _print(
                        console,
                        f"\n[bold]Add this to config.yaml:[/bold]\n"
                        f"  note_generation:\n"
                        f"    llm_model_path: \"{summariser_dir}\"\n",
                    )
                except Exception as exc:
                    _print(
                        console,
                        f"[red]ERROR downloading summariser model:[/red] {exc}",
                    )
                    sys.exit(1)

    # ── Summary ───────────────────────────────────────────────────────────────
    _print(console, "\n[bold green]All downloads complete.[/bold green]")
    _print(console, "\nYou can now run the tool offline:")
    _print(console, "  python main.py transcribe <file_or_folder>")
    _print(console, "  python main.py ui\n")
