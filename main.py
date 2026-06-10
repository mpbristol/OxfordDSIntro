#!/usr/bin/env python3
"""
audio-notes — Convert audio/video files to structured notes, fully locally.

Commands
--------
  transcribe   Process one file or a whole folder.
  ui           Open the local desktop GUI (tkinter).
  download-models   Download Whisper (and optionally a summariser) to disk.

All processing is local.  No data is sent to the cloud.
"""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.progress import (
    BarColumn,
    Progress,
    SpinnerColumn,
    TextColumn,
    TimeElapsedColumn,
)
from rich.table import Table

# ── App setup ─────────────────────────────────────────────────────────────────

app = typer.Typer(
    name="audio-notes",
    help="Convert audio/video files to structured notes — 100 % local.",
    add_completion=False,
    rich_markup_mode="rich",
)

console = Console()


# ─── Shared config loader ─────────────────────────────────────────────────────

def _build_config(
    config_path: Optional[str],
    model_size: Optional[str],
    device: Optional[str],
    output_dir: Optional[str],
):
    """Load config.yaml then apply any CLI flag overrides."""
    from audio_notes.config_loader import load_config

    cfg = load_config(config_path)

    if model_size:
        cfg.transcription.model_size = model_size
        # Keep model_path consistent: ./models/whisper/<size>
        base = Path(cfg.transcription.model_path).parent
        cfg.transcription.model_path = str(base / model_size)

    if device:
        cfg.transcription.device = device
        # Adjust default compute_type when switching to GPU
        if device == "cuda" and cfg.transcription.compute_type == "int8":
            cfg.transcription.compute_type = "float16"

    if output_dir:
        cfg.output.output_dir = output_dir

    return cfg


# ─── Result printers ─────────────────────────────────────────────────────────

def _print_single_result(result: Dict[str, Any]) -> None:
    notes = result.get("notes")
    outputs = result.get("outputs", {})

    console.print()
    console.print(
        Panel(
            f"[bold green]✓ Processed:[/bold green] {result['input'].name}",
            expand=False,
        )
    )

    if notes and notes.quality_warning:
        console.print(f"[yellow]{notes.quality_warning}[/yellow]")

    if notes:
        console.print(f"\n[bold]Title    :[/bold] {notes.title}")
        console.print(f"[bold]Language :[/bold] {notes.detected_language}")
        console.print(f"[bold]Duration :[/bold] {notes.duration_str}")
        console.print(f"\n[bold]Summary  :[/bold]\n{notes.executive_summary}")

    console.print("\n[bold]Output files:[/bold]")
    for fmt, path in outputs.items():
        console.print(f"  [{fmt.upper():4s}]  {path}")


def _print_batch_results(results: List[Dict[str, Any]]) -> None:
    table = Table(title="Batch Processing Results", show_lines=True)
    table.add_column("File", style="cyan", no_wrap=False)
    table.add_column("Status", justify="center")
    table.add_column("Duration", justify="right")
    table.add_column("Language")
    table.add_column("Outputs")

    ok_count = 0
    for r in results:
        if r.get("error"):
            table.add_row(
                r["input"].name,
                "[red]FAILED[/red]",
                "-", "-",
                str(r["error"])[:80],
            )
        else:
            ok_count += 1
            notes = r["notes"]
            table.add_row(
                r["input"].name,
                "[green]OK[/green]",
                notes.duration_str if notes else "-",
                notes.detected_language.split(" ")[0] if notes else "-",
                ", ".join(r["outputs"].keys()),
            )

    console.print()
    console.print(table)
    console.print(
        f"\n[bold]{ok_count}/{len(results)}[/bold] files processed successfully."
    )


# ─── transcribe command ───────────────────────────────────────────────────────

@app.command()
def transcribe(
    input_path: Path = typer.Argument(
        ...,
        help="Audio/video file OR folder to process.",
        show_default=False,
    ),
    config: Optional[str] = typer.Option(
        None, "--config", "-c",
        help="Path to a custom config.yaml.  Defaults to ./config.yaml.",
    ),
    language: Optional[str] = typer.Option(
        None, "--language", "-l",
        help="Force a language code (e.g. en, fr, de).  Auto-detects if omitted.",
    ),
    model_size: Optional[str] = typer.Option(
        None, "--model-size", "-m",
        help="Whisper model size: tiny | base | small | medium | large-v2 | large-v3.",
    ),
    device: Optional[str] = typer.Option(
        None, "--device", "-d",
        help="Compute device: cpu (default) or cuda.",
    ),
    output_dir: Optional[str] = typer.Option(
        None, "--output-dir", "-o",
        help="Override the output directory from config.",
    ),
) -> None:
    """
    [bold]Transcribe[/bold] one audio/video file or a whole folder.

    Examples:

        python main.py transcribe meeting.mp3
        python main.py transcribe ./recordings --language en
        python main.py transcribe meeting.m4a --model-size small --device cuda
    """
    from audio_notes.audio_handler import validate_input
    from audio_notes.pipeline import process_batch, process_file

    # ── Validate input ────────────────────────────────────────────────────────
    try:
        validate_input(input_path)
    except (FileNotFoundError, ValueError) as exc:
        console.print(f"[red bold]Input error:[/red bold] {exc}")
        raise typer.Exit(code=1) from exc

    cfg = _build_config(config, model_size, device, output_dir)

    # ── Progress display ──────────────────────────────────────────────────────
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}", justify="left"),
        BarColumn(bar_width=30),
        TimeElapsedColumn(),
        console=console,
        transient=False,
    ) as progress:
        task = progress.add_task("Starting…", total=1.0)

        def cb(
            stage: str = "",
            message: str = "",
            prog: float = 0.0,
            **_: Any,
        ) -> None:
            progress.update(task, description=message, completed=prog)

        try:
            if input_path.is_dir():
                results = process_batch(
                    input_path,
                    cfg,
                    language_override=language,
                    progress_callback=cb,
                )
                progress.update(task, completed=1.0, description="Complete")
            else:
                result = process_file(
                    input_path,
                    cfg,
                    language_override=language,
                    progress_callback=cb,
                )
                progress.update(task, completed=1.0, description="Complete")

        except FileNotFoundError as exc:
            console.print(f"\n[red bold]Model not found:[/red bold]{exc}")
            raise typer.Exit(code=1) from exc
        except RuntimeError as exc:
            console.print(f"\n[red bold]Runtime error:[/red bold] {exc}")
            raise typer.Exit(code=1) from exc
        except ValueError as exc:
            console.print(f"\n[red bold]Error:[/red bold] {exc}")
            raise typer.Exit(code=1) from exc

    # ── Print results ─────────────────────────────────────────────────────────
    if input_path.is_dir():
        _print_batch_results(results)  # type: ignore[possibly-undefined]
    else:
        _print_single_result(result)   # type: ignore[possibly-undefined]


# ─── ui command ───────────────────────────────────────────────────────────────

@app.command()
def ui() -> None:
    """Launch the local desktop GUI (requires tkinter, included with Python)."""
    try:
        from audio_notes.ui import launch_ui
        launch_ui()
    except ImportError as exc:
        console.print(f"[red]UI could not be launched:[/red] {exc}")
        raise typer.Exit(code=1) from exc


# ─── download-models command ──────────────────────────────────────────────────

@app.command(name="download-models")
def download_models(
    whisper_size: str = typer.Option(
        "base",
        "--whisper",
        help="Whisper model size to download (tiny/base/small/medium/large-v2/large-v3).",
    ),
    models_dir: str = typer.Option(
        "./models",
        "--dir",
        help="Root directory under which models will be saved.",
    ),
    summariser: Optional[str] = typer.Option(
        None,
        "--summariser",
        help=(
            "HuggingFace model ID for local summarisation "
            "(e.g. 'facebook/bart-large-cnn').  Optional."
        ),
    ),
) -> None:
    """
    [bold]Download[/bold] required models to local disk.

    Run this ONCE with an internet connection.  After that the tool works
    entirely offline.

    Examples:

        python main.py download-models
        python main.py download-models --whisper small
        python main.py download-models --whisper base --summariser facebook/bart-large-cnn
    """
    # Import download helper — lives in scripts/
    sys.path.insert(0, str(Path(__file__).parent / "scripts"))
    try:
        from download_models import download_all
    except ImportError as exc:
        console.print(f"[red]Could not import download helper:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    download_all(
        whisper_size=whisper_size,
        models_dir=Path(models_dir),
        summariser_id=summariser,
        console=console,
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app()
