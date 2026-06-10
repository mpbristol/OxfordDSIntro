"""Write transcript and structured notes to .txt, .md, and .json files.

All output is written to local disk only.  No data is transmitted anywhere.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .note_generator import StructuredNotes
from .transcriber import TranscriptResult


# ─── Internal helpers ─────────────────────────────────────────────────────────

def _ts(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h:02d}:{m:02d}:{s:02d}"
    return f"{m:02d}:{s:02d}"


def _bullet_list(items: List[str], bullet: str = "-", empty_label: str = "_(none identified)_") -> str:
    if not items:
        return f"{bullet} {empty_label}\n"
    return "".join(f"{bullet} {item}\n" for item in items)


# ─── .txt — raw transcript ────────────────────────────────────────────────────

def write_transcript_txt(transcript: TranscriptResult, output_path: Path) -> None:
    """
    Write a plain-text timestamped transcript.
    Format:  [MM:SS → MM:SS]  segment text
    """
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write("TRANSCRIPT\n")
        fh.write("=" * 70 + "\n\n")

        for seg in transcript.segments:
            fh.write(f"[{_ts(seg.start)} → {_ts(seg.end)}]  {seg.text.strip()}\n")

        fh.write("\n")
        fh.write("-" * 70 + "\n")
        fh.write(f"Language         : {transcript.language}\n")
        fh.write(f"Duration         : {transcript.duration:.1f}s\n")
        fh.write(f"Processing time  : {transcript.processing_time:.1f}s\n")


# ─── .md — structured notes ───────────────────────────────────────────────────

def write_notes_md(
    notes: StructuredNotes,
    transcript: TranscriptResult,
    output_path: Path,
) -> None:
    """Write structured meeting notes as a Markdown document."""
    with open(output_path, "w", encoding="utf-8") as fh:
        # Title
        fh.write(f"# {notes.title}\n\n")

        # Quality warning (blockquote)
        if notes.quality_warning:
            fh.write(f"> **{notes.quality_warning}**\n\n")

        # Metadata table
        fh.write("## Metadata\n\n")
        fh.write("| Field | Value |\n")
        fh.write("|---|---|\n")
        fh.write(f"| **File** | `{notes.file_name}` |\n")
        fh.write(f"| **Processed** | {notes.date_processed} |\n")
        fh.write(f"| **Language** | {notes.detected_language} |\n")
        fh.write(f"| **Duration** | {notes.duration_str} |\n\n")

        # Executive summary
        fh.write("## Executive Summary\n\n")
        fh.write(f"{notes.executive_summary}\n\n")

        # Key discussion points
        fh.write("## Key Discussion Points\n\n")
        fh.write(_bullet_list(notes.key_discussion_points))
        fh.write("\n")

        # Decisions
        fh.write("## Decisions\n\n")
        if notes.decisions:
            fh.write(_bullet_list(notes.decisions))
        else:
            fh.write("_No decisions explicitly identified in the transcript._\n")
        fh.write("\n")

        # Action items (checkbox style)
        fh.write("## Action Items\n\n")
        if notes.action_items:
            fh.write(_bullet_list(notes.action_items, bullet="- [ ]"))
        else:
            fh.write("_No action items explicitly identified in the transcript._\n")
        fh.write("\n")

        # Risks / issues
        fh.write("## Risks / Issues\n\n")
        if notes.risks_issues:
            fh.write(_bullet_list(notes.risks_issues))
        else:
            fh.write("_No risks or issues explicitly identified in the transcript._\n")
        fh.write("\n")

        # Open questions
        fh.write("## Open Questions\n\n")
        if notes.open_questions:
            fh.write(_bullet_list(notes.open_questions))
        else:
            fh.write("_No open questions identified._\n")
        fh.write("\n")

        # Important quotes (blockquote style)
        fh.write("## Important Quoted Lines\n\n")
        if notes.important_quotes:
            for quote in notes.important_quotes:
                fh.write(f"> {quote}\n\n")
        else:
            fh.write("_No notable quotes identified._\n\n")

        # Timestamped highlights
        fh.write("## Timestamped Highlights\n\n")
        if notes.timestamped_highlights:
            for ts_label, text in notes.timestamped_highlights:
                fh.write(f"- **{ts_label}** {text}\n")
        else:
            fh.write("_No highlights identified._\n")
        fh.write("\n")

        # Full transcript appendix
        fh.write("---\n\n")
        fh.write("## Full Transcript\n\n")
        for seg in transcript.segments:
            fh.write(f"**[{_ts(seg.start)}]** {seg.text.strip()}\n\n")


# ─── .json — machine-readable ────────────────────────────────────────────────

def write_notes_json(
    notes: StructuredNotes,
    transcript: TranscriptResult,
    output_path: Path,
) -> None:
    """Write the complete result as a structured JSON file."""
    data = {
        "schema_version": "1.0",
        "metadata": {
            "title": notes.title,
            "file_name": notes.file_name,
            "date_processed": notes.date_processed,
            "detected_language": notes.detected_language,
            "duration_str": notes.duration_str,
            "duration_seconds": round(transcript.duration, 2),
            "processing_time_seconds": round(transcript.processing_time, 2),
        },
        "quality": {
            "warning": notes.quality_warning,
            "is_poor_quality": transcript.is_poor_quality(),
            "language_probability": round(transcript.language_probability, 4),
        },
        "notes": {
            "executive_summary": notes.executive_summary,
            "key_discussion_points": notes.key_discussion_points,
            "decisions": notes.decisions,
            "action_items": notes.action_items,
            "risks_issues": notes.risks_issues,
            "open_questions": notes.open_questions,
            "important_quotes": notes.important_quotes,
            "timestamped_highlights": [
                {"timestamp": ts, "text": text}
                for ts, text in notes.timestamped_highlights
            ],
        },
        "transcript": {
            "full_text": transcript.full_text,
            "segments": [
                {
                    "start": round(seg.start, 3),
                    "end": round(seg.end, 3),
                    "text": seg.text.strip(),
                    "avg_logprob": round(seg.avg_logprob, 4),
                    "no_speech_prob": round(seg.no_speech_prob, 4),
                }
                for seg in transcript.segments
            ],
        },
    }

    with open(output_path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, ensure_ascii=False)


# ─── Orchestrator ─────────────────────────────────────────────────────────────

def write_outputs(
    transcript: TranscriptResult,
    notes: StructuredNotes,
    output_dir: Path,
    stem: str,
    formats: List[str],
) -> Dict[str, Path]:
    """
    Write all requested output formats to *output_dir*.

    Returns
    -------
    dict mapping format name → written file path
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    written: Dict[str, Path] = {}

    if "txt" in formats:
        p = output_dir / f"{stem}.txt"
        write_transcript_txt(transcript, p)
        written["txt"] = p

    if "md" in formats:
        p = output_dir / f"{stem}.md"
        write_notes_md(notes, transcript, p)
        written["md"] = p

    if "json" in formats:
        p = output_dir / f"{stem}.json"
        write_notes_json(notes, transcript, p)
        written["json"] = p

    return written
