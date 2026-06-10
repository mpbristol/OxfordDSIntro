"""Structured note generation from TranscriptResult objects.

Two paths are supported:

Primary path (optional):
    A local HuggingFace summarisation model loaded via ``transformers``.
    Configure ``note_generation.llm_model_path`` in config.yaml.
    If the path is absent or loading fails, the tool falls back gracefully.

Fallback path (always available, no model required):
    Extractive summarisation using ``sumy`` (LexRank) + keyword extraction
    using ``yake``.  Decision / action / risk / question sentences are found
    through carefully written regex patterns.  No model download is needed
    for this path.

Design rules:
  - Never invent decisions or action items.
  - If the transcript is empty or of poor quality, say so explicitly.
  - All inference runs locally; no data leaves the machine.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import List, Optional, Tuple

from .config_loader import NoteGenerationConfig
from .transcriber import TranscriptResult


# ─── Output data class ────────────────────────────────────────────────────────

@dataclass
class StructuredNotes:
    title: str
    file_name: str
    date_processed: str
    detected_language: str
    duration_str: str
    executive_summary: str
    key_discussion_points: List[str] = field(default_factory=list)
    decisions: List[str] = field(default_factory=list)
    action_items: List[str] = field(default_factory=list)
    risks_issues: List[str] = field(default_factory=list)
    open_questions: List[str] = field(default_factory=list)
    important_quotes: List[str] = field(default_factory=list)
    timestamped_highlights: List[Tuple[str, str]] = field(default_factory=list)
    quality_warning: Optional[str] = None


# ─── Formatting helpers ───────────────────────────────────────────────────────

def _fmt_duration(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"{h}h {m:02d}m {s:02d}s"
    return f"{m}m {s:02d}s"


def _fmt_timestamp(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = int(seconds % 60)
    if h > 0:
        return f"[{h:02d}:{m:02d}:{s:02d}]"
    return f"[{m:02d}:{s:02d}]"


# ─── Regex patterns ───────────────────────────────────────────────────────────
# These deliberately match conversational indicators, not perfect grammar.

_RE_DECISION = re.compile(
    r"\b("
    r"we (decided|agreed|resolved|concluded|confirmed|settled on|chose|selected)|"
    r"(the|it was|it is) (decision|agreement|conclusion) (is|was|that)|"
    r"decision:|agreed:|resolved:|we have agreed|consensus (is|was)"
    r")\b",
    re.IGNORECASE,
)

_RE_ACTION = re.compile(
    r"\b("
    r"action:|action item:|to[- ]do:|next step[s]?:|"
    r"we (will|need to|should|must|are going to|plan to)|"
    r"(i|you|they|he|she) (will|need to|should|must)|"
    r"follow[- ]up:|please (ensure|make sure|confirm|send|provide|update|check|review)|"
    r"someone (should|needs to|must|will)|"
    r"(by|before|deadline) (monday|tuesday|wednesday|thursday|friday|end of (day|week|month))"
    r")\b",
    re.IGNORECASE,
)

_RE_RISK = re.compile(
    r"\b("
    r"risk:|issue:|concern:|problem:|challenge:|blocker[s]?:|"
    r"(we|there) (are|have|is) (a |some )?(risk|issue|concern|problem|challenge)|"
    r"at risk|high risk|critical issue|blocke[rd]|dependency risk|"
    r"(this|that) (could|might|may) (cause|lead to|result in)"
    r")\b",
    re.IGNORECASE,
)

_RE_QUESTION = re.compile(
    r"\b("
    r"question:|open question:|unclear:|tbd:|to be (decided|confirmed|discussed|determined)|"
    r"(we|i|they) (need to|are not sure|don.?t know|haven.?t decided)|"
    r"pending:|outstanding:|still (need|needs) to (be )?(clarified|decided|confirmed)"
    r")\b",
    re.IGNORECASE,
)

_RE_HIGHLIGHT_WORDS = re.compile(
    r"\b(important|critical|key|significant|crucial|essential|vital|"
    r"decision|agreed|action|risk|concern|urgent|priority|deadline|"
    r"we will|we need|make sure|follow up|by end of|milestone)\b",
    re.IGNORECASE,
)


# ─── Sentence utilities ───────────────────────────────────────────────────────

def _split_to_sentences(transcript: TranscriptResult) -> List[Tuple[str, float]]:
    """Return list of (sentence_text, start_timestamp) from transcript segments."""
    result: List[Tuple[str, float]] = []
    sentence_splitter = re.compile(r"(?<=[.!?])\s+")
    for seg in transcript.segments:
        parts = sentence_splitter.split(seg.text.strip())
        for part in parts:
            part = part.strip()
            if len(part) > 8:
                result.append((part, seg.start))
    return result


def _match_sentences(
    sentences_with_ts: List[Tuple[str, float]],
    pattern: re.Pattern,
    max_items: int = 8,
) -> List[str]:
    """Collect sentences that match *pattern*, de-duplicated."""
    seen: set[str] = set()
    results: List[str] = []
    for sent, _ in sentences_with_ts:
        if len(sent) < 15:
            continue
        if pattern.search(sent):
            clean = sent.strip().rstrip(".,;")
            if clean not in seen:
                seen.add(clean)
                results.append(clean)
            if len(results) >= max_items:
                break
    return results


# ─── Extractive summarisation ─────────────────────────────────────────────────

def _ensure_nltk_punkt() -> None:
    """Download the punkt tokenizer data if not already present (offline-safe)."""
    import nltk
    try:
        nltk.data.find("tokenizers/punkt")
    except LookupError:
        try:
            nltk.download("punkt", quiet=True)
            nltk.download("punkt_tab", quiet=True)
        except Exception:
            pass  # Offline: sumy will fall back to a simpler tokenizer


def _extractive_summary(sentences: List[str], num_sentences: int) -> str:
    """
    Use sumy LexRank for extractive summarisation.
    Falls back to the first *num_sentences* sentences if sumy is unavailable.
    """
    if not sentences:
        return "No speech content was detected in the audio."

    try:
        _ensure_nltk_punkt()
        from sumy.parsers.plaintext import PlaintextParser
        from sumy.nlp.tokenizers import Tokenizer
        from sumy.summarizers.lex_rank import LexRankSummarizer
        from sumy.nlp.stemmers import Stemmer
        from sumy.utils import get_stop_words

        full_text = " ".join(sentences)
        parser = PlaintextParser.from_string(full_text, Tokenizer("english"))
        stemmer = Stemmer("english")
        summarizer = LexRankSummarizer(stemmer)
        summarizer.stop_words = get_stop_words("english")

        summary_sentences = summarizer(parser.document, num_sentences)
        summary = " ".join(str(s) for s in summary_sentences).strip()
        return summary if summary else " ".join(sentences[:num_sentences])

    except Exception:
        # Ultra-minimal fallback — first N sentences
        return " ".join(sentences[:num_sentences])


def _extract_key_phrases(text: str, top_n: int = 10) -> List[str]:
    """
    Use YAKE unsupervised keyword extraction.
    Falls back to capitalised noun-phrase heuristics if yake is unavailable.
    """
    if not text.strip():
        return []

    try:
        import yake
        extractor = yake.KeywordExtractor(
            lan="en",
            n=3,           # max ngram length
            dedupLim=0.7,
            top=top_n,
            features=None,
        )
        keywords = extractor.extract_keywords(text)
        # YAKE returns (phrase, score) — lower score = more relevant
        return [kw for kw, _ in keywords]

    except Exception:
        # Fallback: most frequent capitalised bigrams
        tokens = re.findall(r"\b[A-Z][a-z]+(?:\s[A-Z][a-z]+)?\b", text)
        from collections import Counter
        return [w for w, _ in Counter(tokens).most_common(top_n)]


def _notable_quotes(
    sentences_with_ts: List[Tuple[str, float]],
    n: int = 5,
    min_len: int = 45,
) -> List[str]:
    """Return the n longest sentences as representative quotes."""
    filtered = [s for s, _ in sentences_with_ts if len(s) >= min_len]
    filtered.sort(key=len, reverse=True)
    seen: set[str] = set()
    result: List[str] = []
    for sent in filtered:
        if sent not in seen:
            seen.add(sent)
            result.append(sent)
        if len(result) >= n:
            break
    return result


def _timestamped_highlights(
    sentences_with_ts: List[Tuple[str, float]],
    n: int = 8,
) -> List[Tuple[str, str]]:
    """
    Return (timestamp_label, sentence) pairs for the most noteworthy moments.
    Scoring: count of highlight-word matches in the sentence.
    """
    scored: List[Tuple[int, float, str]] = []
    for sent, ts in sentences_with_ts:
        if len(sent) > 20:
            score = len(_RE_HIGHLIGHT_WORDS.findall(sent))
            scored.append((score, ts, sent))

    scored.sort(key=lambda x: x[0], reverse=True)

    seen_ts: set[str] = set()
    results: List[Tuple[str, str]] = []
    for score, ts, sent in scored[: n * 2]:
        ts_label = _fmt_timestamp(ts)
        if ts_label not in seen_ts:
            seen_ts.add(ts_label)
            results.append((ts_label, sent.strip()))
        if len(results) >= n:
            break

    # Sort by time so the reader can follow the recording chronologically
    results.sort(key=lambda x: x[0])
    return results


# ─── LLM path (optional) ─────────────────────────────────────────────────────

def _try_llm_summary(
    text: str,
    cfg: NoteGenerationConfig,
) -> Optional[str]:
    """
    Attempt to generate a summary with a local transformers model.
    Returns the summary string, or None if unavailable / failed.
    """
    if not cfg.llm_model_path:
        return None

    model_path = Path(cfg.llm_model_path)
    if not model_path.exists():
        print(
            f"[WARNING] LLM model directory not found: {model_path.resolve()}\n"
            "         Falling back to extractive summarisation."
        )
        return None

    try:
        from transformers import pipeline, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            str(model_path), local_files_only=True
        )
        summarizer = pipeline(
            "summarization",
            model=str(model_path),
            tokenizer=tokenizer,
            device=-1,           # CPU; set device=0 for GPU
            local_files_only=True,
        )

        max_input = getattr(tokenizer, "model_max_length", 1024) or 1024
        tokens = tokenizer.encode(text, truncation=False)
        if len(tokens) > max_input - 50:
            # Truncate to fit within model's context window
            text = tokenizer.decode(tokens[: max_input - 50], skip_special_tokens=True)

        output = summarizer(
            text,
            max_length=cfg.max_summary_length,
            min_length=40,
            do_sample=False,
            truncation=True,
        )
        if output and output[0].get("summary_text"):
            return output[0]["summary_text"].strip()

    except Exception as exc:
        print(f"[WARNING] LLM summarisation failed: {exc}\n"
              "         Falling back to extractive summarisation.")

    return None


# ─── Main entry point ─────────────────────────────────────────────────────────

def generate_notes(
    transcript: TranscriptResult,
    file_path: Path,
    cfg: NoteGenerationConfig,
) -> StructuredNotes:
    """
    Generate a StructuredNotes object from a TranscriptResult.

    The function never invents content: if a section (decisions, action items,
    etc.) yields no matches it records "none identified" rather than
    fabricating entries.
    """
    sentences_with_ts = _split_to_sentences(transcript)
    sentences_only = [s for s, _ in sentences_with_ts]
    full_text = transcript.full_text

    # ── Quality warning ───────────────────────────────────────────────────────
    quality_warning: Optional[str] = None
    if transcript.is_empty():
        quality_warning = (
            "WARNING: No speech was detected in this audio file. "
            "All notes sections below are empty. "
            "Check that the audio file contains audible speech."
        )
    elif transcript.is_poor_quality():
        quality_warning = (
            "WARNING: The transcription quality appears low "
            "(high no-speech probability or poor log-probability scores). "
            "Notes below may be incomplete or inaccurate. "
            "Consider using a larger Whisper model (e.g. --model-size small)."
        )

    # ── Metadata ──────────────────────────────────────────────────────────────
    title = file_path.stem.replace("_", " ").replace("-", " ").title()
    duration_str = _fmt_duration(transcript.duration)
    lang_str = (
        f"{transcript.language} "
        f"(confidence: {transcript.language_probability:.0%})"
    )
    date_processed = datetime.now().isoformat(sep=" ", timespec="seconds")

    # ── Executive summary ─────────────────────────────────────────────────────
    llm_summary = _try_llm_summary(full_text, cfg)
    if llm_summary:
        executive_summary = llm_summary
    else:
        executive_summary = _extractive_summary(sentences_only, cfg.extractive_num_sentences)

    # ── Key discussion points (keyword-driven) ────────────────────────────────
    key_phrases = _extract_key_phrases(full_text, top_n=10)
    key_points: List[str] = []
    for phrase in key_phrases[:8]:
        pat = re.compile(re.escape(phrase), re.IGNORECASE)
        for sent, _ in sentences_with_ts:
            if pat.search(sent) and len(sent) > 20:
                kp = sent.strip()
                if kp not in key_points:
                    key_points.append(kp)
                    break
    if not key_points and sentences_only:
        # Last-resort: first few non-trivial sentences
        key_points = [s for s in sentences_only[:5] if len(s) > 20]

    # ── Pattern-matched sections ──────────────────────────────────────────────
    decisions = _match_sentences(sentences_with_ts, _RE_DECISION, max_items=8)
    action_items = _match_sentences(sentences_with_ts, _RE_ACTION, max_items=10)
    risks_issues = _match_sentences(sentences_with_ts, _RE_RISK, max_items=8)

    question_by_pattern = _match_sentences(sentences_with_ts, _RE_QUESTION, max_items=8)
    literal_questions = [
        s.strip()
        for s, _ in sentences_with_ts
        if s.strip().endswith("?") and len(s) > 12
    ]
    open_questions = list(dict.fromkeys(question_by_pattern + literal_questions))[:10]

    # ── Quotes & highlights ───────────────────────────────────────────────────
    important_quotes = _notable_quotes(sentences_with_ts, n=5)
    highlights = _timestamped_highlights(sentences_with_ts, n=8)

    # If scoring found nothing, use the first few transcript segments verbatim
    if not highlights and transcript.segments:
        highlights = [
            (_fmt_timestamp(seg.start), seg.text.strip())
            for seg in transcript.segments[:5]
        ]

    return StructuredNotes(
        title=title,
        file_name=file_path.name,
        date_processed=date_processed,
        detected_language=lang_str,
        duration_str=duration_str,
        executive_summary=executive_summary,
        key_discussion_points=key_points,
        decisions=decisions,
        action_items=action_items,
        risks_issues=risks_issues,
        open_questions=open_questions,
        important_quotes=important_quotes,
        timestamped_highlights=highlights,
        quality_warning=quality_warning,
    )
