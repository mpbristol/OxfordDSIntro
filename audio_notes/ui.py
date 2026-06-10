"""Local desktop GUI for audio-notes.

Built with tkinter (ships with Python — no extra install needed).
The GUI runs entirely on localhost; no data leaves the machine.

Layout
------
  ┌────────────────────────────────────────────────┐
  │  audio-notes  ·  Local Audio → Notes           │
  ├────────────────────────────────────────────────┤
  │  Input   [ Browse file… ]  [ Browse folder… ]  │
  │  Selected: <path>                               │
  ├────────────────────────────────────────────────┤
  │  Options                                        │
  │    Model size  [base ▼]    Device [cpu ▼]       │
  │    Language    [auto ▼]                         │
  │    Output dir  [ Browse… ] <path>               │
  ├────────────────────────────────────────────────┤
  │  [ Process ]                                    │
  ├────────────────────────────────────────────────┤
  │  Log / output                                   │
  │  ┌──────────────────────────────────────────┐  │
  │  │  <scrollable text area>                  │  │
  │  └──────────────────────────────────────────┘  │
  └────────────────────────────────────────────────┘
"""
from __future__ import annotations

import queue
import threading
from pathlib import Path
from typing import Any, Optional

# tkinter is part of the Python standard library
try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, scrolledtext, ttk
except ImportError as _tk_err:
    raise ImportError(
        "tkinter is not available in this Python installation.\n"
        "On Linux install it with: sudo apt install python3-tk\n"
        "On Windows / macOS it ships with the official Python installer."
    ) from _tk_err


# ─── Constants ────────────────────────────────────────────────────────────────

WINDOW_TITLE = "audio-notes  ·  Local Audio → Notes"
WINDOW_SIZE = "780x620"
FONT_MONO = ("Courier New", 9) if tk.TkVersion else ("Courier", 9)
FONT_LABEL = ("Segoe UI", 10) if tk.TkVersion else ("TkDefaultFont", 10)

MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v2", "large-v3"]
DEVICES = ["cpu", "cuda"]
LANGUAGE_OPTIONS = [
    "auto",
    "en", "fr", "de", "es", "it", "pt", "nl", "ru",
    "zh", "ja", "ko", "ar", "hi", "pl", "sv", "da",
    "fi", "no", "tr", "uk", "cs", "sk", "ro", "hu",
]


# ─── Helper: thread-safe log queue ───────────────────────────────────────────

class _LogQueue:
    """Thread-safe queue for passing log lines to the Tk main thread."""

    def __init__(self) -> None:
        self._q: queue.Queue[Optional[str]] = queue.Queue()

    def put(self, msg: str) -> None:
        self._q.put(msg)

    def put_done(self) -> None:
        self._q.put(None)  # sentinel

    def drain(self) -> list[str]:
        """Return all queued messages without blocking."""
        msgs: list[str] = []
        while True:
            try:
                item = self._q.get_nowait()
                if item is None:
                    msgs.append("\x00DONE\x00")  # special sentinel
                else:
                    msgs.append(item)
            except queue.Empty:
                break
        return msgs


# ─── Main application class ───────────────────────────────────────────────────

class AudioNotesApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title(WINDOW_TITLE)
        self.root.geometry(WINDOW_SIZE)
        self.root.resizable(True, True)

        # State
        self._input_path: Optional[Path] = None
        self._output_dir: Optional[Path] = None
        self._log_queue = _LogQueue()
        self._running = False

        self._build_ui()

    # ── UI construction ────────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(3, weight=1)

        # ── Input section ──────────────────────────────────────────────────────
        input_frame = ttk.LabelFrame(self.root, text="Input", padding=8)
        input_frame.grid(row=0, column=0, sticky="ew", padx=10, pady=(10, 4))
        input_frame.columnconfigure(2, weight=1)

        ttk.Button(
            input_frame, text="Browse file…",
            command=self._browse_file,
        ).grid(row=0, column=0, padx=(0, 4))

        ttk.Button(
            input_frame, text="Browse folder…",
            command=self._browse_folder,
        ).grid(row=0, column=1, padx=(0, 8))

        self._input_label_var = tk.StringVar(value="No input selected")
        ttk.Label(
            input_frame,
            textvariable=self._input_label_var,
            foreground="gray",
            font=FONT_LABEL,
        ).grid(row=0, column=2, sticky="w")

        # ── Options section ────────────────────────────────────────────────────
        opt_frame = ttk.LabelFrame(self.root, text="Options", padding=8)
        opt_frame.grid(row=1, column=0, sticky="ew", padx=10, pady=4)
        for col in range(6):
            opt_frame.columnconfigure(col, weight=0)
        opt_frame.columnconfigure(5, weight=1)

        # Model size
        ttk.Label(opt_frame, text="Model size:", font=FONT_LABEL).grid(
            row=0, column=0, sticky="w", padx=(0, 4))
        self._model_size_var = tk.StringVar(value="base")
        ttk.Combobox(
            opt_frame,
            textvariable=self._model_size_var,
            values=MODEL_SIZES,
            state="readonly",
            width=11,
        ).grid(row=0, column=1, padx=(0, 14))

        # Device
        ttk.Label(opt_frame, text="Device:", font=FONT_LABEL).grid(
            row=0, column=2, sticky="w", padx=(0, 4))
        self._device_var = tk.StringVar(value="cpu")
        ttk.Combobox(
            opt_frame,
            textvariable=self._device_var,
            values=DEVICES,
            state="readonly",
            width=7,
        ).grid(row=0, column=3, padx=(0, 14))

        # Language
        ttk.Label(opt_frame, text="Language:", font=FONT_LABEL).grid(
            row=0, column=4, sticky="w", padx=(0, 4))
        self._language_var = tk.StringVar(value="auto")
        ttk.Combobox(
            opt_frame,
            textvariable=self._language_var,
            values=LANGUAGE_OPTIONS,
            state="readonly",
            width=7,
        ).grid(row=0, column=5, sticky="w")

        # Output dir
        ttk.Label(opt_frame, text="Output dir:", font=FONT_LABEL).grid(
            row=1, column=0, sticky="w", padx=(0, 4), pady=(6, 0))
        ttk.Button(
            opt_frame, text="Browse…",
            command=self._browse_output_dir,
        ).grid(row=1, column=1, pady=(6, 0), padx=(0, 8))
        self._output_label_var = tk.StringVar(value="./output  (default)")
        ttk.Label(
            opt_frame,
            textvariable=self._output_label_var,
            foreground="gray",
            font=FONT_LABEL,
        ).grid(row=1, column=2, columnspan=4, sticky="w", pady=(6, 0))

        # ── Config path (advanced) ─────────────────────────────────────────────
        adv_frame = ttk.LabelFrame(self.root, text="Advanced", padding=8)
        adv_frame.grid(row=2, column=0, sticky="ew", padx=10, pady=4)
        adv_frame.columnconfigure(1, weight=1)

        ttk.Label(adv_frame, text="Config YAML:", font=FONT_LABEL).grid(
            row=0, column=0, sticky="w", padx=(0, 4))
        self._config_var = tk.StringVar(value="")
        ttk.Entry(
            adv_frame,
            textvariable=self._config_var,
            width=50,
        ).grid(row=0, column=1, sticky="ew", padx=(0, 4))
        ttk.Button(
            adv_frame, text="Browse…",
            command=self._browse_config,
        ).grid(row=0, column=2)

        # ── Process button + status ────────────────────────────────────────────
        action_frame = ttk.Frame(self.root, padding=(10, 4))
        action_frame.grid(row=3, column=0, sticky="ew")
        action_frame.columnconfigure(1, weight=1)

        self._process_btn = ttk.Button(
            action_frame,
            text="▶  Process",
            command=self._on_process,
            width=14,
        )
        self._process_btn.grid(row=0, column=0, padx=(0, 10))

        self._status_var = tk.StringVar(value="Ready.")
        ttk.Label(
            action_frame,
            textvariable=self._status_var,
            font=FONT_LABEL,
            foreground="#0055aa",
        ).grid(row=0, column=1, sticky="w")

        # ── Log area ───────────────────────────────────────────────────────────
        log_frame = ttk.LabelFrame(self.root, text="Log", padding=4)
        log_frame.grid(row=4, column=0, sticky="nsew", padx=10, pady=(4, 10))
        log_frame.rowconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        self.root.rowconfigure(4, weight=1)

        self._log_text = scrolledtext.ScrolledText(
            log_frame,
            state="disabled",
            font=FONT_MONO,
            bg="#1e1e1e",
            fg="#d4d4d4",
            insertbackground="white",
            wrap="word",
        )
        self._log_text.grid(row=0, column=0, sticky="nsew")

    # ── Browse callbacks ───────────────────────────────────────────────────────

    def _browse_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Select audio/video file",
            filetypes=[
                ("Audio/Video files", "*.mp3 *.wav *.m4a *.mp4 *.mov"),
                ("All files", "*.*"),
            ],
        )
        if path:
            self._input_path = Path(path)
            self._input_label_var.set(str(self._input_path))

    def _browse_folder(self) -> None:
        path = filedialog.askdirectory(title="Select folder of audio files")
        if path:
            self._input_path = Path(path)
            self._input_label_var.set(str(self._input_path))

    def _browse_output_dir(self) -> None:
        path = filedialog.askdirectory(title="Select output directory")
        if path:
            self._output_dir = Path(path)
            self._output_label_var.set(str(self._output_dir))

    def _browse_config(self) -> None:
        path = filedialog.askopenfilename(
            title="Select config.yaml",
            filetypes=[("YAML files", "*.yaml *.yml"), ("All files", "*.*")],
        )
        if path:
            self._config_var.set(path)

    # ── Process ───────────────────────────────────────────────────────────────

    def _on_process(self) -> None:
        if self._running:
            return
        if self._input_path is None:
            messagebox.showwarning(
                "No input selected",
                "Please select an audio/video file or folder first.",
            )
            return

        self._running = True
        self._process_btn.config(state="disabled")
        self._status_var.set("Processing…")
        self._log("─" * 60)
        self._log(f"Input : {self._input_path}")

        # Run pipeline in a background thread to keep the UI responsive
        thread = threading.Thread(target=self._run_pipeline, daemon=True)
        thread.start()

        # Poll the log queue every 100 ms
        self.root.after(100, self._poll_log_queue)

    def _run_pipeline(self) -> None:
        """Background thread: run the full pipeline and feed log queue."""
        try:
            from audio_notes.config_loader import load_config
            from audio_notes.pipeline import process_batch, process_file
            from audio_notes.audio_handler import validate_input

            config_path = self._config_var.get().strip() or None
            cfg = load_config(config_path)

            # Apply GUI overrides
            size = self._model_size_var.get()
            cfg.transcription.model_size = size
            cfg.transcription.model_path = f"./models/whisper/{size}"

            device = self._device_var.get()
            cfg.transcription.device = device
            if device == "cuda" and cfg.transcription.compute_type == "int8":
                cfg.transcription.compute_type = "float16"

            if self._output_dir:
                cfg.output.output_dir = str(self._output_dir)

            language = self._language_var.get()
            lang_override = None if language == "auto" else language

            # Validate
            validate_input(self._input_path)  # type: ignore[arg-type]

            def cb(stage: str = "", message: str = "", **_: Any) -> None:
                self._log_queue.put(f"[{stage.upper():12s}] {message}")

            if self._input_path.is_dir():  # type: ignore[union-attr]
                results = process_batch(
                    self._input_path,  # type: ignore[arg-type]
                    cfg,
                    language_override=lang_override,
                    progress_callback=cb,
                )
                for r in results:
                    if r.get("error"):
                        self._log_queue.put(f"  FAILED  {r['input'].name}: {r['error']}")
                    else:
                        paths = ", ".join(str(p) for p in r["outputs"].values())
                        self._log_queue.put(f"  OK      {r['input'].name}  →  {paths}")
            else:
                result = process_file(
                    self._input_path,  # type: ignore[arg-type]
                    cfg,
                    language_override=lang_override,
                    progress_callback=cb,
                )
                notes = result["notes"]
                self._log_queue.put(f"\nTitle    : {notes.title}")
                self._log_queue.put(f"Language : {notes.detected_language}")
                self._log_queue.put(f"Duration : {notes.duration_str}")
                if notes.quality_warning:
                    self._log_queue.put(f"\n⚠  {notes.quality_warning}")
                self._log_queue.put(f"\nSummary:\n{notes.executive_summary}")
                self._log_queue.put("\nOutput files:")
                for fmt, path in result["outputs"].items():
                    self._log_queue.put(f"  [{fmt.upper():4s}]  {path}")

        except Exception as exc:  # noqa: BLE001
            self._log_queue.put(f"\nERROR: {exc}")
        finally:
            self._log_queue.put_done()

    def _poll_log_queue(self) -> None:
        """Drain the log queue and update the text widget; reschedule if running."""
        msgs = self._log_queue.drain()
        done = False
        for msg in msgs:
            if msg == "\x00DONE\x00":
                done = True
            else:
                self._log(msg)

        if done:
            self._running = False
            self._process_btn.config(state="normal")
            self._status_var.set("Done.")
            self._log("─" * 60)
        else:
            self.root.after(100, self._poll_log_queue)

    # ── Log helper ─────────────────────────────────────────────────────────────

    def _log(self, msg: str) -> None:
        self._log_text.config(state="normal")
        self._log_text.insert(tk.END, msg + "\n")
        self._log_text.see(tk.END)
        self._log_text.config(state="disabled")


# ─── Public entry point ───────────────────────────────────────────────────────

def launch_ui() -> None:
    """Create the Tk root window and run the event loop."""
    root = tk.Tk()

    # Set a reasonable minimum size
    root.minsize(600, 480)

    # Try to set a window icon without crashing if it's unavailable
    try:
        root.iconbitmap(default="")
    except Exception:
        pass

    app = AudioNotesApp(root)  # noqa: F841

    # Graceful close
    def _on_close() -> None:
        if app._running:  # noqa: SLF001
            if not messagebox.askyesno(
                "Processing in progress",
                "A file is still being processed.\nClose anyway?",
            ):
                return
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.mainloop()
