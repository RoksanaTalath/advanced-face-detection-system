"""
gui/app.py — Main application window.

Professional dark-themed GUI dashboard built with CustomTkinter.
Layout: fixed left sidebar | main canvas panel | right analytics drawer.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from tkinter import filedialog, messagebox
from typing import Optional

import customtkinter as ctk
import cv2
from PIL import Image, ImageTk
import numpy as np

from src.config.settings import (
    APP_TITLE, APP_VERSION,
    WINDOW_WIDTH, WINDOW_HEIGHT, SIDEBAR_WIDTH,
    SCREENSHOTS_DIR,
)
from src.detection import FaceDetector, WebcamStream
from src.utils import FPSCounter, SessionStats, save_frame, is_valid_image, is_valid_video, get_logger

log = get_logger(__name__)

# ── Theme constants ───────────────────────────────────────────────────────────
_BG        = "#0d0f14"
_SIDEBAR   = "#13151c"
_PANEL     = "#181b24"
_CARD      = "#1e2230"
_ACCENT    = "#00e676"
_ACCENT2   = "#00bcd4"
_WARN      = "#ff6b35"
_TEXT      = "#e8eaf0"
_SUBTEXT   = "#6b7280"
_BORDER    = "#252836"


class _StatCard(ctk.CTkFrame):
    """Small analytics card showing a label + value."""

    def __init__(self, master, title: str, initial: str = "—", **kwargs):
        super().__init__(master, fg_color=_CARD, corner_radius=10, **kwargs)
        ctk.CTkLabel(self, text=title, font=("Courier", 10), text_color=_SUBTEXT).pack(anchor="w", padx=12, pady=(10, 0))
        self._val = ctk.CTkLabel(self, text=initial, font=("Courier", 20, "bold"), text_color=_ACCENT)
        self._val.pack(anchor="w", padx=12, pady=(2, 10))

    def update(self, value: str) -> None:
        self._val.configure(text=value)


class _LogPanel(ctk.CTkFrame):
    """Scrollable detection-history log."""

    def __init__(self, master, **kwargs):
        super().__init__(master, fg_color=_CARD, corner_radius=10, **kwargs)
        ctk.CTkLabel(self, text="DETECTION LOG", font=("Courier", 10, "bold"), text_color=_SUBTEXT).pack(anchor="w", padx=12, pady=(10, 4))
        self._box = ctk.CTkTextbox(self, fg_color=_PANEL, text_color=_TEXT, font=("Courier", 11), state="disabled", corner_radius=6)
        self._box.pack(fill="both", expand=True, padx=8, pady=(0, 8))

    def log(self, msg: str) -> None:
        ts = time.strftime("%H:%M:%S")
        self._box.configure(state="normal")
        self._box.insert("end", f"[{ts}] {msg}\n")
        self._box.see("end")
        self._box.configure(state="disabled")

    def clear(self) -> None:
        self._box.configure(state="normal")
        self._box.delete("1.0", "end")
        self._box.configure(state="disabled")


class _SidebarButton(ctk.CTkButton):
    """Styled sidebar navigation button."""

    def __init__(self, master, text: str, icon: str = "●", **kwargs):
        super().__init__(
            master,
            text=f"  {icon}  {text}",
            anchor="w",
            fg_color="transparent",
            hover_color=_PANEL,
            text_color=_TEXT,
            font=("Courier", 13),
            height=42,
            corner_radius=8,
            border_width=0,
            **kwargs,
        )


class App(ctk.CTk):
    """Main application window — the top-level controller.

    Manages the detector, webcam stream, and all GUI sub-panels.
    """

    def __init__(self) -> None:
        super().__init__()

        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("dark-blue")

        self.title(f"{APP_TITLE}  v{APP_VERSION}")
        self.geometry(f"{WINDOW_WIDTH}x{WINDOW_HEIGHT}")
        self.minsize(900, 600)
        self.configure(fg_color=_BG)

        # ── Core objects ──────────────────────────────
        self._detector  = FaceDetector()
        self._fps       = FPSCounter(window=60)
        self._stats     = SessionStats()
        self._stream: Optional[WebcamStream] = None

        # ── State flags ───────────────────────────────
        self._current_mode: str = "webcam"   # "webcam" | "image" | "video"
        self._webcam_active: bool = False
        self._detection_on: bool = True
        self._fullscreen: bool = False

        # ── Current frame (for screenshot) ───────────
        self._current_frame: Optional[np.ndarray] = None

        # ── Build UI ──────────────────────────────────
        self._build_layout()
        self._bind_shortcuts()

        self.protocol("WM_DELETE_WINDOW", self._on_close)
        log.info("Application window ready.")

    # ══════════════════════════════════════════════
    # Layout construction
    # ══════════════════════════════════════════════

    def _build_layout(self) -> None:
        self.grid_columnconfigure(1, weight=1)
        self.grid_rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_main_panel()
        self._build_right_drawer()

    def _build_sidebar(self) -> None:
        """Left sidebar: logo, navigation, controls."""
        sb = ctk.CTkFrame(self, width=SIDEBAR_WIDTH, fg_color=_SIDEBAR, corner_radius=0)
        sb.grid(row=0, column=0, sticky="ns")
        sb.grid_propagate(False)

        # ── Logo ──────────────────────────────────────
        logo_frame = ctk.CTkFrame(sb, fg_color="transparent")
        logo_frame.pack(fill="x", padx=16, pady=(20, 8))

        ctk.CTkLabel(
            logo_frame,
            text="◈ FACE AI",
            font=("Courier", 20, "bold"),
            text_color=_ACCENT,
        ).pack(anchor="w")
        ctk.CTkLabel(
            logo_frame,
            text="Detection System",
            font=("Courier", 10),
            text_color=_SUBTEXT,
        ).pack(anchor="w")

        ctk.CTkFrame(sb, height=1, fg_color=_BORDER).pack(fill="x", padx=16, pady=12)

        # ── Mode buttons ──────────────────────────────
        ctk.CTkLabel(sb, text="INPUT SOURCE", font=("Courier", 9), text_color=_SUBTEXT).pack(anchor="w", padx=20, pady=(0, 4))

        _SidebarButton(sb, "Live Webcam",  "◉", command=lambda: self._switch_mode("webcam")).pack(fill="x", padx=12, pady=2)
        _SidebarButton(sb, "Image File",   "◈", command=lambda: self._switch_mode("image")).pack(fill="x", padx=12, pady=2)
        _SidebarButton(sb, "Video File",   "▶", command=lambda: self._switch_mode("video")).pack(fill="x", padx=12, pady=2)

        ctk.CTkFrame(sb, height=1, fg_color=_BORDER).pack(fill="x", padx=16, pady=12)

        # ── Detection controls ────────────────────────
        ctk.CTkLabel(sb, text="CONTROLS", font=("Courier", 9), text_color=_SUBTEXT).pack(anchor="w", padx=20, pady=(0, 4))

        self._btn_start = ctk.CTkButton(
            sb, text="▶  START WEBCAM",
            fg_color=_ACCENT, text_color="#000", hover_color="#00c853",
            font=("Courier", 12, "bold"), height=40, corner_radius=8,
            command=self._start_webcam,
        )
        self._btn_start.pack(fill="x", padx=12, pady=4)

        self._btn_stop = ctk.CTkButton(
            sb, text="■  STOP WEBCAM",
            fg_color=_CARD, text_color=_TEXT, hover_color=_WARN,
            font=("Courier", 12), height=40, corner_radius=8,
            command=self._stop_webcam, state="disabled",
        )
        self._btn_stop.pack(fill="x", padx=12, pady=4)

        ctk.CTkFrame(sb, height=1, fg_color=_BORDER).pack(fill="x", padx=16, pady=12)

        # ── Toggles ───────────────────────────────────
        ctk.CTkLabel(sb, text="OPTIONS", font=("Courier", 9), text_color=_SUBTEXT).pack(anchor="w", padx=20, pady=(0, 4))

        self._toggle_detect = self._make_toggle(sb, "Detection ON", True, self._on_toggle_detect)
        self._toggle_blur   = self._make_toggle(sb, "Blur Faces", False, self._on_toggle_blur)

        ctk.CTkFrame(sb, height=1, fg_color=_BORDER).pack(fill="x", padx=16, pady=12)

        # ── Sensitivity slider ────────────────────────
        ctk.CTkLabel(sb, text="SENSITIVITY", font=("Courier", 9), text_color=_SUBTEXT).pack(anchor="w", padx=20)
        self._slider_neighbors = ctk.CTkSlider(
            sb, from_=1, to=10, number_of_steps=9,
            button_color=_ACCENT, progress_color=_ACCENT,
            command=self._on_slider_change,
        )
        self._slider_neighbors.set(5)
        self._slider_neighbors.pack(fill="x", padx=16, pady=6)
        self._lbl_sensitivity = ctk.CTkLabel(sb, text="min_neighbors = 5", font=("Courier", 10), text_color=_SUBTEXT)
        self._lbl_sensitivity.pack(anchor="center")

        ctk.CTkFrame(sb, height=1, fg_color=_BORDER).pack(fill="x", padx=16, pady=12)

        # ── Action buttons ────────────────────────────
        ctk.CTkLabel(sb, text="ACTIONS", font=("Courier", 9), text_color=_SUBTEXT).pack(anchor="w", padx=20, pady=(0, 4))

        _SidebarButton(sb, "Screenshot  [S]", "📷", command=self._take_screenshot).pack(fill="x", padx=12, pady=2)
        _SidebarButton(sb, "Reset Stats  [R]", "↺", command=self._reset_stats).pack(fill="x", padx=12, pady=2)
        _SidebarButton(sb, "Clear Log",  "✕", command=self._clear_log).pack(fill="x", padx=12, pady=2)
        _SidebarButton(sb, "Fullscreen [F]", "⛶", command=self._toggle_fullscreen).pack(fill="x", padx=12, pady=2)

        # ── Status indicator ──────────────────────────
        self._status_dot = ctk.CTkLabel(sb, text="● IDLE", font=("Courier", 11, "bold"), text_color=_SUBTEXT)
        self._status_dot.pack(side="bottom", pady=16)

    def _make_toggle(self, parent, label: str, default: bool, command) -> ctk.CTkSwitch:
        frame = ctk.CTkFrame(parent, fg_color="transparent")
        frame.pack(fill="x", padx=16, pady=3)
        sw = ctk.CTkSwitch(
            frame, text=label,
            font=("Courier", 11), text_color=_TEXT,
            button_color=_ACCENT, progress_color="#004d25",
            command=command,
        )
        sw.pack(anchor="w")
        if default:
            sw.select()
        return sw

    def _build_main_panel(self) -> None:
        """Centre panel: canvas + status bar."""
        main = ctk.CTkFrame(self, fg_color=_PANEL, corner_radius=0)
        main.grid(row=0, column=1, sticky="nsew")
        main.grid_rowconfigure(0, weight=1)
        main.grid_columnconfigure(0, weight=1)

        # ── Canvas ────────────────────────────────────
        self._canvas_frame = ctk.CTkFrame(main, fg_color=_BG, corner_radius=12)
        self._canvas_frame.grid(row=0, column=0, sticky="nsew", padx=16, pady=(16, 8))
        self._canvas_frame.grid_rowconfigure(0, weight=1)
        self._canvas_frame.grid_columnconfigure(0, weight=1)

        self._canvas = ctk.CTkLabel(
            self._canvas_frame,
            text="NO SIGNAL\n\nSelect a source from the sidebar\nor press [W] to start webcam",
            font=("Courier", 16),
            text_color=_SUBTEXT,
            fg_color=_BG,
            corner_radius=12,
        )
        self._canvas.grid(row=0, column=0, sticky="nsew")

        # ── Status bar ────────────────────────────────
        bar = ctk.CTkFrame(main, fg_color=_CARD, corner_radius=8, height=36)
        bar.grid(row=1, column=0, sticky="ew", padx=16, pady=(0, 12))
        bar.grid_propagate(False)
        bar.grid_columnconfigure(0, weight=1)

        self._lbl_mode   = ctk.CTkLabel(bar, text="MODE: —",      font=("Courier", 10), text_color=_SUBTEXT)
        self._lbl_fps    = ctk.CTkLabel(bar, text="FPS: —",        font=("Courier", 10), text_color=_ACCENT)
        self._lbl_faces  = ctk.CTkLabel(bar, text="FACES: 0",      font=("Courier", 10), text_color=_ACCENT2)
        self._lbl_res    = ctk.CTkLabel(bar, text="RES: —",        font=("Courier", 10), text_color=_SUBTEXT)

        for i, lbl in enumerate((self._lbl_mode, self._lbl_fps, self._lbl_faces, self._lbl_res)):
            lbl.grid(row=0, column=i, padx=20, pady=6)

        # ── Progress bar (for video processing) ───────
        self._progress = ctk.CTkProgressBar(main, fg_color=_CARD, progress_color=_ACCENT, height=4, corner_radius=2)
        self._progress.grid(row=2, column=0, sticky="ew", padx=16, pady=(0, 4))
        self._progress.set(0)
        self._progress.grid_remove()

    def _build_right_drawer(self) -> None:
        """Right drawer: analytics cards + log."""
        drawer = ctk.CTkFrame(self, width=220, fg_color=_SIDEBAR, corner_radius=0)
        drawer.grid(row=0, column=2, sticky="ns")
        drawer.grid_propagate(False)

        ctk.CTkLabel(drawer, text="ANALYTICS", font=("Courier", 11, "bold"), text_color=_SUBTEXT).pack(anchor="w", padx=16, pady=(20, 8))

        self._card_faces   = _StatCard(drawer, "FACES NOW");    self._card_faces.pack(fill="x", padx=12, pady=4)
        self._card_total   = _StatCard(drawer, "TOTAL FACES");  self._card_total.pack(fill="x", padx=12, pady=4)
        self._card_peak    = _StatCard(drawer, "PEAK FACES");   self._card_peak.pack(fill="x", padx=12, pady=4)
        self._card_frames  = _StatCard(drawer, "FRAMES");       self._card_frames.pack(fill="x", padx=12, pady=4)
        self._card_rate    = _StatCard(drawer, "DETECT RATE");  self._card_rate.pack(fill="x", padx=12, pady=4)
        self._card_session = _StatCard(drawer, "SESSION");      self._card_session.pack(fill="x", padx=12, pady=4)

        ctk.CTkFrame(drawer, height=1, fg_color=_BORDER).pack(fill="x", padx=12, pady=10)

        self._log_panel = _LogPanel(drawer)
        self._log_panel.pack(fill="both", expand=True, padx=12, pady=(0, 12))

    # ══════════════════════════════════════════════
    # Keyboard shortcuts
    # ══════════════════════════════════════════════

    def _bind_shortcuts(self) -> None:
        self.bind("<w>",        lambda _: self._start_webcam())
        self.bind("<W>",        lambda _: self._start_webcam())
        self.bind("<Escape>",   lambda _: self._stop_webcam())
        self.bind("<s>",        lambda _: self._take_screenshot())
        self.bind("<S>",        lambda _: self._take_screenshot())
        self.bind("<r>",        lambda _: self._reset_stats())
        self.bind("<R>",        lambda _: self._reset_stats())
        self.bind("<f>",        lambda _: self._toggle_fullscreen())
        self.bind("<F>",        lambda _: self._toggle_fullscreen())
        self.bind("<d>",        lambda _: self._on_toggle_detect())
        self.bind("<D>",        lambda _: self._on_toggle_detect())

    # ══════════════════════════════════════════════
    # Mode switching
    # ══════════════════════════════════════════════

    def _switch_mode(self, mode: str) -> None:
        self._stop_webcam()
        self._current_mode = mode
        self._lbl_mode.configure(text=f"MODE: {mode.upper()}")
        self._log_panel.log(f"Switched to {mode.upper()} mode")
        log.info("Mode switched → %s", mode)

        if mode == "image":
            self._open_image()
        elif mode == "video":
            self._open_video()

    # ══════════════════════════════════════════════
    # Webcam
    # ══════════════════════════════════════════════

    def _start_webcam(self) -> None:
        if self._webcam_active:
            return
        self._switch_mode("webcam") if self._current_mode != "webcam" else None
        try:
            self._stream = WebcamStream(on_frame=self._on_webcam_frame, on_error=self._on_webcam_error)
            self._stream.start()
            self._webcam_active = True
            self._btn_start.configure(state="disabled")
            self._btn_stop.configure(state="normal")
            self._status_dot.configure(text="● LIVE", text_color=_ACCENT)
            self._log_panel.log("Webcam started")
            log.info("Webcam stream started.")
        except RuntimeError as exc:
            self._log_panel.log(f"ERROR: {exc}")
            messagebox.showerror("Webcam Error", str(exc))

    def _stop_webcam(self) -> None:
        if not self._webcam_active:
            return
        self._stream.stop()
        self._webcam_active = False
        self._btn_start.configure(state="normal")
        self._btn_stop.configure(state="disabled")
        self._status_dot.configure(text="● IDLE", text_color=_SUBTEXT)
        self._log_panel.log("Webcam stopped")
        self._reset_canvas_label()
        log.info("Webcam stream stopped.")

    def _on_webcam_frame(self, frame: np.ndarray) -> None:
        """Called from the webcam processor thread for each captured frame."""
        fps = self._fps.tick()
        result = self._detector.detect(frame)
        self._current_frame = result.annotated_frame

        self._stats.record(result.face_count, fps, "webcam")

        # Schedule UI update on the main thread
        self.after(0, self._update_ui, result.annotated_frame, result.face_count, fps)

    def _on_webcam_error(self, exc: Exception) -> None:
        self.after(0, lambda: messagebox.showerror("Webcam Error", str(exc)))
        self.after(0, self._stop_webcam)

    # ══════════════════════════════════════════════
    # Image
    # ══════════════════════════════════════════════

    def _open_image(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Image",
            filetypes=[("Image files", "*.jpg *.jpeg *.png *.bmp *.tiff *.webp"), ("All files", "*.*")],
        )
        if not path:
            return
        if not is_valid_image(path):
            messagebox.showerror("Error", "Invalid or unsupported image file.")
            return

        self._log_panel.log(f"Loading image: {Path(path).name}")
        try:
            result = self._detector.detect_image(path)
            self._current_frame = result.annotated_frame
            h, w = result.annotated_frame.shape[:2]
            self._stats.record(result.face_count, 0, "image")
            self._update_ui(result.annotated_frame, result.face_count, 0)
            self._lbl_res.configure(text=f"RES: {w}×{h}")
            self._log_panel.log(f"Detected {result.face_count} face(s)")
            self._status_dot.configure(text="● IMAGE", text_color=_ACCENT2)
        except Exception as exc:  # noqa: BLE001
            log.exception("Image detection failed: %s", exc)
            messagebox.showerror("Detection Error", str(exc))

    # ══════════════════════════════════════════════
    # Video
    # ══════════════════════════════════════════════

    def _open_video(self) -> None:
        path = filedialog.askopenfilename(
            title="Open Video",
            filetypes=[("Video files", "*.mp4 *.avi *.mov *.mkv *.flv *.wmv"), ("All files", "*.*")],
        )
        if not path:
            return
        if not is_valid_video(path):
            messagebox.showerror("Error", "Invalid or unsupported video file.")
            return

        save = messagebox.askyesno("Save Output", "Save annotated video to disk?")
        out_path = None
        if save:
            out_path = filedialog.asksaveasfilename(
                defaultextension=".mp4",
                filetypes=[("MP4 video", "*.mp4")],
                initialfile="annotated_output.mp4",
            )

        self._progress.grid()
        self._progress.set(0)
        self._log_panel.log(f"Processing video: {Path(path).name}")
        self._status_dot.configure(text="● PROCESSING", text_color=_WARN)

        threading.Thread(
            target=self._run_video_processing,
            args=(path, out_path),
            daemon=True,
        ).start()

    def _run_video_processing(self, path: str, out_path: Optional[str]) -> None:
        def on_progress(done: int, total: int) -> None:
            pct = done / max(total, 1)
            self.after(0, self._progress.set, pct)

        try:
            summary = self._detector.process_video(path, out_path, progress_cb=on_progress)
            self.after(0, self._on_video_done, summary, out_path)
        except Exception as exc:  # noqa: BLE001
            log.exception("Video processing error: %s", exc)
            self.after(0, lambda: messagebox.showerror("Video Error", str(exc)))
            self.after(0, self._progress.grid_remove)

    def _on_video_done(self, summary: dict, out_path: Optional[str]) -> None:
        self._progress.set(1.0)
        self._progress.grid_remove()
        self._status_dot.configure(text="● DONE", text_color=_ACCENT)
        self._log_panel.log(
            f"Video done — {summary['total_frames']} frames, "
            f"{summary['faces_detected']} faces total"
        )
        msg = (
            f"Processing complete!\n\n"
            f"Frames processed : {summary['total_frames']}\n"
            f"Total faces      : {summary['faces_detected']}\n"
            f"Avg per frame    : {summary['avg_faces_per_frame']}"
        )
        if out_path:
            msg += f"\n\nOutput saved to:\n{out_path}"
        messagebox.showinfo("Video Complete", msg)

    # ══════════════════════════════════════════════
    # UI updates (always called on main thread)
    # ══════════════════════════════════════════════

    def _update_ui(self, frame: np.ndarray, face_count: int, fps: float) -> None:
        """Render *frame* on the canvas and refresh all stats widgets."""
        self._display_frame(frame)

        # Status bar
        self._lbl_fps.configure(text=f"FPS: {fps:.1f}")
        self._lbl_faces.configure(text=f"FACES: {face_count}")
        h, w = frame.shape[:2]
        self._lbl_res.configure(text=f"RES: {w}×{h}")

        # Analytics cards
        s = self._stats.summary_dict()
        self._card_faces.update(str(face_count))
        self._card_total.update(str(s["total_faces"]))
        self._card_peak.update(str(s["peak_faces"]))
        self._card_frames.update(str(s["total_frames"]))
        self._card_rate.update(f"{s['detection_rate_pct']}%")
        dur = int(s["session_duration_s"])
        self._card_session.update(f"{dur//60:02d}:{dur%60:02d}")

    def _display_frame(self, frame: np.ndarray) -> None:
        """Convert an OpenCV BGR frame to a Tk image and show it."""
        canvas_w = self._canvas_frame.winfo_width()  or WINDOW_WIDTH - SIDEBAR_WIDTH - 240
        canvas_h = self._canvas_frame.winfo_height() or WINDOW_HEIGHT - 60

        h, w = frame.shape[:2]
        ratio = min(canvas_w / w, canvas_h / h, 1.0)
        new_w, new_h = int(w * ratio), int(h * ratio)

        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        pil = Image.fromarray(rgb).resize((new_w, new_h), Image.LANCZOS)
        img = ctk.CTkImage(light_image=pil, dark_image=pil, size=(new_w, new_h))

        self._canvas.configure(image=img, text="")
        self._canvas._image = img   # prevent GC

    def _reset_canvas_label(self) -> None:
        self._canvas.configure(
            image=None,
            text="NO SIGNAL\n\nSelect a source from the sidebar\nor press [W] to start webcam",
        )

    # ══════════════════════════════════════════════
    # Toggle handlers
    # ══════════════════════════════════════════════

    def _on_toggle_detect(self) -> None:
        enabled = self._toggle_detect.get()
        self._detector.detection_enabled = bool(enabled)
        self._log_panel.log(f"Detection {'ON' if enabled else 'OFF'}")

    def _on_toggle_blur(self) -> None:
        enabled = self._toggle_blur.get()
        self._detector.blur_faces = bool(enabled)
        self._log_panel.log(f"Face blur {'ON' if enabled else 'OFF'}")

    def _on_slider_change(self, value: float) -> None:
        n = int(value)
        self._detector.update_params(min_neighbors=n)
        self._lbl_sensitivity.configure(text=f"min_neighbors = {n}")

    # ══════════════════════════════════════════════
    # Actions
    # ══════════════════════════════════════════════

    def _take_screenshot(self) -> None:
        if self._current_frame is None:
            self._log_panel.log("Screenshot: no active frame")
            return
        try:
            dest = save_frame(self._current_frame, prefix="screenshot")
            self._log_panel.log(f"Screenshot saved → {dest.name}")
            log.info("Screenshot saved: %s", dest)
        except IOError as exc:
            messagebox.showerror("Screenshot Error", str(exc))

    def _reset_stats(self) -> None:
        self._stats.reset()
        self._fps.reset()
        self._log_panel.log("Statistics reset")

    def _clear_log(self) -> None:
        self._log_panel.clear()

    def _toggle_fullscreen(self) -> None:
        self._fullscreen = not self._fullscreen
        self.attributes("-fullscreen", self._fullscreen)

    # ══════════════════════════════════════════════
    # Lifecycle
    # ══════════════════════════════════════════════

    def _on_close(self) -> None:
        log.info("Shutting down …")
        self._stop_webcam()
        self.destroy()

    def run(self) -> None:
        """Start the Tkinter event loop."""
        log.info("Entering main event loop.")
        self.mainloop()
