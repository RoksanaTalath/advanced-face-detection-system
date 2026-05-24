# Architecture Overview

## Design Philosophy

The AI Face Detection System follows a **layered, modular architecture** that separates concerns cleanly:

```
Presentation Layer  →  src/gui/
Business Logic      →  src/detection/
Infrastructure      →  src/utils/
Configuration       →  src/config/
```

---

## Component Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                     GUI Layer  (Tkinter)                     │
│                                                             │
│  ┌──────────┐   ┌─────────────┐   ┌───────────────────┐   │
│  │ Sidebar  │   │  Canvas     │   │  Analytics Drawer │   │
│  │ Controls │   │  Display    │   │  Stats + Log      │   │
│  └──────────┘   └─────────────┘   └───────────────────┘   │
└───────────────────────┬─────────────────────────────────────┘
                        │ calls
┌───────────────────────▼─────────────────────────────────────┐
│                  Detection Layer                              │
│                                                             │
│  ┌──────────────────────────┐  ┌───────────────────────┐   │
│  │     FaceDetector         │  │     WebcamStream       │   │
│  │  (Haar Cascade Engine)   │  │  (Threaded I/O)        │   │
│  └──────────────────────────┘  └───────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────┐
│                  Utilities Layer                              │
│                                                             │
│  FPSCounter    SessionStats    FileUtils    Logger          │
└─────────────────────────────────────────────────────────────┘
                        │
┌───────────────────────▼─────────────────────────────────────┐
│               Configuration Layer                            │
│                  settings.py  (single source of truth)      │
└─────────────────────────────────────────────────────────────┘
```

---

## Threading Model

```
Main Thread (Tkinter)
    │
    ├── WebcamStream.start()
    │       │
    │       ├── Thread: WebcamReader  ──► cv2.VideoCapture ──► Queue
    │       │
    │       └── Thread: WebcamProcessor ◄── Queue
    │                       │
    │                       └── on_frame(frame)
    │                               │
    │                               └── self.after(0, _update_ui)
    │                                       │
    │                                       └── (back on main thread)
    │
    └── Video processing thread (separate, daemon)
```

**Key principle:** OpenCV capture runs in background threads; all Tkinter widget
updates are marshalled back to the main thread via `root.after(0, ...)`.

---

## Data Flow — Webcam Mode

```
Camera HW
  └─► cv2.VideoCapture.read()         [WebcamReader thread]
        └─► queue.put(frame)
              └─► queue.get(frame)    [WebcamProcessor thread]
                    └─► FaceDetector.detect(frame)
                          ├─► Haar Cascade detectMultiScale()
                          ├─► Render bounding boxes
                          └─► DetectionResult(annotated_frame, faces, count)
                                └─► App.after(0, _update_ui)
                                      ├─► Display on CTkLabel canvas
                                      ├─► Update status bar
                                      └─► Update analytics cards
```

---

## Key Design Decisions

| Decision | Rationale |
|---|---|
| `queue.Queue(maxsize=2)` | Minimal buffer prevents stale frames; drops oldest on overflow |
| `DETECTION_RESIZE_WIDTH=640` | Haar Cascade runs on downscaled frame for speed; coords mapped back |
| `cv2.equalizeHist()` | Normalises contrast before cascade, improves detection in varied lighting |
| `FaceDetector` stateless for detection | Each `detect()` call is independent; safe to call from any thread |
| `settings.py` as single config source | One place to tune all constants; no scattered magic numbers |
| `SessionStats` + `FPSCounter` separated | Clean SRP; stats can be reset independently of the FPS window |
