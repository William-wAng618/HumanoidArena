"""Front-camera video capture for replay/eval runs.

The writer runs a background encoding thread fed by a bounded queue, so the
control loop never blocks on disk I/O and memory stays flat regardless of
episode length. This replaces the older writer that buffered every frame in a
Python list and also dumped each frame as a PNG.
"""

from __future__ import annotations

import logging
import queue
import threading
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)


def resolve_capture_camera(env: Any, preferred: str) -> str | None:
    """Return the camera name to record, falling back when the preferred one is absent."""
    try:
        available = list(env.scene.keys())
    except Exception:
        return None
    if preferred == "world":
        candidates = ("world_camera", "perspective_camera", "front_camera")
    else:
        candidates = ("front_camera", "world_camera", "perspective_camera")
    for name in candidates:
        if name in available:
            return name
    return None


def capture_camera_rgb(env: Any, camera_name: str | None) -> np.ndarray | None:
    """Return one camera frame as uint8 HWC, or None when unavailable."""
    if not camera_name:
        return None
    try:
        if camera_name not in env.scene.keys():
            return None
        rgb = env.scene[camera_name].data.output.get("rgb")
        if rgb is None:
            return None
        frame = rgb[0].detach().cpu().numpy()
        if frame.ndim != 3:
            return None
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        return frame
    except Exception:
        return None


class AsyncEvalVideoWriter:
    """Stream front-camera frames to an MP4 file from a background thread."""

    def __init__(self, path: str, fps: int, *, max_queue_size: int = 128) -> None:
        self.path = Path(path).expanduser()
        self.fps = int(fps)
        self.frame_count = 0
        self.dropped_frames = 0

        self._queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=max_queue_size)
        self._error: Exception | None = None
        self._closed = False
        self._thread = threading.Thread(target=self._worker, name="eval-video-writer", daemon=True)
        self._thread.start()

    def add(self, frame: np.ndarray | None) -> None:
        """Enqueue one frame. Drops the frame when the encoder cannot keep up."""
        if frame is None or self._closed or self._error is not None:
            return
        try:
            self._queue.put_nowait(frame.copy())
        except queue.Full:
            self.dropped_frames += 1

    def _worker(self) -> None:
        writer = None
        try:
            import imageio.v2 as imageio

            self.path.parent.mkdir(parents=True, exist_ok=True)
            writer = imageio.get_writer(str(self.path), fps=self.fps)
            while True:
                frame = self._queue.get()
                if frame is None:
                    break
                writer.append_data(frame)
                self.frame_count += 1
        except Exception as exc:
            self._error = exc
            logger.error("Eval video writer failed (%s): %s", self.path, exc)
        finally:
            if writer is not None:
                try:
                    writer.close()
                except Exception:
                    pass

    def close(self) -> str:
        """Drain the queue, stop the encoder, and return the saved path (or empty)."""
        if self._closed:
            return str(self.path) if self.frame_count > 0 and self._error is None else ""
        self._closed = True

        # Make sure the stop sentinel actually arrives: drop the oldest frames if the
        # encoder is behind, otherwise the worker never terminates and the process
        # exits while imageio is still writing, leaving an unplayable MP4.
        while self._thread.is_alive():
            try:
                self._queue.put(None, timeout=0.5)
                break
            except queue.Full:
                try:
                    self._queue.get_nowait()
                    self.dropped_frames += 1
                except queue.Empty:
                    pass

        self._thread.join(timeout=30.0)
        if self._thread.is_alive():
            logger.error(
                "Eval video writer still running after timeout (%s); file may be incomplete",
                self.path,
            )
            return ""
        if self._error is None and self.frame_count > 0:
            if self.dropped_frames:
                # The caller cannot otherwise tell a complete video from a gapped one.
                logger.warning(
                    "Eval video %s is incomplete: dropped %d of %d frames (encoder fell behind)",
                    self.path,
                    self.dropped_frames,
                    self.frame_count + self.dropped_frames,
                )
            else:
                logger.info("Saved eval video %s (frames=%d)", self.path, self.frame_count)
            return str(self.path)
        logger.warning("No eval video saved (frames=%d, error=%s)", self.frame_count, self._error)
        return ""