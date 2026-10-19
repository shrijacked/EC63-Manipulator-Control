"""Live USB webcam feed in a viser side panel, with the latest full-size frame kept for capture."""
import threading
import time

import cv2
import numpy as np
import viser

FRAME_WIDTH = 640  # frames are shrunk to this width before going to the browser
CAPTURE_SIZE = (1920, 1080)
FRAME_PERIOD = 1 / 15


class CameraPanel:
    def __init__(self, gui: viser.GuiApi, index: int, crosshair: bool = False):
        self.crosshair = crosshair
        self.frame: np.ndarray | None = None
        self.frame_time = 0.0
        self.enabled = gui.add_checkbox("Show camera", True, hint="Unticking releases the camera; ticking again retries it.")
        self.index = gui.add_number(
            "Camera index", index, min=0, step=1, hint="Try the next index if this shows the wrong camera."
        )
        self.image = gui.add_image(np.zeros((360, FRAME_WIDTH, 3), np.uint8), format="jpeg", jpeg_quality=70)
        self.status = gui.add_markdown("")
        # Opened here because macOS can only ask for camera permission from the main thread.
        threading.Thread(target=self.loop, args=(open_camera(index), index), daemon=True).start()

    def loop(self, cap: cv2.VideoCapture | None, opened: int | None) -> None:
        last_sent = 0.0
        while True:
            wanted = int(self.index.value) if self.enabled.value else None
            self.image.visible = wanted is not None
            if wanted != opened:
                if cap:
                    cap.release()
                cap, opened = (open_camera(wanted), wanted) if wanted is not None else (None, None)
                self.status.content = ""
            if cap is None:
                time.sleep(FRAME_PERIOD)
                continue
            ok, frame = cap.read()
            if not ok:
                # Also covers a camera that never opened. Keeping `opened` waits for a new index or a re-tick.
                self.status.content = f"No picture from camera {opened}. Try another index, or untick and tick to retry."
                cap.release()
                cap = None
                continue
            self.frame, self.frame_time = frame, time.time()
            # Read every frame so none queue up, but only send some: cap.read() blocks at the camera's rate.
            if time.time() - last_sent < FRAME_PERIOD:
                continue
            last_sent = time.time()
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (FRAME_WIDTH, round(h * FRAME_WIDTH / w)), interpolation=cv2.INTER_AREA)
            if self.crosshair:
                draw_crosshair(frame)
            self.image.image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def open_camera(index: int) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAPTURE_SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAPTURE_SIZE[1])
    return cap


def draw_crosshair(frame: np.ndarray) -> None:
    h, w = frame.shape[:2]
    cv2.line(frame, (w // 2 - 20, h // 2), (w // 2 + 20, h // 2), (0, 255, 0), 1)
    cv2.line(frame, (w // 2, h // 2 - 20), (w // 2, h // 2 + 20), (0, 255, 0), 1)
