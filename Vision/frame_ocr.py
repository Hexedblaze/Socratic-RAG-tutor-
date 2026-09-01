"""
Import and call
from book_scanner import scan_book
text = scan_book()

Install these modules
pip install opencv-python python-dotenv google-genai playsound3 cv2-enumerate-cameras
"""

import os
import time
import platform
import cv2
from dotenv import load_dotenv
from google import genai
from google.genai import types
from playsound3 import playsound
from cv2_enumerate_cameras import enumerate_cameras

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
NOTIF_SOUND = os.path.join(SCRIPT_DIR, "notif.mp3")

load_dotenv()

client = genai.Client(api_key=os.getenv("API_GEMINI"))

MODEL_NAME = "gemini-3.6-flash"
CAMERA_NAME_MATCH = "C130"
WIDTH, HEIGHT, FPS = 1920, 1080, 30

STAGES = ["top", "center", "bottom"]
PROMPT = (
    "3 frames of page (top, center, bottom). Read. Return the exact same text, and for any graphical representations, describe only. All in order from top to down and without markdown"
)

MODEL_CONTEXT_WINDOW = 1_000_000

def _beep():
    playsound(NOTIF_SOUND)


def _backend_for_platform():
    system = platform.system()
    if system == "Windows":
        return cv2.CAP_DSHOW
    if system == "Darwin":
        return cv2.CAP_AVFOUNDATION
    if system == "Linux":
        return cv2.CAP_V4L2
    return cv2.CAP_ANY


def _find_camera_index(name_match=CAMERA_NAME_MATCH):
    cameras = enumerate_cameras(_backend_for_platform())
    if not cameras:
        cameras = enumerate_cameras(cv2.CAP_ANY)
    if not cameras:
        raise RuntimeError("No cameras detected on this system")

    for cam in cameras:
        if name_match.lower() in cam.name.lower():
            print(f"[camera] Matched '{cam.name}' -> index {cam.index}")
            return cam.index

    fallback = cameras[0]
    print(f"[camera] No device matching '{name_match}'; falling back to "
          f"'{fallback.name}' -> index {fallback.index}")
    return fallback.index


def _capture_frames():
    """Opens camera, waits for SPACE to snapshot each of top/center/bottom.
    'q' aborts. Returns list of JPEG-encoded bytes, len == len(STAGES)."""
    if platform.system() == "Linux":
        os.environ.setdefault("QT_QPA_PLATFORM", "xcb")

    device_index = _find_camera_index()
    backend = _backend_for_platform()
    cap = cv2.VideoCapture(device_index, backend)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
    cap.set(cv2.CAP_PROP_FPS, FPS)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera at index {device_index}")

    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or WIDTH
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or HEIGHT
    print(f"[camera] Actual resolution: {actual_w}x{actual_h}")

    for _ in range(5):  # discard stale buffered frames
        cap.read()

    frames = []
    stage_idx = 0

    try:
        while stage_idx < len(STAGES):
            ret, frame = cap.read()
            if not ret:
                raise RuntimeError("[camera] Frame grab failed")

            label = f"Position: {STAGES[stage_idx].upper()} of page - SPACE to capture, q to abort"
            preview = frame.copy()
            cv2.putText(preview, label, (20, 40), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (0, 255, 0), 2)
            cv2.imshow("Book scan", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(' '):
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
                if not ok:
                    raise RuntimeError("[camera] JPEG encode failed")
                frames.append(buf.tobytes())
                _beep()
                print(f"[camera] Captured '{STAGES[stage_idx]}'")
                stage_idx += 1
            elif key == ord('q'):
                raise RuntimeError("[camera] Capture aborted by user")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    return frames


def _transcribe_frames(frame_bytes_list):
    print("[gemini] Sending 3 frames in single request...")

    parts = [
        types.Part.from_bytes(data=fb, mime_type="image/jpeg")
        for fb in frame_bytes_list
    ]
    parts.append(PROMPT)

    chat = client.chats.create(model=MODEL_NAME)
    response = chat.send_message(parts)

    usage = getattr(response, "usage_metadata", None)
    if usage:
        total_used = usage.total_token_count
        remaining_context = max(MODEL_CONTEXT_WINDOW - total_used, 0)
        print(f"[gemini] Tokens used this request: {total_used}")
        print(f"[gemini] Approx. context window remaining: {remaining_context} "
              f"(of {MODEL_CONTEXT_WINDOW})")
    else:
        print("[gemini] Token usage metadata not available in response")

    return response.text


def scan_book():
    """
    Runs the full scan workflow: capture 3 stills -> single Gemini request -> text.
    """
    print("[scan_book] Capture top/center/bottom of page — SPACE per shot, q to abort")
    frames = _capture_frames()
    text = _transcribe_frames(frames)
    return text