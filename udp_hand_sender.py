"""Sends hand position and pinch data to Unity's WebcamHandSource over UDP."""
import json
import math
import socket
import time
from pathlib import Path

import cv2
import mediapipe as mp

UNITY_ADDR = ("127.0.0.1", 5052)  # must match the port in WebcamHandSource
MODEL = Path(__file__).parent / "resources" / "gesture_recognizer.task"
WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

options = mp.tasks.vision.GestureRecognizerOptions(
    base_options=mp.tasks.BaseOptions(model_asset_path=str(MODEL)),
    running_mode=mp.tasks.vision.RunningMode.VIDEO,
    num_hands=1,
)

sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
cap = cv2.VideoCapture(0)

with mp.tasks.vision.GestureRecognizer.create_from_options(options) as recognizer:
    while cap.isOpened():
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)  # mirror, so moving right moves the sphere right
        h, w, _ = frame.shape
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = recognizer.recognize_for_video(image, time.monotonic_ns() // 1_000_000)

        packet = {"tracked": False, "x": 0.5, "y": 0.5, "size": 0.21, "pinch": 1.0}
        if result.hand_landmarks:
            lm = result.hand_landmarks[0]

            def dist(a, b):  # distance in pixels
                return math.hypot((lm[a].x - lm[b].x) * w, (lm[a].y - lm[b].y) * h)

            palm = max(dist(WRIST, MIDDLE_MCP), 1e-6)
            packet = {
                "tracked": True,
                "x": lm[MIDDLE_MCP].x,
                "y": lm[MIDDLE_MCP].y,
                "size": palm / w,
                "pinch": dist(THUMB_TIP, INDEX_TIP) / palm,
            }
            cv2.circle(frame, (int(packet["x"] * w), int(packet["y"] * h)), 8, (0, 255, 0), -1)
            cv2.putText(frame, f"pinch {packet['pinch']:.2f}", (10, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 0), 2)

        sock.sendto(json.dumps(packet).encode(), UNITY_ADDR)
        cv2.imshow("Hand sender (q to quit)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

cap.release()
cv2.destroyAllWindows()
sock.close()