# ╔══════════════════════════════════════════════════════╗
# ║ VANIR GESTURE ENGINE — CRASH-PROOF VERSION           ║
# ╚══════════════════════════════════════════════════════╝

import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import mediapipe as mp
import numpy as np
import time
import collections
import threading
from pynput.keyboard import Key, Controller

# ───────────────────────────────────────────────
# PERFORMANCE FIX
# ───────────────────────────────────────────────
cv2.setNumThreads(1)

# ───────────────────────────────────────────────
# CONFIG
# ───────────────────────────────────────────────

CAM_INDEX = 0
FLIP_CAMERA = True
CONFIDENCE = 0.7

# ───────────────────────────────────────────────
# INPUT SYSTEM
# ───────────────────────────────────────────────

class Input:
    def __init__(self):
        self.kb = Controller()

    def tap(self, k):
        self.kb.press(k)
        time.sleep(0.03)
        self.kb.release(k)

    def press(self, k):
        self.kb.press(k)

    def release(self, k):
        try:
            self.kb.release(k)
        except:
            pass

# ───────────────────────────────────────────────
# LIGHT GESTURE MODEL
# ───────────────────────────────────────────────

class Gesture:
    def classify(self, lm, hand):
        if not lm:
            return None

        ix = abs(lm[8].y - lm[6].y)
        speed = abs(lm[0].x - lm[9].x)

        # LEFT HAND
        if hand == "Left":
            if ix < 0.02:
                return "BLOCK"
            if speed > 0.02:
                return "MOVE"
            return None

        # RIGHT HAND
        else:
            if ix < 0.015:
                return "ATTACK"
            if speed > 0.03:
                return "HEAVY"
            return None

# ───────────────────────────────────────────────
# MAIN ENGINE (CRASH PROOF)
# ───────────────────────────────────────────────

class Engine:
    def __init__(self):

        # 🔥 FIXED MEDIAPIPE SETTINGS
        self.mp = mp.solutions.hands
        self.hands = self.mp.Hands(
            static_image_mode=False,
            max_num_hands=1,        # IMPORTANT
            model_complexity=0,     # CRITICAL FIX
            min_detection_confidence=0.6,
            min_tracking_confidence=0.5
        )

        # 🔥 FIXED CAMERA BACKEND
        self.cap = cv2.VideoCapture(CAM_INDEX, cv2.CAP_DSHOW)

        if not self.cap.isOpened():
            print("[ERROR] Camera not found")
            exit()

        self.w, self.h = 640, 480
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.w)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.h)

        self.input = Input()
        self.gesture = Gesture()

        self.running = True
        self.frame_id = 0
        self.last_time = time.time()

        print("[VANIR] CRASH-PROOF ENGINE STARTED")

    def run(self):

        while self.running:

            ret, frame = self.cap.read()

            # 🔥 NEVER CRASH ON FRAME DROP
            if not ret:
                print("[WARN] Frame lost — retrying")
                time.sleep(0.01)
                continue

            if FLIP_CAMERA:
                frame = cv2.flip(frame, 1)

            # 🔥 FRAME SKIP (reduces CPU spike when hand appears)
            self.frame_id += 1
            if self.frame_id % 2 != 0:
                continue

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            # ───── SAFE MEDIA PIPE CALL ─────
            try:
                result = self.hands.process(rgb)
            except Exception as e:
                print("[MP ERROR]", e)
                continue

            # ───── SAFE HAND ACCESS ─────
            if result and result.multi_hand_landmarks and result.multi_handedness:

                for lm, hand in zip(
                    result.multi_hand_landmarks,
                    result.multi_handedness
                ):
                    label = hand.classification[0].label
                    gesture = self.gesture.classify(lm.landmark, label)

                    if gesture == "MOVE":
                        self.input.press("a")

                    elif gesture == "BLOCK":
                        self.input.press(Key.space)

                    elif gesture == "ATTACK":
                        self.input.tap("j")

                    elif gesture == "HEAVY":
                        self.input.tap("l")

            # ───── FPS ─────
            fps = 1 / (time.time() - self.last_time + 1e-6)
            self.last_time = time.time()

            cv2.putText(frame, f"FPS:{int(fps)}",
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 255, 0), 2)

            cv2.imshow("VANIR - CRASH PROOF", frame)

            key = cv2.waitKey(1)
            if key == ord('q'):
                self.running = False

        self.cleanup()

    def cleanup(self):
        self.cap.release()
        self.hands.close()
        cv2.destroyAllWindows()
        print("[VANIR] SAFE SHUTDOWN COMPLETE")

# ───────────────────────────────────────────────
# RUN
# ───────────────────────────────────────────────

if __name__ == "__main__":
    Engine().run()