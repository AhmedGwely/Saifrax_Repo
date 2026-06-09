import cv2
import time
import threading
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ================= LOAD MODEL ONCE =================
model = YOLO("yolo26s.pt")

# ================= GLOBAL SETTINGS =================
CONF_THRESHOLD = 0.5
IMPORTANT_CLASSES = ["person"]

# ================= CAMERA SOURCES =================
CAMERAS = {
    "cam1": "test1.mp4",
    "cam2": "test2.mp4",
    "cam3": "test3.mp4"
}

# ================= CAMERA WORKER CLASS =================
class CameraWorker:
    def __init__(self, cam_id, source):
        self.cam_id = cam_id
        self.source = source
        self.cap = cv2.VideoCapture(source)

        self.tracker = DeepSort(
            max_age=30,
            n_init=3,
            max_cosine_distance=0.4
        )

        self.prev_time = 0

    def process(self):
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break

            frame = cv2.resize(frame, (960, 540))

            # ================= YOLO =================
            results = model(frame)[0]
            detections = []

            for box in results.boxes:
                conf = float(box.conf[0])
                cls_id = int(box.cls[0])
                label = model.names[cls_id]

                if conf < CONF_THRESHOLD:
                    continue

                if label not in IMPORTANT_CLASSES:
                    continue

                x1, y1, x2, y2 = map(int, box.xyxy[0])
                w = x2 - x1
                h = y2 - y1

                detections.append(([x1, y1, w, h], conf, label))

            # ================= TRACKING =================
            tracks = self.tracker.update_tracks(detections, frame=frame)

            for track in tracks:
                if not track.is_confirmed():
                    continue

                track_id = track.track_id
                l, t, r, b = map(int, track.to_ltrb())

                # clamp
                H, W, _ = frame.shape
                l, t = max(0, l), max(0, t)
                r, b = min(W, r), min(H, b)

                # draw
                cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"{self.cam_id} ID:{track_id}",
                    (l, t - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2
                )

            # ================= FPS =================
            curr_time = time.time()
            fps = 1 / (curr_time - self.prev_time) if self.prev_time else 0
            self.prev_time = curr_time

            cv2.putText(frame, f"FPS {int(fps)}",
                        (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        1,
                        (0, 0, 255),
                        2)

            cv2.imshow(f"Camera: {self.cam_id}", frame)

            if cv2.waitKey(1) & 0xFF == 27:
                break

        self.cap.release()


# ================= START MULTI-CAMERA THREADS =================
workers = []

for cam_id, source in CAMERAS.items():
    worker = CameraWorker(cam_id, source)
    t = threading.Thread(target=worker.process)
    t.start()
    workers.append(t)

# ================= WAIT =================
for t in workers:
    t.join()

cv2.destroyAllWindows()