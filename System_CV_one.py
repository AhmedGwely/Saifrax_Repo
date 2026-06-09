import cv2
import time
import torch
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ================= CPU SETTINGS =================
torch.set_num_threads(3)  # adjust حسب البروسيسور
DEVICE = "cpu"

# ================= LOAD MODEL =================
model = YOLO("best (7).pt")
model.to(DEVICE)

# ================= TRACKER =================
tracker = DeepSort(
    max_age=20,
    n_init=1,
    max_cosine_distance=0.5
)

# ================= VIDEO =================
cap = cv2.VideoCapture("test2.mp4")

# ================= SETTINGS =================
CONF_THRESHOLD = 0.5
FRAME_SKIP = 1   # 🔥 مهم جدًا للـ CPU

# ================= EVENT ENGINE =================
def event_engine(detections_per_frame):
    alerts = []

    for det in detections_per_frame:
        label = det["label"]
        track_id = det["id"]

        if label == "weapon":
            alerts.append(("CRITICAL_WEAPON", track_id))

        elif label == "suspicious-suspect":
            alerts.append(("SUSPICIOUS_ACTIVITY", track_id))

        elif label == "victim":
            alerts.append(("POTENTIAL_VICTIM", track_id))

    return alerts

# ================= MAIN LOOP =================
prev_time = 0
frame_count = 0
tracks = []

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count += 1

    # 🔥 Reduce resolution (BIG speed boost)
    frame = cv2.resize(frame, (640, 384))

    # ================= DETECTION =================
    if frame_count % FRAME_SKIP == 0:

        results = model(frame)[0]

        detections = []

        for box in results.boxes:
            conf = float(box.conf[0])
            if conf < CONF_THRESHOLD:
                continue

            cls_id = int(box.cls[0])
            label = model.names[cls_id]

            x1, y1, x2, y2 = map(int, box.xyxy[0])
            w, h = x2 - x1, y2 - y1

            detections.append(([x1, y1, w, h], conf, label))

        # ================= TRACKING =================
        tracks = tracker.update_tracks(detections, frame=frame)

    # ================= PROCESS TRACKS =================
    frame_detections = []

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id
        l, t, r, b = map(int, track.to_ltrb())

        h_frame, w_frame, _ = frame.shape
        l, t = max(0, l), max(0, t)
        r, b = min(w_frame, r), min(h_frame, b)

        label = "normal-action"

        if frame_count % FRAME_SKIP == 0:
            for det in detections:
                dx, dy, dw, dh = det[0]
                if abs(dx - l) < 20 and abs(dy - t) < 20:
                    label = det[2]
                    break

        frame_detections.append({
            "id": track_id,
            "label": label
        })

        # ================= DRAW ONLY IMPORTANT =================
        if label != "normal-action":

            color = (0, 255, 0)

            if label == "weapon":
                color = (0, 0, 255)
            elif label == "suspicious-suspect":
                color = (0, 255, 255)
            elif label == "victim":
                color = (255, 0, 0)

            cv2.rectangle(frame, (l, t), (r, b), color, 2)

            cv2.putText(
                frame,
                f"ID:{track_id} {label}",
                (l, t - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

    # ================= EVENT ENGINE =================
    alerts = event_engine(frame_detections)

    for i, alert in enumerate(alerts):
        text = f"{alert[0]} - ID {alert[1]}"
        cv2.putText(frame, text, (20, 80 + i * 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        print("🚨 ALERT:", text)

    # ================= FPS =================
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time else 0
    prev_time = curr_time

    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

    # ================= DISPLAY =================
    cv2.imshow("🔥 CPU OPTIMIZED AI SECURITY SYSTEM", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()