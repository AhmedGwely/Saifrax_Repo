import cv2
import time
from ultralytics import YOLO
from deep_sort_realtime.deepsort_tracker import DeepSort

# ================= LOAD MODEL =================
model = YOLO("yolo26s.pt")  # your trained / pretrained YOLO model

# ================= INIT TRACKER =================
tracker = DeepSort(
    max_age=30,
    n_init=3,
    nms_max_overlap=1.0,
    max_cosine_distance=0.4
)

# ================= VIDEO SOURCE =================
cap = cv2.VideoCapture("test2.mp4")  # or 0 for webcam

# ================= SETTINGS =================
CONF_THRESHOLD = 0.5
IMPORTANT_CLASSES = ["person"]  # track only people (security mode)

# ================= FPS =================
prev_time = 0

# ================= MAIN LOOP =================
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.resize(frame, (1280, 720))

    # ================= YOLO DETECTION =================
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

        # YOLO bbox: x1, y1, x2, y2
        x1, y1, x2, y2 = map(int, box.xyxy[0])

        w = x2 - x1
        h = y2 - y1

        # DeepSORT format: [x, y, w, h]
        detections.append(([x1, y1, w, h], conf, label))

    # ================= TRACKING =================
    tracks = tracker.update_tracks(detections, frame=frame)

    for track in tracks:
        if not track.is_confirmed():
            continue

        track_id = track.track_id

        # FIXED: DeepSORT returns LTRB (left, top, right, bottom)
        l, t, r, b = map(int, track.to_ltrb())

        # Clamp to frame size (IMPORTANT for production stability)
        h, w, _ = frame.shape

        l = max(0, l)
        t = max(0, t)
        r = min(w, r)
        b = min(h, b)

        # ================= DRAW BOX =================
        cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)

        # ================= DRAW ID =================
        cv2.putText(
            frame,
            f"ID: {track_id}",
            (l, t - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # ================= FPS CALC =================
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time

    cv2.putText(
        frame,
        f"FPS: {int(fps)}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    # ================= DISPLAY =================
    cv2.imshow("AI Security Tracking System", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC to exit
        break

cap.release()
cv2.destroyAllWindows()