from ultralytics import YOLO
import cv2
import numpy as np
from sort import Sort

# =========================
# MODEL (KENDİ EĞİTTİĞİN)
# =========================
model = YOLO(
    r"runs\detect\vehicle_tracking_cpu2\vehicle_training\weights\best.pt"
)

# =========================
# VIDEO
# =========================
video_path = "trafik_kisa2.mp4"
cap = cv2.VideoCapture(video_path)

if not cap.isOpened():
    print("❌ Video açılamadı")
    exit()

# =========================
# SORT TRACKER (ID ÜRETİR)
# =========================
tracker = Sort(
    max_age=20,
    min_hits=3,
    iou_threshold=0.3
)

# =========================
# SAYIM AYARLARI
# =========================
line_y = 300
vehicle_count = 0
counted_ids = set()

VEHICLE_CLASSES = ["car", "bus", "truck", "motorcycle"]

# =========================
# ANA DÖNGÜ
# =========================
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Hız için küçült
    frame = cv2.resize(frame, (640, 360))

    detections = []

    # YOLO TESPİT
    results = model(frame, device="cpu", verbose=False)

    for r in results:
        for box in r.boxes:
            cls = int(box.cls[0])
            class_name = model.names[cls].lower()
            conf = float(box.conf[0])

            if class_name in VEHICLE_CLASSES and conf > 0.4:
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                detections.append([x1, y1, x2, y2, conf])

    # =========================
    # TRACKING (ID OLUŞUR)
    # =========================
    if len(detections) > 0:
        tracks = tracker.update(np.array(detections))
    else:
        tracks = []

    # =========================
    # ÇİZ & SAY
    # =========================
    for track in tracks:
        x1, y1, x2, y2, track_id = map(int, track)

        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Kutu + ID
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        cv2.putText(
            frame,
            f"ID {track_id}",
            (x1, y1 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (255, 255, 255),
            2
        )

        # Çizgiyi geçtiyse (ID’ye göre)
        if abs(cy - line_y) < 5:
            if track_id not in counted_ids:
                vehicle_count += 1
                counted_ids.add(track_id)

    # =========================
    # ÇİZGİ + SAYAÇ
    # =========================
    cv2.line(
        frame,
        (0, line_y),
        (frame.shape[1], line_y),
        (255, 0, 0),
        2
    )

    cv2.putText(
        frame,
        f"Vehicle Count: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        3
    )

    cv2.imshow("Vehicle Detection & Counting (YOLOv8)", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()

print("Toplam Araç Sayısı:", vehicle_count)
