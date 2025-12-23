from ultralytics import YOLO
import cv2

# 🔹 YOLOv8 modelini yükle
model = YOLO("yolov8n.pt")

# 🔹 Video dosyasını seç
cap = cv2.VideoCapture("trafik_kisa2.mp4")

if not cap.isOpened():
    print("Video açılamadı!")
    exit()

# 🔹 Araç sayımı ve sınıflar
vehicle_count = 0
vehicle_classes = ["car", "truck", "bus", "motorcycle"]

# 🔹 Araçları filtreleyen fonksiyon
def filter_vehicle_detections(results, vehicle_classes=vehicle_classes):
    detections = []
    for r in results:
        if not hasattr(r, 'boxes') or len(r.boxes) == 0:
            continue
        for i in range(len(r.boxes)):
            cls = int(r.boxes.cls[i])
            cls_name = r.names[cls]
            if cls_name in vehicle_classes:
                box = r.boxes.xyxy[i]  # [x1, y1, x2, y2]
                detections.append({'class': cls_name, 'box': box})
    return detections

# 🔹 Tekrar sayımı önlemek için
crossed_ids = {}  # {id: last_y} formatında, araç ID'si yerine merkez koordinat
next_id = 0       # Araçlara geçici ID atamak için

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 Frame boyutunu sabitle
    frame_resized = cv2.resize(frame, (1280, 720))
    height, width, _ = frame_resized.shape

    # 🔹 Mavi çizgiyi videoya göre ayarla (frame yüksekliğinin %50’si)
    line_position = int(height * 0.5)
    cv2.line(frame_resized, (0, line_position), (width, line_position), (255, 0, 0), 2)

    # 🔹 Modeli çalıştır (CPU, düşük confidence)
    results = model(frame_resized, device="cpu", verbose=False, conf=0.10)
    detections = filter_vehicle_detections(results)

    # 🔹 Araçları çiz ve say
    for det in detections:
        box = det['box']
        x1, y1, x2, y2 = map(int, box)
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2

        # Geçici ID oluştur
        temp_id = (cx, cy)

        # Araç çizgiyi geçtiyse ve daha önce sayılmadıysa
        if line_position - 5 < cy < line_position + 5:
            if temp_id not in crossed_ids:
                vehicle_count += 1
                crossed_ids[temp_id] = cy

        # Güncel ID koordinatlarını sakla (araç ilerledikçe tekrar sayımı önler)
        crossed_ids[temp_id] = cy

        # Araç kutusunu çiz ve sınıf adını yaz
        cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(frame_resized, det['class'], (x1, y1-5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # 🔹 Sayımı ekrana yaz
    cv2.putText(frame_resized, f"Vehicles: {vehicle_count}", (50, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 2)

    # 🔹 Sonuçları göster
    cv2.imshow("Vehicle Detection", frame_resized)

    # 'q' ile çık
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
