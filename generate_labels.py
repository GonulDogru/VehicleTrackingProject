from ultralytics import YOLO
import os

# 🔹 Önceden eğitilmiş YOLOv8 modeli
model = YOLO("datasets/val/labels/yolov8n.pt")

# 🔹 Frame'lerin bulunduğu klasör
images_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\train\images"

# 🔹 Label'ların kaydedileceği klasör
labels_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\train\labels"
os.makedirs(labels_folder, exist_ok=True)  # klasör yoksa oluşturur

# 🔹 Modeli kullanarak label oluştur
model.predict(
    source=images_folder,
    save_txt=True,        # txt olarak kaydet
    project=labels_folder,
    exist_ok=True
)
