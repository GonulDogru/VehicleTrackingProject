from ultralytics import YOLO

# YOLOv8n modelini yükle (önceden indirdiğimiz yolov8n.pt)
model = YOLO("yolov8n.pt")

model.train(
    data=r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\train.yaml",  # train.yaml dosyanın yolu
    imgsz=640,      # eğitim için görüntü boyutu
    batch=4,
    epochs=10,
    project=r"C:\Users\Gonul\Desktop\VehicleTrackingProject\runs",
    name="yolo_train",
    exist_ok=True
)
