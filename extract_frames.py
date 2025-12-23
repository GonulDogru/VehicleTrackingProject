import cv2
import os

# 🔹 Video yolu
video_path = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\trafik_kisa2.mp4"
# 🔹 Frame’lerin kaydedileceği klasör
output_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\train\images"
os.makedirs(output_folder, exist_ok=True)  # Klasör yoksa oluşturur

# 🔹 Video aç
cap = cv2.VideoCapture(video_path)
if not cap.isOpened():
    print("Video açılamadı!")
    exit()

count = 0
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 🔹 Frame'i kaydet
    frame_name = os.path.join(output_folder, f"frame_{count:05d}.jpg")
    cv2.imwrite(frame_name, frame)
    count += 1

cap.release()
print(f"Frame çıkarma tamamlandı. Toplam frame: {count}")
