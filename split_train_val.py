import os
import shutil
import random

# Frame klasörleri
train_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\train\images"
val_folder = r"C:\Users\Gonul\Desktop\VehicleTrackingProject\datasets\val\images"

# Train klasöründeki tüm frame dosyalarını al
frames = [f for f in os.listdir(train_folder) if f.endswith(".jpg")]
random.shuffle(frames)

# %20 kadarını validation olarak ayır
val_count = int(len(frames) * 0.2)
val_frames = frames[:val_count]

# Dosyaları val klasörüne taşı
for f in val_frames:
    shutil.move(os.path.join(train_folder, f), os.path.join(val_folder, f))

print(f"Toplam frame: {len(frames)}")
print(f"Validation frame sayısı: {len(val_frames)}")
print("Frame ayrımı tamamlandı.")
