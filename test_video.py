import cv2

cap = cv2.VideoCapture("trafik_kisa2.mp4")
ret, frame = cap.read()
print("Video açıldı mı?", ret)
cap.release()
