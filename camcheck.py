import cv2

print("Scanning camera indices...")
for i in range(5):
    cap = cv2.VideoCapture(i)
    if cap.isOpened():
        print(f"Camera index {i} = AVAILABLE")
    else:
        print(f"Camera index {i} = ❌")
    cap.release()