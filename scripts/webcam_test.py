import time
import cv2
from ultralytics import YOLO

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

prev = time.time()
while True:
    ok, frame = cap.read()
    if not ok:
        print("Could not read from camera")
        break

    results = model(frame, conf=0.5, verbose=False)
    annotated = results[0].plot()

    now = time.time()
    fps = 1 / (now - prev)
    prev = now
    cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

    cv2.imshow("Detection (press q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()