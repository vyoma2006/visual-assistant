import sys
sys.path.append(".")

import cv2
from ultralytics import YOLO
from server.detection.position import describe

model = YOLO("yolo11n.pt")
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]
    results = model(frame, conf=0.5, verbose=False)
    annotated = results[0].plot()

    for i, box in enumerate(results[0].boxes):
        name = model.names[int(box.cls)]
        text = describe(name, box.xyxy[0].tolist(), w, h)
        cv2.putText(annotated, text, (10, 30 + 30 * i),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Position test (q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()