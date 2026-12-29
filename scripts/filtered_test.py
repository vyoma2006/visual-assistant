import sys
sys.path.append(".")

import cv2
from ultralytics import YOLO
from server.detection.position import describe
from server.detection.filters import keep
from server.detection.smoother import Smoother

model = YOLO("yolo11n.pt")
smoother = Smoother(window=5, needed=3)
cap = cv2.VideoCapture(0)

while True:
    ok, frame = cap.read()
    if not ok:
        break
    h, w = frame.shape[:2]

    # low conf here, because keep() applies the real thresholds
    results = model(frame, conf=0.3, verbose=False)
    annotated = frame.copy()

    kept = []
    for box in results[0].boxes:
        name = model.names[int(box.cls)]
        if keep(name, float(box.conf)):
            kept.append((name, box.xyxy[0].tolist()))
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

    stable = smoother.update([name for name, _ in kept])

    line = 0
    for name, xyxy in kept:
        if name in stable:
            text = describe(name, xyxy, w, h)
            cv2.putText(annotated, text, (10, 30 + 30 * line),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            line += 1

    cv2.imshow("Filtered (q to quit)", annotated)
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
cv2.destroyAllWindows()