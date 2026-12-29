from ultralytics import YOLOWorld

model = YOLOWorld("yolov8s-worldv2.pt")
model.set_classes(["window", "door", "chair", "person"])

for conf in [0.2, 0.1, 0.05]:
    results = model("tests/images/test1.jpg", conf=conf, verbose=False)
    print(f"--- conf={conf}: {len(results[0].boxes)} detections")
    for box in results[0].boxes:
        print("  ", model.names[int(box.cls)], round(float(box.conf), 2))
    results[0].save(f"tests/images/test1_world_{conf}.jpg")
