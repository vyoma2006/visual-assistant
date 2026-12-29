from ultralytics import YOLO

model = YOLO("yolo11n.pt")  # downloads automatically the first time
results = model("tests/images/test1.jpg")

for box in results[0].boxes:
    name = model.names[int(box.cls)]
    conf = float(box.conf)
    print(f"{name}: {conf:.2f}")

results[0].save("tests/images/test1_out.jpg")
print("Saved annotated image")