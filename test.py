from ultralytics import YOLO

model=YOLO("best.pt")
result=model("Copy of 2025-12-10-15-48-15-181.jpg")
result[0].show()
