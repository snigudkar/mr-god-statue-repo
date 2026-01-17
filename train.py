import ultralytics
from ultralytics import YOLO

model=YOLO("yolov8n.yaml")

model.train(data="conf.yaml",epochs=50)