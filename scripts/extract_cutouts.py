import os
import cv2
import torch
import numpy as np
from segment_anything import sam_model_registry, SamPredictor

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

BASE = os.path.dirname(os.path.dirname(__file__))
IMG_DIR = os.path.join(BASE, "data/images")
CUTOUT_DIR = os.path.join(BASE, "data/cutouts")

os.makedirs(CUTOUT_DIR, exist_ok=True)

sam = sam_model_registry["vit_b"](checkpoint=os.path.join(BASE, "sam_vit_b_01ec64.pth"))
sam.to(DEVICE)
predictor = SamPredictor(sam)

saved, failed = 0, 0

for img_name in os.listdir(IMG_DIR):
    if not img_name.lower().endswith((".jpg", ".png")):
        continue

    img_path = os.path.join(IMG_DIR, img_name)
    image = cv2.imread(img_path)
    if image is None:
        continue

    h, w = image.shape[:2]
    predictor.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    # Use multiple center-ish points for robustness
    points = np.array([
        [w//2, h//2],
        [w//2, h//3],
        [w//2, 2*h//3]
    ])
    labels = np.array([1, 1, 1])

    masks, scores, _ = predictor.predict(
        point_coords=points,
        point_labels=labels,
        multimask_output=True
    )

    if masks is None or len(masks) == 0:
        print(f"❌ No mask: {img_name}")
        failed += 1
        continue

    mask = masks[np.argmax(scores)]
    if mask.sum() < 500:
        print(f"❌ Weak mask: {img_name}")
        failed += 1
        continue

    rgba = np.dstack([image, (mask * 255).astype(np.uint8)])
    out_name = img_name.rsplit(".", 1)[0] + ".png"
    cv2.imwrite(os.path.join(CUTOUT_DIR, out_name), rgba)
    saved += 1
    print(f"✅ Saved cutout: {img_name}")

print(f"\nDONE → Saved: {saved}, Failed: {failed}")
