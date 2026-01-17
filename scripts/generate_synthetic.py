import os
import cv2
import random
import numpy as np

# ---------------- CONFIG ----------------
NUM_IMAGES = 300
IMG_SIZE = 640
CLASS_ID = 0

BASE_DIR = os.path.dirname(os.path.dirname(__file__))

CUTOUT_DIR = os.path.join(BASE_DIR, "data", "cutouts")
BG_DIR = os.path.join(BASE_DIR, "data", "backgrounds")
OUT_IMG_DIR = os.path.join(BASE_DIR, "data", "synthetic", "images")
OUT_LBL_DIR = os.path.join(BASE_DIR, "data", "synthetic", "labels")

os.makedirs(OUT_IMG_DIR, exist_ok=True)
os.makedirs(OUT_LBL_DIR, exist_ok=True)

# ----------------------------------------

cutouts = [f for f in os.listdir(CUTOUT_DIR) if f.lower().endswith(".png")]
backgrounds = [f for f in os.listdir(BG_DIR) if f.lower().endswith((".jpg", ".png"))]

assert len(cutouts) > 0, "❌ No cutouts found"
assert len(backgrounds) > 0, "❌ No backgrounds found"

print(f"Cutouts: {len(cutouts)} | Backgrounds: {len(backgrounds)}")

for i in range(NUM_IMAGES):
    # ---- Load background ----
    bg = cv2.imread(os.path.join(BG_DIR, random.choice(backgrounds)))
    bg = cv2.resize(bg, (IMG_SIZE, IMG_SIZE))
    bh, bw = bg.shape[:2]

    # ---- Load statue cutout ----
    statue = cv2.imread(
        os.path.join(CUTOUT_DIR, random.choice(cutouts)),
        cv2.IMREAD_UNCHANGED
    )

    sh, sw = statue.shape[:2]

    # ---- Safe scaling ----
    max_scale = min(bw / sw, bh / sh) * 0.8
    scale = random.uniform(0.25, min(0.6, max_scale))

    statue = cv2.resize(statue, (int(sw * scale), int(sh * scale)))
    sh, sw = statue.shape[:2]

    # ---- Safe placement ----
    x_max = max(1, bw - sw)
    y_max = max(1, bh - sh)

    x = random.randint(0, x_max)
    y = random.randint(0, y_max)

    # ---- Alpha blending ----
    alpha = statue[:, :, 3] / 255.0
    for c in range(3):
        bg[y:y+sh, x:x+sw, c] = (
            alpha * statue[:, :, c] +
            (1 - alpha) * bg[y:y+sh, x:x+sw, c]
        )

    # ---- YOLO label ----
    x_c = (x + sw / 2) / bw
    y_c = (y + sh / 2) / bh
    w_n = sw / bw
    h_n = sh / bh

    img_name = f"syn_{i}.jpg"
    lbl_name = f"syn_{i}.txt"

    cv2.imwrite(os.path.join(OUT_IMG_DIR, img_name), bg)

    with open(os.path.join(OUT_LBL_DIR, lbl_name), "w") as f:
        f.write(f"{CLASS_ID} {x_c:.6f} {y_c:.6f} {w_n:.6f} {h_n:.6f}\n")

    if i % 25 == 0:
        print(f"Generated {i}/{NUM_IMAGES}")

print("✅ Synthetic dataset generation COMPLETE")
