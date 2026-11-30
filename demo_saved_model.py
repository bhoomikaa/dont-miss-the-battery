# %% [markdown]
# # Don't Miss the Battery: quick demo with the saved models
# **Group 3 (Bhavyasree Kondi, Bhoomika Lnu, Sanjana Reddy Katham, Sharan Somshekhar Patil), DATA-255**
#
# Loads the two trained detectors saved after E1 (RT-DETR-l and YOLO11-s, weights in the project's view-only
# Google Drive folder) and runs them on six RecyBat24 test images, two of each battery type. No training happens
# here; the whole notebook runs in about two minutes, on a CPU or a GPU.
#
# Each model uses the operating threshold it got on the validation set (precision >= 0.90, type-aware), exactly as
# in the report. Sample images: RecyBat24 (Acaro Chacon et al., 2025), CC BY-NC-ND 4.0, unmodified.

# %%
!pip -q install ultralytics==8.4.216 gdown

# %%
import os, time, urllib.request
import numpy as np
import cv2
import gdown
import matplotlib.pyplot as plt
from ultralytics import YOLO, RTDETR

# Saved weights (Google Drive file IDs) and the validation-chosen type-aware thresholds from the E1 results
MODELS = {
    "RT-DETR-l": {"cls": RTDETR, "drive_id": "1OVh7LibKMkp3aH9fj0QMKu7h0cQL8uWV", "file": "rtdetr_l_best.pt", "thr": 0.23},
    "YOLO11-s":  {"cls": YOLO,   "drive_id": "1w_w1I8yUMf-xdTXtVvBnpSufOVI4DgQU",   "file": "yolo11s_best.pt",  "thr": 0.07},
}
REPO_RAW = "https://raw.githubusercontent.com/bhoomikaa/dont-miss-the-battery/main/demo_images"
IMAGES = ["cylindric_20_4_1_cyl.jpg", "cylindric_25_2_2_cyl.jpg", "pouch_23_1_R_3_po.jpg",
          "pouch_26_1_R_1_po.jpg", "prismatic_2_3_R_1_pri.jpg", "prismatic_9_2_R_2_pri.jpg"]

os.makedirs("weights", exist_ok=True); os.makedirs("demo_images", exist_ok=True)
for name, m in MODELS.items():
    path = os.path.join("weights", m["file"])
    if not os.path.exists(path):
        gdown.download(id=m["drive_id"], output=path, quiet=True)
    print(f"{name}: {path} ({os.path.getsize(path) / 1e6:.1f} MB)")
for f in IMAGES:
    path = os.path.join("demo_images", f)
    if not os.path.exists(path):
        urllib.request.urlretrieve(f"{REPO_RAW}/{f}", path)
print(len(IMAGES), "images ready")

# %%
# ---- Load the saved models ----
loaded = {}
for name, m in MODELS.items():
    t0 = time.time()
    loaded[name] = m["cls"](os.path.join("weights", m["file"]))
    print(f"{name} loaded in {time.time() - t0:.1f} s | classes: {list(loaded[name].names.values())}")

# %%
# ---- Run both models on the six images ----
rows = []
preds = {}
for f in IMAGES:
    img = cv2.imread(os.path.join("demo_images", f))
    truth = f.split("_")[0]
    for name, model in loaded.items():
        t0 = time.time()
        r = model.predict(img, imgsz=640, conf=MODELS[name]["thr"], max_det=100, verbose=False)[0]
        ms = (time.time() - t0) * 1000
        b = r.boxes
        if len(b):
            k = int(b.conf.argmax())
            label, score, box = model.names[int(b.cls[k])], float(b.conf[k]), b.xyxy[k].cpu().numpy()
        else:
            label, score, box = "none", 0.0, None
        preds[(f, name)] = (label, score, box)
        rows.append((f, truth, name, label, score, ms))

print(f"{'image':28s} {'truth':10s} {'model':10s} {'prediction':10s} {'score':>6s} {'ms':>6s}")
for f, truth, name, label, score, ms in rows:
    flag = "" if label == truth else "  <- wrong type" if label != "none" else "  <- missed"
    print(f"{f:28s} {truth:10s} {name:10s} {label:10s} {score:6.2f} {ms:6.0f}{flag}")
correct = sum(r[1] == r[3] for r in rows)
print(f"\nCorrect type: {correct} of {len(rows)} detections")

# %%
# ---- Show the detections ----
colors = {"cylindric": (42, 120, 214), "pouch": (235, 104, 52), "prismatic": (27, 175, 122), "none": (120, 120, 120)}
fig, axes = plt.subplots(len(MODELS), len(IMAGES), figsize=(3 * len(IMAGES), 3.3 * len(MODELS)))
for j, f in enumerate(IMAGES):
    img = cv2.imread(os.path.join("demo_images", f))[..., ::-1].copy()
    truth = f.split("_")[0]
    for i, name in enumerate(MODELS):
        label, score, box = preds[(f, name)]
        out = img.copy()
        if box is not None:
            x1, y1, x2, y2 = box.astype(int)
            cv2.rectangle(out, (x1, y1), (x2, y2), colors[label], 4)
        a = axes[i, j]
        a.imshow(out); a.set_xticks([]); a.set_yticks([])
        a.set_title(f"truth: {truth}\n{name}: {label} {score:.2f}", fontsize=9,
                    color="black" if label == truth else "red")
plt.suptitle("Saved RT-DETR-l and YOLO11-s on six test batteries (threshold from validation)")
plt.tight_layout(); plt.show()
