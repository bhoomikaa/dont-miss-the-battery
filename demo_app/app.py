"""Don't Miss the Battery: live demo app (Group 3, DATA-255).

Runs the saved RT-DETR-l and YOLO11-s detectors and the zero-shot Grounding DINO safety net on RecyBat24 test
images, with live image corruptions to show when each model stops being safe. Start with run_demo.bat (Windows)
or `python app.py`; the app opens in the browser at http://127.0.0.1:7860.
"""
import math, os, time
import cv2
import numpy as np
import gradio as gr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

HERE = os.path.dirname(os.path.abspath(__file__))
IMG_DIR = os.path.join(HERE, "..", "demo_images")
W_DIR = os.path.join(HERE, "weights")
os.makedirs(W_DIR, exist_ok=True)

# ---------------- saved models and their validation-chosen thresholds (from the E1/E3 results) ----------------
WEIGHTS = {"RT-DETR-l": ("1OVh7LibKMkp3aH9fj0QMKu7h0cQL8uWV", "rtdetr_l_best.pt", 0.23),
           "YOLO11-s": ("1w_w1I8yUMf-xdTXtVvBnpSufOVI4DgQU", "yolo11s_best.pt", 0.07)}
GDINO_ID, GDINO_THR, GDINO_SIDE = "IDEA-Research/grounding-dino-tiny", 0.26, 480

# ---------------- sample test images and their ground-truth boxes ----------------
SAMPLES = {
    "Cylindrical A": ("cylindric_20_4_1_cyl.jpg", "cylindric", [353, 433, 485, 498], 9),
    "Cylindrical B": ("cylindric_25_2_2_cyl.jpg", "cylindric", [81, 473, 189, 631], 50),
    "Pouch A": ("pouch_23_1_R_3_po.jpg", "pouch", [60, 160, 302, 402], 211),
    "Pouch B": ("pouch_26_1_R_1_po.jpg", "pouch", [127, 179, 313, 406], 252),
    "Prismatic A": ("prismatic_2_3_R_1_pri.jpg", "prismatic", [196, 448, 354, 556], 1081),
    "Prismatic B": ("prismatic_9_2_R_2_pri.jpg", "prismatic", [124, 150, 273, 346], 1123),
}

# ---------------- corruptions (identical to the E4 notebook) ----------------
SEED = 42
CORRUPTIONS = ["gaussian_blur", "motion_blur", "gaussian_noise", "low_light", "low_contrast", "jpeg", "occlusion", "dirt"]
SEV = {"gaussian_blur": [1, 2, 3, 5, 7], "motion_blur": [5, 9, 15, 23, 31],
       "gaussian_noise": [0.04, 0.08, 0.12, 0.18, 0.26], "low_light": [0.6, 0.45, 0.3, 0.2, 0.1],
       "low_contrast": [0.6, 0.45, 0.3, 0.2, 0.1], "jpeg": [30, 18, 10, 6, 3],
       "occlusion": [0.1, 0.2, 0.3, 0.4, 0.5], "dirt": [10, 25, 50, 90, 150]}
NICE = {"none": "None (clean)", "gaussian_blur": "Gaussian blur (out of focus)", "motion_blur": "Motion blur (fast belt)",
        "gaussian_noise": "Sensor noise", "low_light": "Low light", "low_contrast": "Low contrast",
        "jpeg": "JPEG compression", "occlusion": "Occlusion (covered by waste)", "dirt": "Dirt on the lens"}

def corrupt(img, kind, sev, iid, boxes):
    if kind == "none" or sev == 0:
        return img
    v = SEV[kind][sev - 1]
    rng = np.random.default_rng([SEED, int(iid), CORRUPTIONS.index(kind), sev])
    f = img.astype(np.float32); H, W = img.shape[:2]
    if kind == "gaussian_blur":
        out = cv2.GaussianBlur(img, (0, 0), v)
    elif kind == "motion_blur":
        k = np.zeros((v, v), np.float32); k[v // 2, :] = 1
        M = cv2.getRotationMatrix2D((v / 2 - 0.5, v / 2 - 0.5), float(rng.uniform(0, 180)), 1.0)
        k = cv2.warpAffine(k, M, (v, v)); out = cv2.filter2D(img, -1, k / k.sum())
    elif kind == "gaussian_noise":
        out = f + rng.normal(0, v * 255, img.shape)
    elif kind == "low_light":
        out = f * v
    elif kind == "low_contrast":
        mu = f.mean((0, 1), keepdims=True); out = mu + (f - mu) * v
    elif kind == "jpeg":
        out = cv2.imdecode(cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(v)])[1], cv2.IMREAD_COLOR)
    elif kind == "occlusion":
        out = img.copy()
        for x1, y1, x2, y2 in boxes:
            w, h = (x2 - x1) * math.sqrt(v), (y2 - y1) * math.sqrt(v)
            ox, oy = rng.uniform(x1, x2 - w), rng.uniform(y1, y2 - h)
            out[int(oy):int(math.ceil(oy + h)), int(ox):int(math.ceil(ox + w))] = int(rng.integers(40, 200))
    elif kind == "dirt":
        mask = np.zeros((H, W), np.float32); col = np.zeros_like(f)
        for _ in range(v):
            c = (int(rng.integers(15, 60)), int(rng.integers(30, 80)), int(rng.integers(45, 110)))
            ctr = (int(rng.uniform(0, W)), int(rng.uniform(0, H))); ax = (int(rng.uniform(3, 20)), int(rng.uniform(3, 20)))
            ang = float(rng.uniform(0, 180))
            cv2.ellipse(mask, ctr, ax, ang, 0, 360, 1.0, -1); cv2.ellipse(col, ctr, ax, ang, 0, 360, c, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), 1.5)[..., None] * 0.9; col = cv2.GaussianBlur(col, (0, 0), 1.5)
        out = f * (1 - mask) + col * mask
    return np.clip(out, 0, 255).astype(np.uint8)

# ---------------- load models once ----------------
def ensure_weights():
    import gdown
    for name, (fid, fn, _) in WEIGHTS.items():
        p = os.path.join(W_DIR, fn)
        if not os.path.exists(p):
            print(f"Downloading {name} weights ...")
            gdown.download(id=fid, output=p, quiet=False)

ensure_weights()
from ultralytics import YOLO, RTDETR
import torch
torch.set_num_threads(os.cpu_count() or 4)
MODELS = {"RT-DETR-l": RTDETR(os.path.join(W_DIR, WEIGHTS["RT-DETR-l"][1])),
          "YOLO11-s": YOLO(os.path.join(W_DIR, WEIGHTS["YOLO11-s"][1]))}
from transformers import AutoProcessor, AutoModelForZeroShotObjectDetection
GD_PROC = AutoProcessor.from_pretrained(GDINO_ID)
GD_MODEL = AutoModelForZeroShotObjectDetection.from_pretrained(GDINO_ID).eval()

COLORS = {"cylindric": (42, 120, 214), "pouch": (235, 104, 52), "prismatic": (27, 175, 122), "battery": (124, 92, 214)}
try:
    FONT = ImageFont.truetype("arialbd.ttf", 20)
except OSError:
    FONT = ImageFont.load_default()

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter + 1e-9)

def run_typed(name, bgr):
    t0 = time.time()
    r = MODELS[name].predict(bgr, imgsz=640, conf=0.001, max_det=100, verbose=False)[0]
    ms = (time.time() - t0) * 1000
    dets = [(r.boxes.xyxy[i].tolist(), MODELS[name].names[int(r.boxes.cls[i])], float(r.boxes.conf[i]))
            for i in range(len(r.boxes))]
    return dets, ms

def run_gdino(bgr):
    t0 = time.time()
    rgb = bgr[..., ::-1].copy(); H, W = rgb.shape[:2]
    with torch.no_grad():
        inp = GD_PROC(images=rgb, text="battery.", return_tensors="pt",
                      size={"shortest_edge": GDINO_SIDE, "longest_edge": GDINO_SIDE})
        o = GD_MODEL(**inp)
    s = o.logits.sigmoid().max(-1).values[0]; b = o.pred_boxes[0]
    dets = []
    for k in torch.argsort(s, descending=True)[:20].tolist():
        cx, cy, w, h = b[k].tolist()
        dets.append(([(cx - w / 2) * W, (cy - h / 2) * H, (cx + w / 2) * W, (cy + h / 2) * H], "battery", float(s[k])))
    return dets, (time.time() - t0) * 1000

def verdict(dets, thr, gt_box, gt_type, typed=True):
    """Same rule as the report: the best detection overlapping the battery (IoU >= 0.5) above the threshold."""
    shown = [d for d in dets if d[2] >= thr]
    if gt_box is None:
        return shown, ("info", f"{len(shown)} detection(s) above the threshold" if shown else "No battery detected")
    hits = [d for d in shown if iou(d[0], gt_box) >= 0.5]
    if not hits:
        best = max([d[2] for d in dets if iou(d[0], gt_box) >= 0.5], default=0.0)
        return shown, ("bad", f"MISSED: best score on the battery {best:.2f} is below {thr:.2f}")
    top = max(hits, key=lambda d: d[2])
    if not typed:
        return shown, ("good", f"FOUND a battery ({top[2]:.2f})")
    if top[1] == gt_type:
        return shown, ("good", f"FOUND, correct type: {top[1]} ({top[2]:.2f})")
    return shown, ("warn", f"WRONG TYPE: called it {top[1]} ({top[2]:.2f}), it is {gt_type}")

def draw(bgr, dets, gt_box=None):
    im = Image.fromarray(bgr[..., ::-1].copy()); d = ImageDraw.Draw(im)
    if gt_box is not None:
        d.rectangle(gt_box, outline=(255, 255, 255), width=2)
    for (x1, y1, x2, y2), lab, sc in sorted(dets, key=lambda z: z[2])[-3:]:
        c = COLORS.get(lab, (90, 90, 90))
        d.rectangle([x1, y1, x2, y2], outline=c, width=5)
        txt = f" {lab} {sc:.2f} "
        tw = d.textlength(txt, font=FONT); ty = max(0, y1 - 26)
        d.rounded_rectangle([x1, ty, x1 + tw, ty + 25], radius=6, fill=c)
        d.text((x1, ty + 1), txt, fill=(255, 255, 255), font=FONT)
    return im

def badge(kind, text, ms, model):
    col = {"good": "#1baf7a", "warn": "#eda100", "bad": "#e34948", "info": "#2a78d6"}[kind]
    icon = {"good": "&#10004;", "warn": "&#9888;", "bad": "&#10006;", "info": "&#9679;"}[kind]
    return (f"<div class='badge' style='border-left:6px solid {col}'><span style='color:{col};font-size:1.25em'>{icon}</span>"
            f" <b>{text}</b><div class='meta'>{model} &middot; {ms:.0f} ms on this laptop</div></div>")

# ---------------- main callback ----------------
def load_sample(name):
    fn = SAMPLES[name][0]
    return Image.open(os.path.join(IMG_DIR, fn)).convert("RGB")

def analyse(sample, upload, corruption, severity, safety_net):
    if upload is not None:
        bgr = cv2.cvtColor(np.array(upload.convert("RGB")), cv2.COLOR_RGB2BGR); gt_box, gt_type, iid = None, None, 0
        if max(bgr.shape[:2]) > 1280:
            s = 1280 / max(bgr.shape[:2]); bgr = cv2.resize(bgr, None, fx=s, fy=s)
    else:
        fn, gt_type, gt_box, iid = SAMPLES[sample]
        bgr = cv2.imread(os.path.join(IMG_DIR, fn))
    boxes = [gt_box] if gt_box is not None else []
    img = corrupt(bgr, corruption, int(severity), iid, boxes)
    outs, kinds, labels, lines = [], {}, {}, {}
    for name, (_, _, thr) in WEIGHTS.items():
        dets, ms = run_typed(name, img)
        shown, (kind, text) = verdict(dets, thr, gt_box, gt_type)
        kinds[name] = kind
        labels[name] = max(shown, key=lambda z: z[2])[1] if shown else None
        lines[name] = describe(name, dets, thr, gt_box, gt_type, typed=True)
        outs += [draw(img, shown, gt_box), badge(kind, text, ms, name)]
    if safety_net:
        dets, ms = run_gdino(img)
        shown, (kind, text) = verdict(dets, GDINO_THR, gt_box, gt_type, typed=False)
        kinds["net"] = kind
        lines["net"] = describe("Safety net", dets, GDINO_THR, gt_box, gt_type, typed=False)
        outs += [draw(img, shown, gt_box), badge(kind, text, ms, "Grounding DINO, zero-shot, prompt 'battery'")]
    else:
        kinds["net"] = None
        lines["net"] = "Turned off for this run."
        outs += [None, "<div class='badge muted'>Safety net off: tick the box to run zero-shot Grounding DINO.</div>"]
    explanation = explain(sample if upload is None else None, gt_type, corruption, int(severity), kinds, labels, lines)
    return [pipeline_banner(kinds, labels, gt_type)] + outs + [explanation]

# ---------------- plain-English narration ----------------
CORR_PLAIN = {
    "gaussian_blur": "the camera is out of focus, so the whole picture is soft and blurry",
    "motion_blur": "the belt is moving fast, so the battery is smeared in one direction",
    "gaussian_noise": "the camera sensor is noisy, so the picture is grainy, like a phone photo in the dark",
    "low_light": "the lighting is dim, so the picture is dark",
    "low_contrast": "the picture is washed out, so the battery blends into the belt",
    "jpeg": "the video is heavily compressed, like a cheap camera streaming low-quality video, so the picture turns blocky",
    "occlusion": "part of the battery is covered by other waste",
    "dirt": "the camera lens has dirt spots on it",
}
STRENGTH = {1: "very mild", 2: "mild", 3: "medium", 4: "strong", 5: "the worst"}

def describe(name, dets, thr, gt_box, gt_type, typed):
    """One plain sentence about what this model did, built from its actual detections."""
    if gt_box is None:
        shown = [d for d in dets if d[2] >= thr]
        if not shown:
            return "Did not raise an alarm on this photo."
        top = max(shown, key=lambda d: d[2])
        what = f"a {top[1]} battery" if typed else "a battery"
        return f"Thinks there is {what} here ({top[2]:.0%} sure)."
    on_battery = [d for d in dets if iou(d[0], gt_box) >= 0.5]
    best = max(on_battery, key=lambda d: d[2]) if on_battery else None
    if best is None or best[2] < thr:
        sure = best[2] if best else 0.0
        return (f"<b>Missed it.</b> It was only {sure:.0%} sure there is a battery here, below its alarm level of "
                f"{thr:.0%}, so it stayed silent. On a real belt this battery would go into the shredder.")
    if not typed:
        return (f"<b>Found a battery</b> ({best[2]:.0%} sure). It never names the type; its only job is to make sure "
                f"no battery slips through.")
    if best[1] == gt_type:
        return f"<b>Found it and named it correctly</b> as {gt_type} ({best[2]:.0%} sure)."
    return (f"<b>Found it but named the wrong type:</b> it says {best[1]} ({best[2]:.0%} sure), but it is really "
            f"{gt_type}. The battery would be sent to the wrong dismantling process.")

def explain(sample, gt_type, corruption, severity, kinds, labels, lines):
    if sample is None:
        photo = "Your uploaded photo. There is no answer key for it, so we only show what each model detected."
    else:
        photo = f"Test photo <b>{sample}</b>, a <b>{gt_type}</b> battery that none of these models saw in training."
    if corruption == "none" or severity == 0:
        cam = "Clean camera: no damage added."
    else:
        cam = f"We damaged the photo: {CORR_PLAIN[corruption]} (<b>{STRENGTH[severity]}</b> level, {severity} of 5)."
    rt, yo, net = kinds["RT-DETR-l"], kinds["YOLO11-s"], kinds["net"]
    if sample is None:
        point = "Uploaded photos have no answer key, so this shows behaviour only, not right or wrong."
    elif rt == "good" and yo == "good" and net in ("good", None):
        point = ("On a good photo the AI works well: in our test, every trained model found all 705 of 705 batteries."
                 if corruption == "none" or severity == 0 else
                 "Even with this damage, every model still gets it right; this level of damage is still safe.")
    elif "warn" in (rt, yo):
        point = ("Mixing up prismatic and pouch is the most common mistake in our results: about 1 in 6 prismatic "
                 "batteries for Faster R-CNN and YOLO. RT-DETR-l made none on clean photos.")
    elif rt == "bad" and yo == "bad" and net == "good":
        point = ("This is our proposal working: the trained models missed it, but the safety net still caught it, "
                 "so the battery is held for a person instead of going into the shredder.")
    elif rt == "bad" and yo == "bad" and net in ("bad", None):
        point = ("When no model can be trusted, the safest choice is to stop and let a person check. That is the "
                 "image-quality guard in our proposal.")
    elif yo == "bad" and rt == "good":
        point = ("YOLO is our fastest model but it breaks easily under bad images: at noise level 2 it missed 67% of "
                 "our test batteries, while RT-DETR-l still finds them.")
    else:
        point = "A worse camera makes trained models start missing batteries; that is why we tested 8 kinds of damage."
    rows = "".join(f"<li><b>{n}:</b> {lines[k]}</li>" for n, k in
                   [("RT-DETR-l (best trained model)", "RT-DETR-l"), ("YOLO11-s (fastest trained model)", "YOLO11-s"),
                    ("Safety net (never trained on our data)", "net")])
    return (f"<div class='explain'><div class='eh'>&#128172; What is happening</div>"
            f"<p>{photo}<br>{cam}</p><ul>{rows}</ul>"
            f"<div class='why'><b>Why it matters:</b> {point}</div></div>")

def pipeline_banner(kinds, labels, gt_type):
    """Our proposal applied to this frame: Step 1 safety net (any battery?), Step 2 RT-DETR-l (which type?), guard."""
    rt, net = kinds["RT-DETR-l"], kinds["net"]
    found_rt = rt in ("good", "warn") or (rt == "info" and labels["RT-DETR-l"])
    if rt == "good" or (rt == "info" and labels["RT-DETR-l"]):
        col, icon, head = "#1baf7a", "&#9989;", "SAFE TO SORT"
        body = f"Step 2 typed it as <b>{labels['RT-DETR-l']}</b>: send it to the {labels['RT-DETR-l']} dismantling line."
    elif rt == "warn":
        col, icon, head = "#eda100", "&#9888;&#65039;", "FOUND, TYPE IN DOUBT"
        body = f"RT-DETR-l called it <b>{labels['RT-DETR-l']}</b> but it is <b>{gt_type}</b>: a wrong type means the wrong dismantling process."
    elif net == "good" or (net == "info" and not found_rt):
        col, icon, head = "#6250d6", "&#128737;&#65039;", "SAVED BY THE SAFETY NET"
        body = "The trained detector missed it, but the zero-shot net still flagged a battery: hold it for a person to check."
    elif net is None:
        col, icon, head = "#e34948", "&#128680;", "MISSED BY THE TRAINED MODEL"
        body = "Turn on the safety net to see whether the zero-shot model catches it."
    else:
        col, icon, head = "#e34948", "&#128680;", "IMAGE TOO DEGRADED: SEND TO A PERSON"
        body = "No model is reliable on this frame. The image-quality guard stops the belt for manual inspection."
    return (f"<div class='banner' style='border-color:{col}'><div class='bh' style='color:{col}'>{icon} {head}</div>"
            f"<div class='bb'>{body}</div><div class='bs'>Our proposal: Step 1 zero-shot safety net (is it a battery?) "
            f"&rarr; Step 2 RT-DETR-l (which type?) &rarr; guard (is the image good enough?)</div></div>")

def sweep(sample, corruption):
    if corruption == "none":
        corruption = "occlusion"
    fn, gt_type, gt_box, iid = SAMPLES[sample]
    bgr = cv2.imread(os.path.join(IMG_DIR, fn))
    sev = list(range(6)); res = {n: [] for n in WEIGHTS}
    for s in sev:
        img = corrupt(bgr, corruption, s, iid, [gt_box])
        for name in WEIGHTS:
            dets, _ = run_typed(name, img)
            ok = [d[2] for d in dets if iou(d[0], gt_box) >= 0.5 and d[1] == gt_type]
            res[name].append(max(ok, default=0.0))
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, ax = plt.subplots(figsize=(8, 3.3))
    for (name, (_, _, thr)), col, mk in zip(WEIGHTS.items(), ["#2a78d6", "#eb6834"], ["o", "s"]):
        ax.plot(sev, res[name], marker=mk, color=col, lw=2.4, ms=7, label=f"{name} (threshold {thr})")
        ax.axhline(thr, color=col, lw=1, ls=":")
    ax.set_ylim(-0.03, 1.03); ax.set_xticks(sev); ax.set_xlabel("severity (0 = clean)")
    ax.set_ylabel("confidence in the\ncorrect type"); ax.grid(alpha=0.25)
    for sp in ["top", "right"]: ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="lower left",
              title=f"{sample}, {NICE[corruption].lower()} (below its dotted line, the model misses it)",
              title_fontsize=9.5, alignment="left")
    fig.tight_layout()
    return fig

# ---------------- interface ----------------
CSS = """
#title h1 {font-size: 2.1em; margin-bottom: 0} #title p {color:#6b6a63; margin-top:4px}
.stats {display:flex; gap:12px; margin:6px 0 4px} .stat {flex:1; background:#f4f7fb; border-radius:12px; padding:10px 14px}
.stat b {font-size:1.6em; color:#2a78d6; display:block} .stat span {color:#55544e; font-size:0.9em}
.badge {background:#fafaf8; border-radius:10px; padding:10px 12px; margin-top:4px} .badge .meta {color:#8a897f; font-size:0.85em}
.explain {background:#fcfcfb; border:2px solid #9ec5f4; border-radius:14px; padding:12px 18px; color:#2b2b29 !important;
  font-size:1.05em; line-height:1.45} .explain * {color:#2b2b29 !important}
.explain .eh {font-size:1.25em; font-weight:800; color:#184f95 !important} .explain p {margin:6px 0}
.explain ul {margin:4px 0 8px 18px} .explain li {margin:3px 0}
.explain .why {background:#eaf2fd; border-radius:10px; padding:8px 12px}
.muted {color:#8a897f}
.banner {border:3px solid; border-radius:14px; padding:12px 18px; background:#fcfcfb; color:#2b2b29 !important}
.banner .bb, .banner .bb b {color:#2b2b29 !important} .badge, .badge b {color:#2b2b29 !important}
.stat span {color:#55544e !important}
.banner .bh {font-size:1.55em; font-weight:800; letter-spacing:0.3px} .banner .bb {font-size:1.05em; margin-top:2px}
.banner .bs {color:#8a897f; font-size:0.85em; margin-top:6px}
.scen {flex-wrap: wrap !important; gap: 6px !important}
.scen button {font-weight:700; min-width: 0 !important; flex: 1 1 18% !important; white-space: normal !important;
  background:#eaf2fd !important; border:1.5px solid #6da7ec !important; color:#184f95 !important; border-radius:10px !important}
.scen button:hover {background:#d3e4fb !important}
.gradio-container {max-width: 100% !important}
"""
SCENARIOS = [  # (button text, sample, corruption, severity): the story told in the live demo
    ("1  Clean image: all three find it", "Prismatic B", "none", 0),
    ("2  Noisy sensor: YOLO goes blind", "Pouch B", "gaussian_noise", 2),
    ("3  Heavy compression: wrong type", "Prismatic B", "jpeg", 5),
    ("4  Out of focus: safety net saves it", "Pouch B", "gaussian_blur", 4),
    ("5  Too degraded: send to a person", "Pouch B", "jpeg", 5),
]
with gr.Blocks(title="Don't Miss the Battery: live demo") as demo:
    gr.HTML("""<div id='title'><h1>&#128267; Don't Miss the Battery</h1>
    <p>Group 3 &middot; DATA-255 &middot; live demo of the saved detectors on RecyBat24 test batteries</p></div>
    <div class='stats'><div class='stat'><b>705 / 705</b><span>test batteries found by every trained model on clean images</span></div>
    <div class='stat'><b>0%</b><span>missed or mistyped by RT-DETR-l (clean test set)</span></div>
    <div class='stat'><b>20%</b><span>covered is enough to make Faster R-CNN and RT-DETR-l unsafe</span></div>
    <div class='stat'><b>0 labels</b><span>needed by the zero-shot safety net to find every battery</span></div></div>""")
    with gr.Row():
        with gr.Column(scale=1, min_width=300):
            sample = gr.Radio(list(SAMPLES), value="Prismatic B", label="1. Pick a test battery")
            upload = gr.Image(type="pil", label="... or upload your own photo", height=140, sources=["upload"])
            corruption = gr.Radio([(NICE[k], k) for k in ["none"] + CORRUPTIONS], value="none",
                                  label="2. Make the camera worse")
            severity = gr.Slider(0, 5, value=0, step=1, label="3. Severity (0 = clean, 5 = worst)")
            safety_net = gr.Checkbox(value=True, label="Run the zero-shot safety net (Grounding DINO, about 3 s)")
            go = gr.Button("Run detectors", variant="primary")
        with gr.Column(scale=3):
            with gr.Row(elem_classes="scen"):
                scen_btns = [gr.Button(s[0], size="sm") for s in SCENARIOS]
            banner = gr.HTML()
            with gr.Row(equal_height=True):
                with gr.Column(min_width=220):
                    o1 = gr.Image(label="RT-DETR-l · trained", height=300, interactive=False); b1 = gr.HTML()
                with gr.Column(min_width=220):
                    o2 = gr.Image(label="YOLO11-s · trained, fastest", height=300, interactive=False); b2 = gr.HTML()
                with gr.Column(min_width=220):
                    o3 = gr.Image(label="Safety net · zero-shot", height=300, interactive=False); b3 = gr.HTML()
            explain_box = gr.HTML()
            with gr.Row():
                sweep_btn = gr.Button("Sweep severity 0 to 5 for this battery and corruption", variant="secondary")
            plot = gr.Plot(label="When does each model stop being safe?", visible=False)
    gr.HTML("<p class='muted'>White box: ground truth. Thresholds are the ones chosen on the validation set "
            "(precision 0.90), exactly as in the report. Corruptions are the same deterministic E4 functions.</p>")

    inputs = [sample, upload, corruption, severity, safety_net]
    outputs = [banner, o1, b1, o2, b2, o3, b3, explain_box]
    sample.input(lambda: None, None, upload).then(analyse, inputs, outputs)
    go.click(analyse, inputs, outputs)
    corruption.input(analyse, inputs, outputs)
    for btn, (_, s, c, v) in zip(scen_btns, SCENARIOS):
        btn.click(lambda s=s, c=c, v=v: (s, None, c, v), None, [sample, upload, corruption, severity]).then(
            analyse, inputs, outputs)
    severity.release(analyse, inputs, outputs)
    safety_net.change(analyse, inputs, outputs)
    upload.upload(analyse, inputs, outputs)
    sweep_btn.click(lambda s, c: gr.update(value=sweep(s, c), visible=True), [sample, corruption], plot)
    demo.load(analyse, inputs, outputs)

if __name__ == "__main__":
    demo.launch(inbrowser=True, css=CSS, theme=gr.themes.Soft(primary_hue="blue"))
