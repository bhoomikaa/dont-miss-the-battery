# Live demo app

Interactive demo of the saved detectors (RT-DETR-l, YOLO11-s) and the zero-shot Grounding DINO safety net on
RecyBat24 test images, with the E4 corruptions applied live.

**Run:** double-click `run_demo.bat` (Windows), or `pip install ultralytics==8.4.216 gradio transformers gdown`
and `python app.py`. The app opens at http://127.0.0.1:7860. On first start it downloads the saved weights from
the project's Google Drive folder into `weights/`.

**What it shows**
- Three detectors side by side on the same image, with verdicts: found with the correct type, wrong type, or missed
  (same matching rule and validation-chosen thresholds as the report).
- Eight corruptions at severities 0 to 5 (the same deterministic functions as the E4 notebook).
- A pipeline verdict that applies our proposal: zero-shot safety net, then RT-DETR-l for the type, then an image-quality guard.
- Five one-click scenarios and a severity sweep chart.
