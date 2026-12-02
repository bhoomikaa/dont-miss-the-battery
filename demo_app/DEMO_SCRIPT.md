# Live demo script (about 3 minutes)

**Before class:** double-click `run_demo.bat`, wait for the page to open, click scenario 1 once (this warms up the
models), and leave the window open. Works without Wi-Fi.

| Click | Say |
|---|---|
| **1 Clean image** | "Three detectors on a test battery they have never seen. All three find it, and RT-DETR-l types it correctly, so the pipeline says safe to sort." |
| **2 Noisy sensor** | "Add sensor noise at level 2. YOLO11-s, our fastest model, goes blind: in our test set it missed 67% of batteries at this level. RT-DETR-l still finds it." |
| **3 Heavy compression** | "Now heavy JPEG compression. YOLO still sees a battery but calls this prismatic cell a pouch: a wrong type means the wrong dismantling process. That is the most common error we found." |
| **4 Out of focus** | "Out-of-focus camera. Both trained models miss it completely, but the zero-shot safety net, which never saw our data, still flags a battery. This is our two-step proposal working." |
| **Sweep** (with scenario 4 selected) | "Here is why: confidence stays around 0.95 until blur level 3, then falls off a cliff. That cliff is the unsafe severity in our report." |
| **5 Too degraded** | "At the worst compression, no model is reliable, so the image-quality guard sends the frame to a person instead of guessing." |

**If asked:** the slider and corruption buttons work on any battery; the white box is the ground truth; thresholds
are the ones chosen on validation, the same as in the report.
