# Real-Time Helmet and Safety Gear Detection

**Author:** Farrokh Ahmadi — PhD, Industrial Management (Operations Research), Founder & Lead AI Consultant at [Homat AI](https://homatai.com)

A PPE (personal protective equipment) compliance checker for factory-floor camera frames: detect whether a worker is wearing a hard hat and a high-visibility vest, localize both with a bounding box, and flag the frame as compliant or non-compliant. Evaluated at three levels — per-item detection (precision/recall for helmet, vest), localization quality (IoU against ground truth), and the final compliance decision, since a safety system that's "mostly right" on individual items can still be wrong on the decision that actually matters.

## Why this project

This connects to hands-on QA and project-management experience at the Bushehr Ports & Maritime Organization, where safety-gear compliance was a real, auditable operational requirement — not an abstract dataset label. This project is a small, honest version of the camera-based check that experience makes obvious the value of.

## Data note and a deliberate methodology choice

Real annotated PPE datasets (Roboflow Universe hard-hat/safety-vest sets, or the Kaggle "Hard Hat Detection" dataset) aren't reachable from the sandboxed environment this was built in, so the scenes are procedurally generated: simplified humanoid figures on a factory-floor-toned background, with randomized helmet/vest presence and color (including "decoy" neutral colors that aren't real PPE), each with a recorded ground-truth bounding box.

This project also could not use a deep object detector (no working GPU/PyTorch/TensorFlow in that sandbox). Instead of a YOLO-style network, detection here is **classical HSV color segmentation + contour shape/position heuristics**: safety gear is regulated to a small set of high-visibility colors, so color thresholding finds candidates, and simple shape/position rules (wide dome near the top = helmet; rectangle mid-figure = vest) classify them. This is a legitimate, genuinely fast technique (no neural network inference at all) used in real low-cost PPE-monitoring setups.

## Results (400 synthetic scenes)

| Metric | Helmet | Vest | Compliance decision |
|---|---|---|---|
| Precision | 1.00 | 1.00 | 1.00 |
| Recall | 1.00 | 1.00 | 1.00 |
| Mean IoU (when present & detected) | 0.80 | 0.72 | — |

Zero missed detections, zero false alarms, and zero "dangerous misses" (a non-compliant worker flagged as compliant) on this test set. That perfect score is a direct consequence of how the synthetic scenes were built, not evidence this generalizes — see the limitations below.

## What's in the notebook

1. A procedural scene generator: humanoid figure, randomized helmet/vest presence and color (including non-PPE decoy colors), with ground-truth bounding boxes.
2. An HSV color-segmentation + contour-based detector, with shape/position heuristics separating helmet vs. vest candidates.
3. Three-level evaluation: per-item precision/recall, localization IoU, and the final compliance decision.
4. Error-type breakdown: missed real PPE vs. decoy false alarms vs. dangerous misses.
5. An honest limitations section: why the near-perfect numbers are a synthetic-distribution artifact, what breaks color-based detection in the real world, and why "real-time" here means "cheap enough to run at real-time speed," not a measured FPS benchmark.

## Run it

```bash
pip install numpy pandas matplotlib scikit-learn opencv-python-headless jupyter
jupyter notebook helmet_safety_detection.ipynb
```

No GPU, external dataset, or API keys required — the dataset is generated in the notebook.
