# Interactive Demo GUI

The bonus deliverable: upload a photo, choose YOLO or Faster R-CNN, and see the bounding boxes, class labels and confidence scores. It also runs the report's inventory check, comparing the count of each class with a lab component list.

This folder is not part of the submission ZIP. Only a recording of the GUI goes in, appended to `Demo_Video.mp4`.

## Setup

**1. Install.** This creates `.venv` and installs `requirements.txt`, using the CUDA build of PyTorch on NVIDIA machines.

```
powershell -ExecutionPolicy Bypass -File scripts\setup.ps1    # Windows
bash scripts/setup.sh                                         # macOS, Linux or Git Bash
```

**2. Add the checkpoints.** They are over GitHub's file limit, so they are not in the repository. Copy them into `checkpoints/` with these names:

| File | Copy of |
| --- | --- |
| `checkpoints/yolo_best.pt` | `yolo-files/checkpoints/bo_trial_02_best.pt` |
| `checkpoints/faster_rcnn_best.pt` | `Detection-eval/fasterrcnnbest.pt` |

**3. Add the test images (optional).** Unzip `test/images` from `dataset.zip` into `samples/`. The upload dialog opens there.

## Run

```
powershell -ExecutionPolicy Bypass -File scripts\run.ps1      # Windows
bash scripts/run.sh                                           # macOS, Linux or Git Bash
```

1. **Upload image** (Ctrl+O).
2. Choose **YOLO** or **Faster R-CNN**. The slider moves to that model's threshold from the report.
3. **Detect components** (Ctrl+Enter). After that, switching model runs the new model straight away.

Moving the slider filters the detections without running the model again. Hover over a box or a list row to pick out that detection. Set **Need** to match a lab sheet to see what is missing or in excess.

## Structure

```
main.py                    Entry point
requirements.txt
scripts/                   Set up the environment and launch the GUI
checkpoints/               Trained weights (not in git)
samples/                   Test images (not in git)
app/
    models/                The two networks from the notebooks, with the training-only code removed
    core/                  Detection logic, with no GUI code
        catalog.py             The two models: checkpoints, thresholds and report results
        preprocessing.py       Photo loading and letterboxing, as in the notebooks
        detector.py            Loading a checkpoint and running inference
        results.py             Detection data, counting and the inventory check
    ui/                    The PySide6 interface, with no model code
        theme.py               Design tokens and stylesheet
        icons.py               Vector icons
        worker.py              Runs detection on a background thread
        main_window.py         Connects the panels and the worker
        widgets/               The control panel, photo stage, breadboard and results panel
```

## Where the numbers come from

The results table, the thresholds (0.55 and 0.84 for detection, 0.42 for YOLO counting) and the example lab list are copied from the report and `YOLO_Project.ipynb` into `app/core/catalog.py`. The inference time in the bottom right is measured live on your machine, so it differs from the report's T4 GPU figures. It covers the forward pass and post-processing, as in the report.
