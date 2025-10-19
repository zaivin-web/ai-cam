AI Camera - training guide
==========================

This repository contains a simple YOLOv8-based camera inference script (`yolo_camera.py`) and helper files to fine-tune a model on your own dataset.

Quick steps to train locally
---------------------------

1. Create a Python virtual environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

2. Prepare your dataset in YOLO format. Example layout:

```
datasets/mydataset/
  images/
    train/
    val/
  labels/
    train/
    val/
```

Label files (.txt) must match image filenames and contain lines: <class> <x_center> <y_center> <width> <height> (normalized).

3. Create a `data.yaml` (see `data.yaml.example`) and point `train`/`val` to the image folders. Set `nc` and `names`.

4. Run training (example):

```powershell
python train.py --data data.yaml --weights yolov8n.pt --epochs 50
```

Notes
-----
- If you don't have a GPU, training on CPU will be extremely slow. Consider using Google Colab (GPU/runtime) or a local machine with CUDA.
- After training you'll find artifacts under `runs/train/<run-name>/` including `best.pt` and `last.pt`.
- Use `best.pt` in `yolo_camera.py` by changing the model path.

Next steps
----------
- If you want, I can:
  - add a small script to convert VOC/COCO annotations to YOLO format
  - add automated validation/testing scripts
  - modify `yolo_camera.py` to load `runs/train/.../best.pt` and provide a CLI to switch models
