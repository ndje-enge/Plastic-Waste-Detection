# Plastic Waste Detection with YOLOv5

A computer vision project for detecting plastic waste in images using YOLOv5 object detection models.

## Overview

This project implements an end-to-end pipeline for training and evaluating YOLOv5 models to detect plastic waste in environmental images. Two model variants were trained and compared: YOLOv5s (small, fast) and YOLOv5l (large, accurate).

## Dataset

- **Training images**: 1,577
- **Validation images**: 624
- **Test images**: 613
- **Classes**: 1 (waste)

## Models

### YOLOv5s - Quick Baseline
- **Parameters**: 7M
- **Epochs**: 10
- **Training time**: ~20 minutes
- **Final metrics**:
  - Precision: 0.514
  - Recall: 0.438
  - mAP@0.5: 0.406

### YOLOv5l - High Accuracy
- **Parameters**: 46M
- **Epochs**: 100
- **Training time**: ~2h 40min
- **Final metrics**:
  - Precision: 0.637
  - Recall: 0.488
  - mAP@0.5: 0.450

## Results

### Model Comparison
![Training Comparison](Visualizations/Training%20comparaison%20small%20vs%20large.png)

### Metrics Evolution
![Metrics Evolution](Visualizations/Metrics%20evolution%20during%20training.png)

### Detection Examples

**YOLOv5s Results:**
![YOLOv5s Test](Visualizations/Test%20Yolo5s.png)

**YOLOv5l Results:**
![YOLOv5l Test](Visualizations/Test%20Yolo5l.png)

## Requirements

- Python 3.8+
- PyTorch
- YOLOv5
- OpenCV
- NumPy, Pandas, Matplotlib

See `Plastic_Waste_Detection.ipynb` for complete dependencies.

## Usage

### ⚠️ Important Note
This project was developed on **Google Colab**. If you want to reuse this code, you **must update all file paths** in the notebook to match your local environment or cloud setup.

Key paths to modify:
- `DATASET_ROOT` - Path to your dataset
- `YOLO_ROOT` - Path to YOLOv5 repository
- All paths in `Config` class (Cell 7)


### Detection

```python
# Run inference
!python detect.py --weights runs/train/exp/weights/best.pt --source /path/to/images
```

## Project Structure

```
├── Plastic_Waste_Detection.ipynb  # Main training notebook
├── Dataset/
│   ├── train/
│   ├── valid/
│   └── test/
├── models/
│   └── yolov5-master/
└── *.png                          # Result visualizations
```

## Getting Started

1. Clone YOLOv5 repository
2. **Unzip the dataset files**: Extract `Train.zip`, `Valid.zip`, and `Test.zip` located in their respective folders under `Dataset/`
3. Prepare your dataset in YOLO format
4. Update all paths in the notebook configuration
5. Run the notebook cells sequentially
6. Monitor training metrics using the provided visualization functions

## Notes

- GPU recommended for training (A100/T4 or similar)
- Use the JavaScript auto-clicker code provided in the notebook to keep Colab sessions active during long training runs
- Model checkpoints are saved in `runs/train/` directory

---

**Project**: Green AI Initiative  
**Framework**: YOLOv5 (Ultralytics)

