## Computer Vision Project: Real-time Emotion Detection

**Author**: Ayush Chaudhary  
**Registration No.**: 22BCE3913

### Overview

This is a computer vision project that detects facial emotions in real time from a webcam feed. A convolutional neural network (CNN) classifies faces into seven categories: Angry, Disgusted, Fearful, Happy, Neutral, Sad, and Surprised. The model architecture is implemented with the Keras API on TensorFlow and can be trained on the FER‑2013 dataset.

### Features
- **Real-time webcam inference** with on-screen labels
- **Seven-class emotion classification** at 48×48 grayscale resolution
- **Face detection** using Haar cascades (`haarcascade_frontalface_default.xml`)
- **CNN-based classifier** built with `tensorflow.keras`
- **Training pipeline** for FER‑2013 (optional)
- **Pretrained weights support** (`src/model.h5`) for instant display mode

## Requirements

- Python 3.10
- OpenCV, TensorFlow 2.13, NumPy 1.24, Matplotlib, Pandas, Pillow, TQDM

Install dependencies (after creating and activating a Python 3.10 virtual environment):

```bash
python -m pip install --upgrade pip setuptools wheel
pip install -r requirements.txt
```

## How to Run (Display Mode)

If you have `src/model.h5`, you can run the webcam demo directly:

```bash
cd src
python emotions.py --mode display
```

Notes (macOS):
- The first run may prompt for Camera access. If the window does not show the camera, grant permission at: System Settings → Privacy & Security → Camera → allow access for your Terminal app, then run again.
- Press `q` to quit the video window.

## Training (Optional)

1) Place `fer2013.csv` in the project root.

2) Generate images (converts the CSV to PNGs):

```bash
python src/dataset_prepare.py
```

This produces `train/` and `test/` folders at the project root. The training script expects `data/train` and `data/test` relative to the current directory. To keep things simple, link them inside `src/`:

```bash
cd src
ln -s ../train data/train
ln -s ../test data/test
```

3) Start training:

```bash
cd src
python emotions.py --mode train
```

This will train the CNN for 50 epochs, save `plot.png` (accuracy/loss curves), and write weights to `model.h5`.

4) Run the webcam demo after training:

```bash
cd src
python emotions.py --mode display
```

## File Structure (key items)

- `src/emotions.py`: Training and real-time display script
- `src/haarcascade_frontalface_default.xml`: Haar cascade for face detection
- `src/model.h5`: Model weights (optional, created after training or provided)
- `src/data/` (expected during training):
  - `train/` — seven emotion subfolders with training images
  - `test/` — seven emotion subfolders with validation images
- `src/dataset_prepare.py`: Utility to convert `fer2013.csv` to images
- `imgs/accuracy.png`: Sample accuracy figure

## Method Summary

- Detect faces using Haar cascades on each webcam frame.
- Preprocess face crops to 48×48 grayscale and feed to the CNN.
- Predict softmax scores over the seven emotions and overlay the top label.

