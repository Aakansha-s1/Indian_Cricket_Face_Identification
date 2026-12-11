# Indian Cricket Team Member Face Identification

A beginner-friendly computer-vision project that detects a face in an image/webcam frame and predicts which **known player** it most closely matches.

## Important
This is a learning/demo project, not an identity-verification system. Predictions depend heavily on the quality and variety of the training images. Use images you have permission to use. It can return an unknown result when confidence is weak.

## 1. Setup
```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. Prepare the dataset
Create one folder per player inside `dataset/`, using a short consistent name:
```text
dataset/
  Virat_Kohli/
    image1.jpg
    image2.jpg
  Rohit_Sharma/
    image1.jpg
    image2.jpg
```
Use at least 15–30 clear, front-facing images per player if possible. Include different lighting and expressions. Do not mix players in one folder. The folders are intentionally empty in this starter package; add your chosen dataset images.

## 3. Train
```bash
python train.py
```
The script detects faces, converts them to grayscale, trains an LBPH recognizer and saves `trainer.yml` plus `labels.json`.

## 4. Predict from an image
```bash
python predict.py --image sample.jpg
```

## 5. Predict from webcam
```bash
python predict.py --webcam
```
Press `q` to quit.

## Project workflow
Images → face detection (Haar cascade) → grayscale/resize → LBPH training → face prediction → player label.

## Troubleshooting
- If `cv2.face` is missing, install the package in this project's requirements: `pip uninstall opencv-python -y` then `pip install opencv-contrib-python`.
- If no faces are found, use clearer, front-facing images with the face unobstructed.
- If the prediction is wrong, add more varied images and retrain.
