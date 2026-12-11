import argparse
import json
from pathlib import Path
import cv2

MODEL_FILE = Path("trainer.yml")
LABELS_FILE = Path("labels.json")
IMG_SIZE = (200, 200)
# LBPH returns a distance; lower is better. Tune this using your own validation images.
UNKNOWN_THRESHOLD = 75.0

def load_model():
    if not hasattr(cv2, "face"):
        raise RuntimeError("LBPH is unavailable. Install opencv-contrib-python.")
    if not MODEL_FILE.exists() or not LABELS_FILE.exists():
        raise FileNotFoundError("Model not found. Run `python train.py` first.")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(str(MODEL_FILE))
    labels = json.loads(LABELS_FILE.read_text(encoding="utf-8"))
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    return recognizer, labels, detector

def predict_frame(frame, recognizer, labels, detector):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    boxes = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    for (x, y, w, h) in boxes:
        face = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
        label_id, distance = recognizer.predict(face)
        name = labels.get(str(label_id), "Unknown")
        if distance > UNKNOWN_THRESHOLD:
            name = "Unknown"
        caption = f"{name} | distance: {distance:.1f}"
        cv2.rectangle(frame, (x, y), (x+w, y+h), (40, 200, 80), 2)
        cv2.putText(frame, caption, (x, max(25, y-10)), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (40, 200, 80), 2, cv2.LINE_AA)
    return frame

def main():
    parser = argparse.ArgumentParser(description="Identify a known cricket player from an image or webcam.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", help="Path to an image file")
    source.add_argument("--webcam", action="store_true", help="Use the default webcam")
    args = parser.parse_args()
    recognizer, labels, detector = load_model()

    if args.image:
        image = cv2.imread(args.image)
        if image is None:
            raise SystemExit(f"Could not read image: {args.image}")
        result = predict_frame(image, recognizer, labels, detector)
        cv2.imshow("Cricket Player Face Identification", result)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
    else:
        camera = cv2.VideoCapture(0)
        if not camera.isOpened():
            raise SystemExit("Could not open webcam. Check camera permissions.")
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            cv2.imshow("Cricket Player Face Identification - press q to quit",
                       predict_frame(frame, recognizer, labels, detector))
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        camera.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
