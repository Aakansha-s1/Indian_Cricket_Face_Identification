from pathlib import Path
import json
import cv2

DATASET = Path("dataset")
MODEL_FILE = Path("trainer.yml")
LABELS_FILE = Path("labels.json")
IMG_SIZE = (200, 200)

def main():
    if not hasattr(cv2, "face"):
        raise RuntimeError("LBPH is unavailable. Install opencv-contrib-python, not opencv-python.")

    detector_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    detector = cv2.CascadeClassifier(detector_path)
    if detector.empty():
        raise RuntimeError("Could not load OpenCV Haar cascade.")

    player_dirs = sorted(p for p in DATASET.iterdir() if p.is_dir()) if DATASET.exists() else []
    if not player_dirs:
        raise SystemExit("No player folders found. Add dataset/Player_Name/image.jpg first.")

    faces, ids, labels = [], [], {}
    for label_id, player_dir in enumerate(player_dirs):
        labels[str(label_id)] = player_dir.name.replace("_", " ")
        image_count = 0
        for image_path in player_dir.iterdir():
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
                continue
            image = cv2.imread(str(image_path))
            if image is None:
                print(f"Skipping unreadable image: {image_path}")
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            detected = detector.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
            if len(detected) == 0:
                print(f"No face found: {image_path}")
                continue
            # Use the largest detected face in each training image.
            x, y, w, h = max(detected, key=lambda box: box[2] * box[3])
            face = cv2.resize(gray[y:y+h, x:x+w], IMG_SIZE)
            faces.append(face)
            ids.append(label_id)
            image_count += 1
        print(f"{labels[str(label_id)]}: {image_count} usable face image(s)")

    if len(faces) < 2 or len(set(ids)) < 2:
        raise SystemExit("Need usable face images for at least two player folders before training.")

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, __import__("numpy").array(ids, dtype="int32"))
    recognizer.write(str(MODEL_FILE))
    LABELS_FILE.write_text(json.dumps(labels, indent=2), encoding="utf-8")
    print(f"Training complete. Saved {MODEL_FILE} and {LABELS_FILE}")

if __name__ == "__main__":
    main()
