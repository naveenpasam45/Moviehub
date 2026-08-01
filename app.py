from __future__ import annotations

import base64
import json
import re
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
KNOWN_FACES_DIR = DATA_DIR / "known_faces"
ATTENDANCE_FILE = DATA_DIR / "attendance.json"
MODEL_PATH = DATA_DIR / "model.yml"
PERSON_NAMES_PATH = DATA_DIR / "person_names.json"
HAAR_CASCADE_FILENAME = "haarcascade_frontalface_default.xml"

for directory in (DATA_DIR, KNOWN_FACES_DIR):
    directory.mkdir(parents=True, exist_ok=True)


def get_haar_cascade_path() -> str:
    if hasattr(cv2, "data"):
        potential = Path(cv2.data.haarcascades) / HAAR_CASCADE_FILENAME
        if potential.exists():
            return str(potential)

    local = BASE_DIR / HAAR_CASCADE_FILENAME
    if local.exists():
        return str(local)

    raise RuntimeError(
        "Unable to locate Haar cascade XML file. "
        "Install a compatible opencv-contrib-python package, or add "
        f"{HAAR_CASCADE_FILENAME} to the project root."
    )


FACE_CASCADE = cv2.CascadeClassifier(get_haar_cascade_path())

if FACE_CASCADE.empty():
    raise RuntimeError(
        "Failed to load the Haar cascade classifier. "
        "Please verify that OpenCV is installed with the data files."
    )


def create_recognizer() -> Any:
    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV is missing the face module. "
            "Install opencv-contrib-python and try again."
        )

    return cv2.face.LBPHFaceRecognizer_create()


RECOGNIZER = create_recognizer()


def slugify(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", value).strip("_").lower() or "person"


def save_image_from_base64(image_data: str, output_path: Path) -> None:
    _, encoded = image_data.split(",", 1) if "," in image_data else ("", image_data)
    if not encoded:
        raise ValueError("No image data received")

    image_bytes = base64.b64decode(encoded)
    array = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(array, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to decode image")

    success = cv2.imwrite(str(output_path), image)
    if not success:
        raise RuntimeError("Failed to save image")


def read_image(image_path: Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Unable to read image")
    return image


def extract_face(image_path: Path) -> np.ndarray:
    image = read_image(image_path)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    gray = cv2.equalizeHist(gray)

    faces = FACE_CASCADE.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80),
    )

    if len(faces) == 0:
        raise ValueError("No face detected in the image")

    faces = sorted(faces, key=lambda rect: rect[2] * rect[3], reverse=True)
    x, y, w, h = faces[0]
    face = gray[y : y + h, x : x + w]
    face = cv2.resize(face, (200, 200))
    return face


def load_known_people() -> list[dict[str, Any]]:
    people: list[dict[str, Any]] = []
    if not KNOWN_FACES_DIR.exists():
        return people

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        metadata_path = person_dir / "metadata.json"
        if not metadata_path.exists():
            continue

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        people.append(
            {
                "name": metadata.get("name", person_dir.name),
                "id": person_dir.name,
                "created_at": metadata.get("created_at", ""),
            }
        )

    return people


def train_model() -> None:
    faces: list[np.ndarray] = []
    labels: list[int] = []
    person_names: list[str] = []

    for person_dir in sorted(KNOWN_FACES_DIR.iterdir()):
        if not person_dir.is_dir():
            continue

        metadata_path = person_dir / "metadata.json"
        if not metadata_path.exists():
            continue

        person_names.append(
            json.loads(metadata_path.read_text(encoding="utf-8")).get("name", person_dir.name)
        )

        sample_paths = [
            path
            for path in person_dir.glob("*")
            if path.suffix.lower() in {".jpg", ".jpeg", ".png"} and path.name != "face.jpg"
        ]
        if not sample_paths:
            sample_paths = [person_dir / "face.jpg"]

        for sample_path in sample_paths:
            if not sample_path.exists():
                continue
            faces.append(extract_face(sample_path))
            labels.append(len(person_names) - 1)

    if not faces:
        if MODEL_PATH.exists():
            MODEL_PATH.unlink()
        PERSON_NAMES_PATH.unlink(missing_ok=True)
        return

    RECOGNIZER.train(faces, np.array(labels, dtype=np.int32))
    RECOGNIZER.save(str(MODEL_PATH))
    PERSON_NAMES_PATH.write_text(json.dumps(person_names), encoding="utf-8")


def load_model_person_names() -> list[str]:
    if not PERSON_NAMES_PATH.exists():
        return []
    return json.loads(PERSON_NAMES_PATH.read_text(encoding="utf-8"))


def load_attendance() -> list[dict[str, Any]]:
    if not ATTENDANCE_FILE.exists():
        return []

    try:
        return json.loads(ATTENDANCE_FILE.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return []


def save_attendance(records: list[dict[str, Any]]) -> None:
    ATTENDANCE_FILE.write_text(json.dumps(records, indent=2), encoding="utf-8")


@app.get("/")
def index() -> str:
    return render_template("index.html")


@app.get("/health")
def health() -> tuple[Any, int]:
    return jsonify({"status": "ok", "registered_people": len(load_known_people())}), 200


@app.get("/people")
def get_people() -> Any:
    return jsonify(load_known_people())


@app.post("/register")
def register_person() -> Any:
    try:
        payload = request.get_json(silent=True) or {}
        name = (payload.get("name") or "").strip()
        image_data = payload.get("image")
        if not name or not image_data:
            return jsonify({"success": False, "message": "Name and image are required"}), 400

        person_dir = KNOWN_FACES_DIR / slugify(name)
        person_dir.mkdir(parents=True, exist_ok=True)

        image_path = person_dir / "face.jpg"
        save_image_from_base64(image_data, image_path)
        extract_face(image_path)

        metadata_path = person_dir / "metadata.json"
        metadata_path.write_text(
            json.dumps({"name": name, "created_at": datetime.now().isoformat()}),
            encoding="utf-8",
        )

        train_model()
        return jsonify(
            {
                "success": True,
                "message": f"{name} registered successfully",
                "people": load_known_people(),
            }
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "message": str(exc)}), 400


@app.post("/attendance")
def mark_attendance() -> Any:
    try:
        payload = request.get_json(silent=True) or {}
        image_data = payload.get("image")
        if not image_data:
            return jsonify({"success": False, "message": "Image is required"}), 400

        temp_path = DATA_DIR / "capture.jpg"
        save_image_from_base64(image_data, temp_path)
        face = extract_face(temp_path)

        if not MODEL_PATH.exists():
            return jsonify({"success": False, "message": "No registered faces available"}), 404

        RECOGNIZER.read(str(MODEL_PATH))
        predicted_label, confidence = RECOGNIZER.predict(face)
        person_names = load_model_person_names()

        if predicted_label < 0 or predicted_label >= len(person_names):
            return jsonify({"success": False, "message": "Face not recognized"}), 404

        if confidence > 90:
            return jsonify({"success": False, "message": "Face not recognized"}), 404

        person_name = person_names[predicted_label]
        records = load_attendance()
        today = datetime.now().strftime("%Y-%m-%d")
        already_marked = any(
            record.get("date") == today and record.get("name") == person_name
            for record in records
        )
        if already_marked:
            return jsonify(
                {
                    "success": False,
                    "message": f"Attendance already marked for {person_name} today",
                }
            ), 409

        records.append(
            {
                "name": person_name,
                "date": today,
                "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        save_attendance(records)

        return jsonify(
            {"success": True, "message": f"Attendance marked for {person_name}", "name": person_name}
        )
    except Exception as exc:  # noqa: BLE001
        return jsonify({"success": False, "message": str(exc)}), 400


@app.get("/attendance")
def get_attendance() -> Any:
    return jsonify(load_attendance())


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
