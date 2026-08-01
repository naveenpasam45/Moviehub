# Face Recognition Attendance System

A lightweight Flask-based face recognition attendance system that lets you register a person's face from a webcam and mark attendance by recognizing the same face later.

## Features
- Register a face with a name using the webcam
- Recognize a registered face and mark attendance
- Store attendance records in JSON
- Simple web interface

## Setup
1. Create and activate a Python environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the app:
   ```bash
   python app.py
   ```
4. Open http://127.0.0.1:5000 in your browser.

## Notes
- The app stores registered faces in the data/known_faces folder.
- Attendance records are stored in data/attendance.json.
- For best results, use a clear frontal face image and good lighting.
