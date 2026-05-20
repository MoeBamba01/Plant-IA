import os
import base64
import numpy as np
import cv2
from flask import Flask, render_template, Response, request, jsonify
from ultralytics import YOLO

app = Flask(__name__)

MODEL_PATH = "runs/classify/train-21/weights/best.pt"
model = None
cap = None

def get_model():
    global model
    if model is None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Modèle introuvable: {MODEL_PATH}")
        model = YOLO(MODEL_PATH)
    return model

def get_camera():
    global cap
    if cap is None or not cap.isOpened():
        cap = cv2.VideoCapture(0)
    return cap

def classify_frame(frame):
    m = get_model()
    results = m(frame, verbose=False)
    names = results[0].names
    probs = results[0].probs.data.tolist()
    class_id = probs.index(max(probs))
    label = names[class_id]
    conf = max(probs)
    all_probs = {names[i]: round(probs[i] * 100, 1) for i in range(len(probs))}
    return label, conf, all_probs

def generate():
    camera = get_camera()
    while True:
        success, frame = camera.read()
        if not success:
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "Camera non disponible", (80, 240),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            _, buffer = cv2.imencode('.jpg', frame)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
            continue

        try:
            label, conf, _ = classify_frame(frame)
            color = (0, 200, 0) if label.lower() == "sain" else (0, 0, 255)
            cv2.putText(frame, f"{label} {conf*100:.1f}%",
                        (20, 50), cv2.FONT_HERSHEY_SIMPLEX,
                        1.2, color, 3)
            status_text = "SAIN" if label.lower() == "sain" else "MALADE"
            cv2.putText(frame, status_text,
                        (20, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        except Exception:
            cv2.putText(frame, "Modele non charge", (20, 50),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 165, 255), 2)

        _, buffer = cv2.imencode('.jpg', frame)
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')

@app.route('/')
def index():
    model_loaded = os.path.exists(MODEL_PATH)
    return render_template('index.html', model_loaded=model_loaded)

@app.route('/video')
def video():
    return Response(generate(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/predict', methods=['POST'])
def predict():
    if 'image' not in request.files:
        return jsonify({'error': 'Aucune image fournie'}), 400

    file = request.files['image']
    if file.filename == '':
        return jsonify({'error': 'Nom de fichier vide'}), 400

    img_bytes = file.read()
    img_array = np.frombuffer(img_bytes, dtype=np.uint8)
    frame = cv2.imdecode(img_array, cv2.IMREAD_COLOR)

    if frame is None:
        return jsonify({'error': 'Image invalide'}), 400

    try:
        label, conf, all_probs = classify_frame(frame)

        color = (0, 200, 0) if label.lower() == "sain" else (0, 0, 255)
        cv2.putText(frame, f"{label} {conf*100:.1f}%",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, color, 3)

        _, buffer = cv2.imencode('.jpg', frame)
        img_b64 = base64.b64encode(buffer.tobytes()).decode('utf-8')

        return jsonify({
            'label': label,
            'confidence': round(conf * 100, 1),
            'all_probs': all_probs,
            'image': img_b64
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/status')
def status():
    model_ok = os.path.exists(MODEL_PATH)
    camera = get_camera()
    cam_ok = camera.isOpened()
    return jsonify({
        'model': model_ok,
        'camera': cam_ok,
        'model_path': MODEL_PATH
    })

@app.teardown_appcontext
def release_camera(_error):
    pass

import atexit
def cleanup():
    global cap
    if cap is not None:
        cap.release()
atexit.register(cleanup)

if __name__ == "__main__":
    app.run(debug=True, host='0.0.0.0', port=5000)
