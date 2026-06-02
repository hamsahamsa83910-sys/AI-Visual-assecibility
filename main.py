from flask import Flask, render_template, Response, jsonify
import cv2
import time
from ai_core import detect, caption, navigation

app = Flask(__name__)
cam = cv2.VideoCapture(0)

last_caption = ""
last_nav = ""

@app.route("/")
def home():
    return render_template("index.html")


def generate():
    global last_caption, last_nav

    while True:
        ret, frame = cam.read()
        if not ret:
            continue

        detections = detect(frame)
        last_nav = navigation(detections, frame.shape)

        if time.time() % 3 < 0.1:
            last_caption = caption(frame)

        for lbl, conf, (x1, y1, x2, y2) in detections:
            cv2.rectangle(frame,(x1,y1),(x2,y2),(0,255,0),2)
            cv2.putText(frame,f"{lbl} {conf:.2f}",(x1,y1-5),
                        cv2.FONT_HERSHEY_SIMPLEX,0.5,(255,255,0),2)

        _, buffer = cv2.imencode('.jpg', frame)
        yield(b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')


@app.route("/video_feed")
def video_feed():
    return Response(generate(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/data")
def data():
    return jsonify({"caption": last_caption, "nav": last_nav})


if __name__ == "__main__":
    app.run(debug=True)
