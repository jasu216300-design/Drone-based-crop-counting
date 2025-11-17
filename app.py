from flask import Flask, render_template, request
import cv2
import os
from ultralytics import YOLO

app = Flask(__name__)
UPLOAD_FOLDER = "static/uploads"
RESULT_FOLDER = "static/results"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["RESULT_FOLDER"] = RESULT_FOLDER

# Load YOLOv8 model
model = YOLO("yolov8n.pt")   # Pretrained nano model

def count_crops(image_path):
    results = model(image_path)
    result = results[0]
    img = cv2.imread(image_path)

    count = 0
    for box in result.boxes:
        count += 1
        x1, y1, x2, y2 = box.xyxy[0]
        x1, y1, x2, y2 = map(int, [x1, y1, x2, y2])
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    result_path = os.path.join(RESULT_FOLDER, "result.jpg")
    cv2.imwrite(result_path, img)
    return count, result_path


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    if "file" not in request.files:
        return "No file uploaded!"

    file = request.files["file"]
    image_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(image_path)

    count, result_image_path = count_crops(image_path)

    return render_template("result.html", count=count, result_image=result_image_path)


if __name__ == "__main__":
    app.run(debug=True)
