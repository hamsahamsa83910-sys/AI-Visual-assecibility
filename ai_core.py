# ai_core.py
import torch
import cv2
from PIL import Image
from ultralytics import YOLO
from transformers import VisionEncoderDecoderModel, ViTImageProcessor, AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Load models ONCE (fast)
yolo = YOLO("yolov8n")
caption_model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning").to(DEVICE)
caption_processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")
caption_tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

def detect(frame):
    results = yolo(frame)[0]
    detections = []

    for box in results.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        conf = float(box.conf[0])
        cls = int(box.cls[0])
        label = results.names[cls]
        x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))

        detections.append((label, conf, (x1, y1, x2, y2)))

    return detections


def caption(frame):
    pil = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    inputs = caption_processor(images=pil, return_tensors="pt").pixel_values.to(DEVICE)
    output = caption_model.generate(inputs, max_length=60, num_beams=4)
    text = caption_tokenizer.batch_decode(output, skip_special_tokens=True)[0]
    return text.strip()


def navigation(detections, frame_shape):
    if not detections:
        return "Area clear. Move forward."

    h, w = frame_shape[:2]

    # pick largest object
    largest = max(detections, key=lambda d: (d[2][2] - d[2][0]) * (d[2][3] - d[2][1]))
    label, conf, box = largest
    x1, y1, x2, y2 = box

    cx = (x1 + x2) // 2
    area = (x2 - x1) * (y2 - y1)
    frac = area / (w * h)

    if cx < w * 0.35:
        pos = "left"
    elif cx > w * 0.65:
        pos = "right"
    else:
        pos = "center"

    if frac > 0.25:
        return f"{label} very close at your {pos}. Stop."
    elif frac > 0.07:
        return f"{label} near at your {pos}. Move carefully."
    else:
        return f"{label} far on your {pos}. Safe."
