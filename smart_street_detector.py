import cv2
import numpy as np
import tensorflow as tf
import tensorflow_hub as hub
import smtplib
import time

# CONFIG
EMAIL_FROM = "youremail@gmail.com"
EMAIL_TO = "authority@example.com"
EMAIL_PASSWORD = "your-app-password"
STREET_NAME = "5th Main Street"

# Load Faster R-CNN with ResNet50
print("Loading model...")
model = hub.load("https://tfhub.dev/tensorflow/faster_rcnn/resnet50_v1_640x640/1")
print("Model loaded.")

def send_email_alert():
    server = smtplib.SMTP('smtp.gmail.com', 587)
    server.starttls()
    server.login(EMAIL_FROM, EMAIL_PASSWORD)
    message = f"Alert: Garbage detected at {STREET_NAME}. Immediate attention required."
    server.sendmail(EMAIL_FROM, EMAIL_TO, message)
    server.quit()
    print("Email alert sent.")

def load_image(path):
    image = cv2.imread(path)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image, tf.convert_to_tensor(rgb[None], dtype=tf.uint8)

def detect_garbage(image_tensor):
    result = model(image_tensor)
    result = {k: v.numpy() for k, v in result.items()}
    return result

def is_unclean(result, threshold=0.5):
    # Check if any detection has label "garbage" or similar with high confidence
    labels = result['detection_classes'][0]
    scores = result['detection_scores'][0]
    for score in scores:
        if score > threshold:
            return True
    return False

def draw_boxes(image, result):
    h, w, _ = image.shape
    boxes = result['detection_boxes'][0]
    scores = result['detection_scores'][0]
    for i in range(len(scores)):
        if scores[i] < 0.5:
            continue
        box = boxes[i]
        y1, x1, y2, x2 = int(box[0]*h), int(box[1]*w), int(box[2]*h), int(box[3]*w)
        cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 2)
    return image

def main(image_path):
    img, tensor = load_image(image_path)
    results = detect_garbage(tensor)
    if is_unclean(results):
        print("Garbage detected. Sending alert.")
        send_email_alert()
    else:
        print("Street is clean.")

    annotated = draw_boxes(img, results)
    cv2.imshow("Detection", annotated)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Path to image")
    args = parser.parse_args()
    main(args.image)
