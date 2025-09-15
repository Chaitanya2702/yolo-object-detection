import streamlit as st
import cv2
import numpy as np
from PIL import Image

# --- Load YOLO model ---
modelConf = 'yolov3-tiny.cfg'
modelWeights = 'yolov3-tiny.weights'
classesFile = "coco.names"

net = cv2.dnn.readNetFromDarknet(modelConf, modelWeights)
with open(classesFile, 'rt') as f:
    classes = f.read().rstrip('\n').split('\n')

# Image size for YOLO
inpWidth = 416
inpHeight = 416

# --- Function for YOLO Detection ---
def detect_objects(image):
    frame = np.array(image)
    frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

    # Create blob
    blob = cv2.dnn.blobFromImage(frame, 1/255, (inpWidth, inpHeight), [0,0,0], 1, crop=False)
    net.setInput(blob)

    # Forward pass
    yolo_layers = net.getUnconnectedOutLayersNames()
    outs = net.forward(yolo_layers)

    frameHeight, frameWidth = frame.shape[:2]
    boxes, confidences, classIDs = [], [], []

    # Post-processing
    for out in outs:
        for detection in out:
            scores = detection[5:]
            class_id = np.argmax(scores)
            confidence = scores[class_id]
            if confidence > 0.2:  # confidence threshold
                centerX = int(detection[0] * frameWidth)
                centerY = int(detection[1] * frameHeight)
                width = int(detection[2] * frameWidth)
                height = int(detection[3] * frameHeight)
                left = int(centerX - width/2)
                top = int(centerY - height/2)

                boxes.append([left, top, width, height])
                confidences.append(float(confidence))
                classIDs.append(class_id)

    # Non-Maximum Suppression
    indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.2, 0.2)

    # Draw bounding boxes
    for i in indexes.flatten():
        x, y, w, h = boxes[i]
        label = str(classes[classIDs[i]])
        confidence = confidences[i]
        color = (0, 255, 0)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)
        cv2.putText(frame, f"{label} {confidence:.2f}", (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    # Convert back to RGB for Streamlit
    output_img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return output_img


# --- Streamlit UI ---
st.title("YOLO Object Detection App 🕵‍♂")
st.write("Upload an image and detect multiple objects using YOLOv3-tiny")

uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, caption="Uploaded Image", use_container_width=True)

    if st.button("Detect Objects"):
        output_img = detect_objects(image)
        st.image(output_img, caption="Detected Objects", use_container_width=True)