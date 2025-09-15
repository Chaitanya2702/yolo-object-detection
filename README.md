# 🕵‍♂ YOLO Object Detection App

This is an interactive web application that allows users to upload images and detect multiple objects using the **YOLOv3-tiny** model. Built with **Streamlit**, **OpenCV**, and **NumPy**, this project demonstrates how deep learning-based object detection can be integrated into user-friendly applications.

---

## 📌 Objective

- To build an object detection system that identifies multiple objects in an image.
- To understand how YOLOv3-tiny works for real-time object detection.
- To learn image preprocessing, blob creation, and non-maximum suppression using OpenCV.
- To create an interactive interface for uploading images and visualizing results.

---

## 🧰 Tools & Libraries Used

- **Python**
- **OpenCV**
- **NumPy**
- **Pillow (PIL)**
- **Streamlit**

---

## 📂 Model Files

The project requires the following files to be downloaded and placed in the project directory:

- **`yolov3-tiny.cfg`** – Model configuration file.
- **`yolov3-tiny.weights`** – Pre-trained weights file.
- **`coco.names`** – Class names for object detection.

You can download them from the official sources:

- [`yolov3-tiny.cfg`](https://github.com/pjreddie/darknet/blob/master/cfg/yolov3-tiny.cfg)
- [`yolov3-tiny.weights`](https://pjreddie.com/media/files/yolov3-tiny.weights)
- [`coco.names`](https://github.com/pjreddie/darknet/blob/master/data/coco.names)

---

## 📈 How It Works

1. The user uploads an image using the Streamlit interface.
2. The image is converted into a blob format suitable for YOLOv3-tiny.
3. The model performs a forward pass to detect objects in the image.
4. Detections are filtered by confidence score and non-maximum suppression is applied to avoid overlapping boxes.
5. The output image is displayed with bounding boxes, object labels, and confidence percentages.

---

## 📷 Features

✅ Upload images in JPG, PNG, or JPEG format  
✅ Detect multiple objects in a single image  
✅ Show object names and confidence scores  
✅ Apply non-maximum suppression for better visualization  
✅ Easy-to-use interface built with Streamlit

---

## ⚙ Configuration Details

- **Input size**: 416 × 416 pixels  
- **Confidence threshold**: 0.2  
- **NMS threshold**: 0.2  

You can modify these parameters in the code for tuning detection performance.

---

## 📂 Setup Instructions

### 1. Clone the repository

```bash
git clone https://github.com/yourusername/yolo-object-detection-app.git
cd yolo-object-detection-app
