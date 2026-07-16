# AI Vision Assistant

A real-time object detection assistant built with **YOLOv8** and
**OpenCV** — processes live video to detect and label objects with
confidence scores.

## Features
- Real-time object detection on webcam or video input
- Bounding boxes with class labels and confidence scores
- Built on top of YOLOv8 for fast, accurate detection

## How it works
1. Captures frames from the video source (webcam or file).
2. Passes each frame through a YOLOv8 model for object detection.
3. Draws bounding boxes, class labels, and confidence scores on the
   live feed.

## Setup
```bash
pip install ultralytics opencv-python numpy
```

## Run
```bash
python <your_script_name>.py
```
<!-- Replace <your_script_name>.py with your actual file, and add any
     command-line flags here if the script takes them (e.g. --source 0) -->

## Status / Roadmap
- [x] Real-time YOLOv8 + OpenCV detection pipeline
- [ ] ROS2 node integration — in progress, to publish detections as
      ROS2 messages for downstream robotics use

## Tech stack
Python, OpenCV, Ultralytics YOLOv8, NumPy
