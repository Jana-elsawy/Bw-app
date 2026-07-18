# 🎳 RC-Car Bowling Score Detection

A computer vision-based Android application that automatically detects and scores fallen bowling pins for an RC-car bowling game. The system uses a custom-trained YOLOv8 model for real-time object detection and ByteTrack for stable object tracking, and is fully deployed offline using TensorFlow Lite.

## Features

- 🎯 Real-time bowling pin detection using YOLOv8
- 📊 Automatic score calculation based on detected fallen pins
- 🔄 ByteTrack integration with centroid-based ID stabilization to prevent double-counting
- 📱 Fully offline Android application using TensorFlow Lite (INT8)
- 📷 CameraX integration for real-time camera inference
- 🚗 RC-car path visualization during gameplay

## Technologies

- Python
- YOLOv8 (Ultralytics)
- Roboflow
- ByteTrack
- TensorFlow Lite (INT8)
- Kotlin
- Android Studio
- CameraX
- OpenCV (if used)

## Model Performance

| Metric | Score |
|---------|------:|
| mAP@0.5 | **0.930** |

## Dataset

A custom multi-class bowling pin dataset was created and annotated using Roboflow for training and evaluation.

## Project Pipeline

1. Collect and annotate bowling pin images using Roboflow.
2. Train and fine-tune a YOLOv8 object detection model.
3. Evaluate model performance using mAP metrics.
4. Integrate ByteTrack for robust object tracking.
5. Convert the trained model to TensorFlow Lite (INT8).
6. Deploy the model in an offline Android application using Kotlin and CameraX.

## Results

- Accurate real-time bowling pin detection
- Stable object tracking without duplicate counting
- Fully offline mobile inference
- Efficient deployment optimized for Android devices

## Repository Structure

```
app/        # Android application
backend/    # Python model training and inference
```

## Future Improvements

- Support additional bowling game modes
- Improve inference speed on lower-end devices
- Cloud synchronization for game statistics
- Multiplayer score tracking

## Authors

Developed by **Jana Elsawy** 
