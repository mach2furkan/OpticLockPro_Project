# Object Tracking Application

This project contains two object tracking scripts:

1.  **`object_tracker.py`**: A Single-object tracker with smoothing.
2.  **`multi_object_tracker.py`**: A Multi-object tracker with advanced UI.

## Prerequisites

You need Python 3 installed. You also need to install the computer vision libraries.

### Install Dependencies

Run this command in your terminal:

```bash
pip install opencv-python opencv-contrib-python numpy
```

*If `pip` is not found, try `pip3` or `python3 -m pip`.*

## How to Run

### Run the Multi-Object Tracker (Recommended)

```bash
python3 multi_object_tracker.py
```

### Run the Single Tracker

```bash
python3 object_tracker.py
```

## Troubleshooting

*   **Camera not opening?**
    *   Ensure no other app is using the webcam.
    *   Change `video_source=0` to `1` in the code if you have multiple cameras.
    *   On macOS, you may need to grant Terminal permission to access the Camera in System Settings > Privacy & Security.
