#!/usr/bin/env python3
"""
Real-Time Object Tracking Application
=====================================

Architecture Overview
---------------------
This application is designed with a modular, class-based architecture to ensure extensibility and robustness.
Key components include:

- **TrackerConfig**: A dataclass that centralizes all configuration parameters (camera index, tracker type, UI colors, smoothing factors).
  This avoids magic numbers and makes the system easily tunable.

- **ObjectTracker**: A wrapper class around the OpenCV tracking API.
  - It abstracts the specific tracker implementation (CSRT, KCF, MOSSE), allowing for easy swapping of algorithms.
  - It implements a 'Smoothing' layer using an Exponential Moving Average (EMA) filter to reduce bounding box jitter, critical for production quality.
  - It handles tracking state and creates a consistent interface (`initialize`, `update`).

- **MouseHandler**: Encapsulate all mouse interaction logic.
  - It manages the state machine for Region of Interest (ROI) selection (Idle -> Selecting -> Selected).
  - This separation ensures the main loop remains clean and focused on frame processing.

- **VideoTrackingApp**: The main controller class.
  - manages the application lifecycle (setup, loop, teardown).
  - Integrates the Tracker, MouseHandler, and VideoCapture components.
  - Handles the main event loop, FPS calculation, and visualization.

Usage
-----
1. Run the script: `python object_tracker.py`
2. The webcam feed will open.
3. **Click and Drag** a rectangle around the object you want to track.
4. Release the mouse to start tracking.
5. Press **'r'** to reset the tracker and select a new object.
6. Press **'q'** or **ESC** to quit.

Dependencies:
    pip install opencv-python opencv-contrib-python numpy
"""

import cv2
import numpy as np
import time
import sys
from dataclasses import dataclass
from typing import Optional, Tuple, Any

# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class TrackerConfig:
    """Configuration parameters for the Object Tracker Application."""
    # Video Source
    video_source: Any = 0  # 0 for webcam, or path to video file
    
    # Tracker Settings
    # Options: 'csrt' (accurate, slower), 'kcf' (faster, less accurate), 'mosse' (fastest)
    tracker_type: str = 'csrt'
    
    # Smoothing Settings
    enable_smoothing: bool = True
    smoothing_factor: float = 0.7  # Alpha for EMA: 1.0 = no smoothing, 0.1 = lots of smoothing
    
    # Visuals
    window_name: str = "Real-Time Object Tracker"
    bbox_color: Tuple[int, int, int] = (0, 255, 0)      # Green
    bbox_lost_color: Tuple[int, int, int] = (0, 0, 255) # Red
    text_color: Tuple[int, int, int] = (0, 255, 0)
    roi_select_color: Tuple[int, int, int] = (255, 0, 0) # Blue
    
    # Performance
    target_width: int = 960  # Initial resize width (set None to disable resizing)


# -----------------------------------------------------------------------------
# Core Tracking Class
# -----------------------------------------------------------------------------

class ObjectTracker:
    """
    Wrapper around OpenCV trackers with added functionality like jitter smoothing.
    """
    def __init__(self, config: TrackerConfig):
        self.config = config
        self.tracker = None
        self.smoothed_bbox = None  # (x, y, w, h)
        self.is_tracking = False

    def _create_tracker(self):
        """Factory method to create OpenCV tracker instances."""
        idx = self.config.tracker_type.lower()
        
        # Note: Tracker creation depends on OpenCV version. 
        # Attempting to use legacy API which is common in opencv-contrib-python
        try:
            if idx == 'csrt':
                return cv2.legacy.TrackerCSRT_create()
            elif idx == 'kcf':
                return cv2.legacy.TrackerKCF_create()
            elif idx == 'mosse':
                return cv2.legacy.TrackerMOSSE_create()
            else:
                # Fallback or simplified creation for newer OpenCV if legacy not found
                # For standard opencv-python, these might not exist without 'legacy' module
                print(f"Warning: Tracker type '{idx}' not explicitly handled or requires opencv-contrib-python.")
                print("Defaulting to CSRT via direct call if available...")
                return cv2.TrackerCSRT_create() 
        except AttributeError as e:
            print(f"Error creating tracker: {e}")
            print("Ensure you have 'opencv-contrib-python' installed.")
            print("Try: pip install opencv-contrib-python")
            sys.exit(1)

    def initialize(self, frame: np.ndarray, bbox: Tuple[int, int, int, int]):
        """
        Initialize the tracker with a generic frame and bounding box.
        
        Args:
            frame: The current video frame.
            bbox: Tuple (x, y, w, h) defining the region of interest.
        """
        self.tracker = self._create_tracker()
        self.tracker.init(frame, bbox)
        self.smoothed_bbox = float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])
        self.is_tracking = True
        print(f"Tracker initialized: {self.config.tracker_type.upper()} on ROI {bbox}")

    def update(self, frame: np.ndarray) -> Tuple[bool, Optional[Tuple[int, int, int, int]]]:
        """
        Update the tracker with the new frame.
        
        Returns:
            success (bool): True if tracking is successful.
            bbox (tuple): The tracked bounding box (x, y, w, h) or None if lost.
        """
        if not self.is_tracking or self.tracker is None:
            return False, None

        success, box = self.tracker.update(frame)

        if success:
            if self.config.enable_smoothing:
                box = self._apply_smoothing(box)
            else:
                box = tuple(map(float, box))
                
            return True, tuple(map(int, box))
        else:
            return False, None

    def _apply_smoothing(self, current_box: Tuple[float, float, float, float]) -> Tuple[float, float, float, float]:
        """
        Apply Exponential Moving Average (EMA) to smooth bounding box coordinates.
        This helps reduce 'shaking' of the box when the object is stationary.
        """
        if self.smoothed_bbox is None:
            self.smoothed_bbox = current_box
            return current_box

        x, y, w, h = current_box
        sx, sy, sw, sh = self.smoothed_bbox
        alpha = self.config.smoothing_factor

        # EMA formula: S_t = alpha * Y_t + (1 - alpha) * S_{t-1}
        nx = alpha * x + (1 - alpha) * sx
        ny = alpha * y + (1 - alpha) * sy
        nw = alpha * w + (1 - alpha) * sw
        nh = alpha * h + (1 - alpha) * sh

        self.smoothed_bbox = (nx, ny, nw, nh)
        return self.smoothed_bbox

    def reset(self):
        """Reset the tracker state."""
        self.tracker = None
        self.is_tracking = False
        self.smoothed_bbox = None


# -----------------------------------------------------------------------------
# Input Handling
# -----------------------------------------------------------------------------

class MouseHandler:
    """Handles mouse events for defining the ROI."""
    def __init__(self, window_name: str):
        self.window_name = window_name
        self.roi_start = (0, 0)
        self.roi_end = (0, 0)
        self.selecting = False
        self.selection_done = False
        self.roi = (0, 0, 0, 0)  # x, y, w, h

    def register_callback(self):
        cv2.setMouseCallback(self.window_name, self._mouse_callback)

    def _mouse_callback(self, event, x, y, flags, param):
        # Start selection
        if event == cv2.EVENT_LBUTTONDOWN:
            self.roi_start = (x, y)
            self.roi_end = (x, y)
            self.selecting = True
            self.selection_done = False

        # Update selection while dragging
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.selecting:
                self.roi_end = (x, y)

        # Finalize selection
        elif event == cv2.EVENT_LBUTTONUP:
            self.selecting = False
            self.roi_end = (x, y)
            
            # Calculate width and height
            x1, y1 = self.roi_start
            x2, y2 = self.roi_end
            
            # Ensure coordinates are top-left to bottom-right
            top_left_x = min(x1, x2)
            top_left_y = min(y1, y2)
            width = abs(x1 - x2)
            height = abs(y1 - y2)
            
            # Only accept reasonable ROI sizes
            if width > 10 and height > 10:
                self.roi = (top_left_x, top_left_y, width, height)
                self.selection_done = True
                print(f"ROI selected: {self.roi}")
            else:
                print("ROI too small, ignored.")
                self.selection_done = False

    def get_current_selection_rect(self):
        """Returns the current rectangle being drawn by the user."""
        x1, y1 = self.roi_start
        x2, y2 = self.roi_end
        return (min(x1, x2), min(y1, y2)), (max(x1, x2), max(y1, y2))

    def reset(self):
        self.selecting = False
        self.selection_done = False
        self.roi = (0, 0, 0, 0)


# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------

class VideoTrackingApp:
    def __init__(self, config: TrackerConfig):
        self.config = config
        self.cap = cv2.VideoCapture(config.video_source)
        
        self.tracker = ObjectTracker(config)
        self.mouse_handler = MouseHandler(config.window_name)
        
        self.fps = 0.0
        self.frame_count = 0
        self.start_time = time.time()

    def run(self):
        """Main execution loop."""
        if not self.cap.isOpened():
            print(f"Error: Could not open video source {self.config.video_source}")
            return

        print(f"Starting {self.config.window_name}...")
        print("Controls: \n  - Drag mouse to select object\n  - 'r': Reset tracker\n  - 'q': Quit")
        
        cv2.namedWindow(self.config.window_name)
        self.mouse_handler.register_callback()

        while True:
            ret, frame = self.cap.read()
            if not ret:
                print("End of video stream or error reading frame.")
                break

            # Resize for performance and consistency
            if self.config.target_width:
                h, w = frame.shape[:2]
                scale = self.config.target_width / w
                frame = cv2.resize(frame, (self.config.target_width, int(h * scale)))

            # State: Tracking
            if self.tracker.is_tracking:
                success, bbox = self.tracker.update(frame)
                
                if success:
                    # Draw bounding box
                    x, y, w, h = bbox
                    cv2.rectangle(frame, (x, y), (x + w, y + h), self.config.bbox_color, 2)
                    cv2.putText(frame, "Tracking", (x, y - 10), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.config.bbox_color, 2)
                else:
                    # Tracking failure
                    cv2.putText(frame, "LOST TRACKING", (50, 80), 
                                cv2.FONT_HERSHEY_SIMPLEX, 0.75, self.config.bbox_lost_color, 2)
                    # Optional: Draw dashed line or last known position could be added here

            # State: User Selecting ROI
            elif self.mouse_handler.selecting:
                pt1, pt2 = self.mouse_handler.get_current_selection_rect()
                cv2.rectangle(frame, pt1, pt2, self.config.roi_select_color, 2)
                cv2.putText(frame, "Select Object...", (pt1[0], pt1[1]-10), 
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.config.roi_select_color, 2)

            # Check if selection was just finished
            if self.mouse_handler.selection_done and not self.tracker.is_tracking:
                self.tracker.initialize(frame, self.mouse_handler.roi)
                self.mouse_handler.selection_done = False # Clear flag

            # UI Info
            self._update_fps()
            self._draw_hud(frame)

            cv2.imshow(self.config.window_name, frame)

            # Keyboard Controls
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:  # q or ESC
                break
            elif key == ord('r'):
                print("Resetting tracker.")
                self.tracker.reset()
                self.mouse_handler.reset()

        self.cleanup()

    def _update_fps(self):
        self.frame_count += 1
        elapsed = time.time() - self.start_time
        if elapsed > 1.0:
            self.fps = self.frame_count / elapsed
            self.frame_count = 0
            self.start_time = time.time()

    def _draw_hud(self, frame):
        # FPS
        cv2.putText(frame, f"FPS: {int(self.fps)}", (10, 30), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, self.config.text_color, 2)
        
        # Instructions
        if not self.tracker.is_tracking:
             cv2.putText(frame, "Click & Drag to Track Object | 'q' to Quit", (10, frame.shape[0] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.config.text_color, 2)
        else:
             cv2.putText(frame, "'r' to Reset | 'q' to Quit", (10, frame.shape[0] - 20), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, self.config.text_color, 2)

    def cleanup(self):
        self.cap.release()
        cv2.destroyAllWindows()
        print("Application exited cleanly.")

# -----------------------------------------------------------------------------
# Entry Point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    # Extensibility Note:
    # To use a video file instead of webcam, change video_source below:
    # e.g., video_source = "path/to/video.mp4"
    config = TrackerConfig(
        video_source=0,          # Default webcam
        tracker_type='csrt',     # 'csrt', 'kcf', or 'mosse'
        enable_smoothing=True,   # Jitter reduction
        target_width=960         # Resize width
    )
    
    app = VideoTrackingApp(config)
    try:
        app.run()
    except KeyboardInterrupt:
        app.cleanup()
