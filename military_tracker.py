#!/usr/bin/env python3
"""
Military-Style Multi-Object Tracking & Recognition System
=========================================================

Architecture Overview
---------------------
1.  **MilitaryApp**: The main controller. Initializes the camera, detector, and tracker manager.
    It runs the main loop, balancing detection frequency (heavy) and tracking updates (fast).

2.  **YOLODetector**: Wraps the Ultralytics YOLOv8 model.
    -   Performs inference on frames.
    -   Returns structured detections (class, confidence, bbox).

3.  **TrackerManager**: The "Fusion Engine".
    -   **Data Association**: Matches new YOLO detections to existing OpenCV trackers using Intersection over Union (IoU).
        -   Matched -> Corrects the tracker drift.
        -   Unmatched -> Creates a new track.
    -   **Lifecycle**: Auto-removes tracks that are lost or exit the frame.
    -   **Manual Override**: Allows user to manually add/remove tracks via mouse.

4.  **TacticalHUD**: Renders the "Military" aesthetic.
    -   Draws corner brackets, status tables, crosshairs, and radar rings.
    -   Uses a color-coded threat system (Red for potential threats, Cyan for neutral).

Dependencies
------------
pip install opencv-python opencv-contrib-python numpy ultralytics
"""

import cv2
import numpy as np
import time
import sys
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict, Any

# Attempt to import YOLO
try:
    from ultralytics import YOLO
except ImportError:
    print("Error: 'ultralytics' library not found.")
    print("Please install: pip install ultralytics")
    sys.exit(1)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class MilitaryConfig:
    # System
    video_source: Any = 0
    width: int = 1280
    height: int = 720
    
    # AI / Detection
    model_name: str = "yolov8n.pt"  # nano model for speed, use 'yolov8s.pt' for accuracy
    conf_threshold: float = 0.5
    iou_match_threshold: float = 0.45  # IoU to consider a detection matching a track
    detection_interval: int = 5        # Run detection every N frames
    
    # Tracking
    tracker_type: str = 'csrt'
    max_tracks: int = 15
    max_lost_frames: int = 10          # Remove track after N lost frames
    
    # Visuals / HUD
    color_primary: Tuple[int, int, int] = (255, 255, 0)   # Cyan/Grid
    color_threat: Tuple[int, int, int] = (0, 0, 255)     # Red/Target
    color_text: Tuple[int, int, int] = (0, 255, 0)       # Green/Text
    font: int = cv2.FONT_HERSHEY_SIMPLEX


# -----------------------------------------------------------------------------
# Data Structures
# -----------------------------------------------------------------------------

@dataclass
class TrackedObject:
    obj_id: int
    tracker: Any  # OpenCV tracker
    bbox: Tuple[float, float, float, float]  # x, y, w, h
    class_name: str = "Manual"
    confidence: float = 1.0
    color: Tuple[int, int, int] = (0, 255, 0)
    
    active: bool = True
    lost_frames: int = 0
    last_update_frame: int = 0

    def get_center(self) -> Tuple[int, int]:
        return int(self.bbox[0] + self.bbox[2]/2), int(self.bbox[1] + self.bbox[3]/2)

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    class_name: str
    confidence: float


# -----------------------------------------------------------------------------
# AI Detection Layer
# -----------------------------------------------------------------------------

class YOLODetector:
    def __init__(self, config: MilitaryConfig):
        print(f"Loading YOLO model: {config.model_name}...")
        self.model = YOLO(config.model_name)
        self.config = config
        # Target classes to focus on (COCO indices)
        # 0:person, 2:car, 3:motorcycle, 5:bus, 7:truck
        self.target_classes = [0, 1, 2, 3, 5, 7, 15, 16, 63, 67] 

    def detect(self, frame: np.ndarray) -> List[Detection]:
        # Run inference
        results = self.model(frame, verbose=False, conf=self.config.conf_threshold)
        detections = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                
                # Check normalized class or filter
                # For this demo, we accept mostly everything but you can filter:
                # if cls_id not in self.target_classes: continue

                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                w = x2 - x1
                h = y2 - y1
                
                # Convert to (x, y, w, h)
                bbox = (int(x1), int(y1), int(w), int(h))
                class_name = self.model.names[cls_id]
                
                detections.append(Detection(bbox, class_name, conf))
                
        return detections


# -----------------------------------------------------------------------------
# Tracker Manager & Logic
# -----------------------------------------------------------------------------

class TrackerManager:
    def __init__(self, config: MilitaryConfig):
        self.config = config
        self.tracks: List[TrackedObject] = []
        self._next_id = 1

    def _create_cv_tracker(self):
        try:
            return cv2.legacy.TrackerCSRT_create()
        except:
            return cv2.TrackerCSRT_create()

    def _calculate_iou(self, boxA, boxB):
        # determine the (x, y)-coordinates of the intersection rectangle
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0] + boxA[2], boxB[0] + boxB[2])
        yB = min(boxA[1] + boxA[3], boxB[1] + boxB[3])

        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2] * boxA[3]
        boxBArea = boxB[2] * boxB[3]

        iou = interArea / float(boxAArea + boxBArea - interArea + 1e-6)
        return iou

    def update(self, frame: np.ndarray, detections: Optional[List[Detection]] = None):
        """
        The core logic:
        1. If detections provided: Associate them with existing tracks (fix drift, update class).
           - Create new tracks for unmatched high-conf detections.
        2. Always: Update OpenCV trackers for the current frame.
        3. Cleanup: Remove lost or timed-out tracks.
        """
        
        # 1. Update existing trackers to get current predicted position
        for track in self.tracks:
            success, box = track.tracker.update(frame)
            if success:
                track.bbox = box
                track.active = True
                track.lost_frames = 0
            else:
                track.active = False
                track.lost_frames += 1

        # 2. If we have new YOLO detections, perform Association (Data Fusion)
        if detections:
            used_detections = [False] * len(detections)
            
            for track in self.tracks:
                best_iou = 0
                best_idx = -1
                
                # Find best matching detection for this track
                for i, det in enumerate(detections):
                    if used_detections[i]: continue
                    
                    iou = self._calculate_iou(track.bbox, det.bbox)
                    if iou > best_iou:
                        best_iou = iou
                        best_idx = i
                
                # If strong match found, correct the tracker
                if best_iou > self.config.iou_match_threshold and best_idx != -1:
                    det = detections[best_idx]
                    track.bbox = det.bbox # Snap to YOLO box
                    track.class_name = det.class_name
                    track.confidence = det.confidence
                    track.tracker = self._create_cv_tracker() # Re-init tracker on new solid box
                    track.tracker.init(frame, track.bbox)
                    used_detections[best_idx] = True

            # Create NEW tracks for unmatched detections
            for i, det in enumerate(detections):
                if not used_detections[i] and len(self.tracks) < self.config.max_tracks:
                    self.add_track(frame, det.bbox, det.class_name, det.confidence)

        # 3. Cleanup dead tracks
        self.tracks = [t for t in self.tracks if t.lost_frames < self.config.max_lost_frames]

    def add_track(self, frame, bbox, class_name="Manual", conf=1.0):
        tracker = self._create_cv_tracker()
        tracker.init(frame, bbox)
        
        # Determine Color based on threat level
        # Threats = Red, Tech = Amber, Others = Cyan
        threats = ["person", "car", "truck"]
        if class_name in threats:
            color = (0, 0, 255) # Red
        else:
            color = (255, 255, 0) # Cyan
            
        t = TrackedObject(
            obj_id=self._next_id,
            tracker=tracker,
            bbox=bbox,
            class_name=class_name,
            confidence=conf,
            color=color
        )
        self.tracks.append(t)
        self._next_id += 1

    def remove_nearest_track(self, x, y):
        min_dist = 50 # pixels
        target = None
        for t in self.tracks:
            cx, cy = t.get_center()
            dist = math.hypot(cx - x, cy - y)
            if dist < min_dist:
                min_dist = dist
                target = t
        
        if target:
            self.tracks.remove(target)
            print(f"Removed Track ID {target.obj_id}")

    def clear(self):
        self.tracks.clear()


# -----------------------------------------------------------------------------
# Tactical HUD / Graphics
# -----------------------------------------------------------------------------

class TacticalHUD:
    def __init__(self, config: MilitaryConfig):
        self.config = config

    def draw_corner_rect(self, img, bbox, color, thickness=2, length=15):
        """Draws stylized corners instead of a full box."""
        x, y, w, h = map(int, bbox)
        # Top Left
        cv2.line(img, (x, y), (x + length, y), color, thickness)
        cv2.line(img, (x, y), (x, y + length), color, thickness)
        # Top Right
        cv2.line(img, (x + w, y), (x + w - length, y), color, thickness)
        cv2.line(img, (x + w, y), (x + w, y + length), color, thickness)
        # Bottom Left
        cv2.line(img, (x, y + h), (x + length, y + h), color, thickness)
        cv2.line(img, (x, y + h), (x, y + h - length), color, thickness)
        # Bottom Right
        cv2.line(img, (x + w, y + h), (x + w - length, y + h), color, thickness)
        cv2.line(img, (x + w, y + h), (x + w, y + h - length), color, thickness)

    def draw_hud(self, frame, manager: TrackerManager, fps: float):
        h, w = frame.shape[:2]
        
        # 1. Crosshair & Grid
        cx, cy = w // 2, h // 2
        cv2.line(frame, (cx - 20, cy), (cx + 20, cy), (0, 100, 0), 1)
        cv2.line(frame, (cx, cy - 20), (cx, cy + 20), (0, 100, 0), 1)
        cv2.circle(frame, (cx, cy), 100, (0, 50, 0), 1)
        
        # 2. Tracks
        for t in manager.tracks:
            if not t.active: continue
            
            x, y, w_box, h_box = map(int, t.bbox)
            self.draw_corner_rect(frame, t.bbox, t.color)
            
            # Label
            label = f"ID:{t.obj_id} {t.class_name.upper()} {int(t.confidence*100)}%"
            cv2.putText(frame, label, (x, y - 8), self.config.font, 0.4, t.color, 1)

        # 3. Side Panel (Tactical Table)
        panel_w = 250
        cv2.rectangle(frame, (w - panel_w, 0), (w, h), (0, 0, 0), -1) # Black BG
        # Blend
        # (Actually, OpenCV drawing is destructive, so we can't easily alpha-blend just a rect efficiently without overlay copy.
        # simpler to just draw solid or use lines for 'hollow' look).
        # Let's verify alpha blend logic for better looks:
        overlay = frame.copy()
        cv2.rectangle(overlay, (w - panel_w, 0), (w, h), (0, 20, 0), -1)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        
        # Table Header
        x_start = w - panel_w + 10
        y_start = 30
        cv2.putText(frame, "TRACKING STATUS", (x_start, y_start), self.config.font, 0.5, (0, 255, 0), 2)
        
        y_cur = y_start + 30
        cv2.putText(frame, "ID  CLASS      CONF", (x_start, y_cur), self.config.font, 0.4, (0, 200, 200), 1)
        y_cur += 10
        cv2.line(frame, (x_start, y_cur), (w-10, y_cur), (0, 100, 0), 1)
        y_cur += 20
        
        # Table Rows
        for t in manager.tracks:
            status_col = (0, 255, 0) if t.active else (0, 0, 255)
            row_txt = f"{t.obj_id:<3} {t.class_name[:9]:<9} {int(t.confidence*100):>3}%"
            cv2.putText(frame, row_txt, (x_start, y_cur), self.config.font, 0.4, status_col, 1)
            y_cur += 20
            
        # 4. Bottom Info
        cv2.putText(frame, f"FPS: {fps:.1f}", (20, h - 20), self.config.font, 0.6, (0, 255, 0), 2)
        hint = "LMB+DRAG: LOCK | RMB: UNLOCK | C: CLEAR | Q: QUIT"
        cv2.putText(frame, hint, (220, h - 20), self.config.font, 0.5, (0, 200, 0), 1)


# -----------------------------------------------------------------------------
# Main App
# -----------------------------------------------------------------------------

class MilitaryApp:
    def __init__(self):
        self.config = MilitaryConfig()
        self.cap = cv2.VideoCapture(self.config.video_source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
        
        self.detector = YOLODetector(self.config)
        self.manager = TrackerManager(self.config)
        self.hud = TacticalHUD(self.config)
        
        # Mouse State
        self.drawing = False
        self.start_pt = (0, 0)
        self.curr_pt = (0, 0)
        
        # Frame Counter
        self.frame_cnt = 0
        self.last_frame = None

    def mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.drawing = True
            self.start_pt = (x, y)
            self.curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.drawing:
                self.curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.drawing:
                self.drawing = False
                x1, y1 = self.start_pt
                x2, y2 = x, y
                bbox = (min(x1,x2), min(y1,y2), abs(x1-x2), abs(y1-y2))
                if bbox[2] * bbox[3] > 400 and self.last_frame is not None:
                    self.manager.add_track(self.last_frame, bbox, "MANUAL", 1.0)
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.manager.remove_nearest_track(x, y)

    def run(self):
        if not self.cap.isOpened():
            print("Error opening video source")
            return

        print("Starting Military Tracker...")
        cv2.namedWindow("Tactical Feed")
        cv2.setMouseCallback("Tactical Feed", self.mouse_cb)
        
        prev_time = time.time()
        
        while True:
            ret, frame = self.cap.read()
            if not ret: break
            
            self.last_frame = frame # Store for mouse callback access
            self.frame_cnt += 1
            
            # 1. Detection (Interval)
            detections = None
            if self.frame_cnt % self.config.detection_interval == 0:
                detections = self.detector.detect(frame)
            
            # 2. Tracking & Fusion
            self.manager.update(frame, detections)
            
            # 3. Draw
            fps = 1.0 / (time.time() - prev_time + 1e-6)
            prev_time = time.time()
            
            self.hud.draw_hud(frame, self.manager, fps)
            
            if self.drawing:
                cv2.rectangle(frame, self.start_pt, self.curr_pt, (255, 255, 255), 1)

            cv2.imshow("Tactical Feed", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q') or key == 27:
                break
            elif key == ord('c'):
                self.manager.clear()

        self.cap.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    app = MilitaryApp()
    app.run()
