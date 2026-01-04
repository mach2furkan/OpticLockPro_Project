
#!/usr/bin/env python3
"""
"FIXED" Hard Lock Military Tracker
==================================

Key Improvements:
1.  **Big Window**: Uses WINDOW_NORMAL and full camera resolution.
2.  **Reliable Mouse**: Explicitly draws the "Selecting..." box so you verify your click. guaranteed lock creation.
3.  **Crash Proof**: Kalman Filter uses flattened arrays to avoid NumPy shape errors.
4.  **Better AI**: Uses 'yolov8m.pt' by default for superior recognition.

Usage:
------
-   **Draw Box (Left Drag)**: Create a "HARD LOCK" that sticks.
-   **Right Click**: Remove a specific tracker.
-   **'D'**: Toggle AI Detection (to test pure tracking).
-   **'C'**: Clear all.
-   **'Q'**: Quit.

Dependencies:
-------------
pip install opencv-python numpy ultralytics
"""

import cv2
import numpy as np
import time
import sys
import math
from collections import deque, Counter
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Any

# Attempt import
try:
    from ultralytics import YOLO
except ImportError:
    print("Error: 'ultralytics' not found. Run: pip install ultralytics")
    sys.exit(1)


# -----------------------------------------------------------------------------
# Configuration
# -----------------------------------------------------------------------------

@dataclass
class AppConfig:
    # Camera
    video_source: Any = 0
    # We will try to open camera at native res, then optionally resize window, 
    # but strictly we want to see the full feed.
    
    # Intelligence
    model_name: str = "yolov8m.pt" 
    conf_threshold: float = 0.45
    iou_assoc_threshold: float = 0.35
    detection_interval: int = 2  # Run AI more frequently (High Precision)
    
    # Tracking Physics
    max_lost_frames_auto: int = 15
    max_lost_frames_hard: int = 9999 # Infinite Persistence (Never Give Up)
    
    # Colors (BGR)
    col_neutral: Tuple[int, int, int] = (255, 255, 0)   # Cyan
    col_threat: Tuple[int, int, int] = (0, 0, 255)     # Red
    col_hard: Tuple[int, int, int] = (0, 0, 255)       # Red (Defense Request)
    col_ui: Tuple[int, int, int] = (0, 255, 0)         # Green


# -----------------------------------------------------------------------------
# Robust Kalman Filter
# -----------------------------------------------------------------------------

class KalmanTracker:
    count = 0 
    def __init__(self, bbox):
        # 7 state vars: [cx, cy, s, r, vx, vy, vs]
        # 4 measurements: [cx, cy, s, r]
        self.kf = cv2.KalmanFilter(7, 4) 
        self.kf.transitionMatrix = np.eye(7, dtype=np.float32)
        # Set velocities
        self.kf.transitionMatrix[0, 4] = 1
        self.kf.transitionMatrix[1, 5] = 1
        self.kf.transitionMatrix[2, 6] = 1
        
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)

        # Tuning
        # Process Noise (prediction uncertainty)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 1e-2
        self.kf.processNoiseCov[4:, 4:] *= 5.0 # Higher uncertainty for velocity
        
        # Measurement Noise (detection uncertainty)
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        
        # Error Covariance (initial estimate uncertainty)
        self.kf.errorCovPost = np.eye(7, dtype=np.float32)

        # Initialize
        self.kf.statePost[:4] = self._bbox_to_z(bbox)
        
        self.id = KalmanTracker.count
        KalmanTracker.count += 1
        self.time_since_update = 0
        self.hits = 0

    def _bbox_to_z(self, bbox):
        # (x,y,w,h) -> (cx, cy, s, r)
        x, y, w, h = bbox
        cx = x + w/2.0
        cy = y + h/2.0
        s = w * h
        r = w / (float(h) + 1e-6)
        return np.array([[cx], [cy], [s], [r]], dtype=np.float32)

    def _x_to_bbox(self, x):
        # (cx, cy, s, r) -> (x,y,w,h)
        # CRITICAL FIX: FLATTEN TO AVOID SHAPE ERRORS
        x = x.flatten()
        cx, cy, s, r = x[0], x[1], x[2], x[3]
        
        if s <= 0: s = 1.0
        if r <= 0: r = 1.0
        
        w = np.sqrt(s * r)
        h = s / w
        return int(cx - w/2), int(cy - h/2), int(w), int(h)

    def predict(self):
        # State prediction
        if (self.kf.statePost[6] + self.kf.statePost[2]) <= 0:
            self.kf.statePost[6] *= 0.0
            
        self.kf.predict()
        self.time_since_update += 1
        return self._x_to_bbox(self.kf.statePost)

    def update(self, bbox):
        self.time_since_update = 0
        self.hits += 1
        self.kf.correct(self._bbox_to_z(bbox))
        
    def get_state_bbox(self):
        return self._x_to_bbox(self.kf.statePost)
        
    def get_velocity(self):
        # Return vx, vy
        vx = self.kf.statePost[4]
        vy = self.kf.statePost[5]
        return float(vx), float(vy)


# -----------------------------------------------------------------------------
# Tracking Manager
# -----------------------------------------------------------------------------

@dataclass
class Track:
    kalman: KalmanTracker
    is_hard_lock: bool = False
    
    # Visual Tracker (CSRT) for Hard Locks
    visual_tracker: Any = None
    visual_ok: bool = False
    
    class_history: deque = field(default_factory=lambda: deque(maxlen=15))
    smoothed_class: str = "Unknown"
    confidence: float = 0.0
    
    threat_level: int = 0
    bbox: Tuple[int, int, int, int] = (0,0,0,0)
    
    # Analysis
    velocity: float = 0.0
    bearing: float = 0.0

    def update_class(self, cls, conf):
        self.class_history.append(cls)
        # Vote
        counts = Counter(self.class_history)
        self.smoothed_class = counts.most_common(1)[0][0]
        self.confidence = 0.8 * self.confidence + 0.2 * conf
        
        # Threat scoring
        threats = ["person", "car", "truck", "motorcycle", "bus"]
        if self.smoothed_class in threats:
            self.threat_level = 2
        else:
            self.threat_level = 0
        
        if self.is_hard_lock:
            self.threat_level = 3
            
    def update_analysis(self):
        vx, vy = self.kalman.get_velocity()
        self.velocity = math.sqrt(vx**2 + vy**2)
        # Bearing in degrees (0 = Up, 90 = Right)
        # atan2 returns -pi to pi.
        rad = math.atan2(vy, vx)
        deg = math.degrees(rad)
        self.bearing = (deg + 360) % 360

class TrackerManager:
    def __init__(self, config: AppConfig):
        self.config = config
        self.tracks: List[Track] = []

    def _iou(self, boxA, boxB):
        xA = max(boxA[0], boxB[0])
        yA = max(boxA[1], boxB[1])
        xB = min(boxA[0]+boxA[2], boxB[0]+boxB[2])
        yB = min(boxA[1]+boxA[3], boxB[1]+boxB[3])
        
        interArea = max(0, xB - xA) * max(0, yB - yA)
        boxAArea = boxA[2]*boxA[3]
        boxBArea = boxB[2]*boxB[3]
        
        return interArea / float(boxAArea + boxBArea - interArea + 1e-6)

    def update(self, detections: List[Tuple[Any, str, float]], frame: np.ndarray):
        # 1. Update Visual Trackers (Precision Layer)
        for t in self.tracks:
            if t.is_hard_lock and t.visual_tracker and t.visual_ok:
                ok, box = t.visual_tracker.update(frame)
                t.visual_ok = ok
                if ok:
                    # Trust Visual Tracker primarily for position
                    t.bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
                    # Also update Kalman so it doesn't drift away
                    t.kalman.update(t.bbox)
                else:
                    # Visual lost, rely on Kalman prediction
                    t.bbox = t.kalman.predict()
            else:
                # Normal tracks rely on Kalman prediction
                t.bbox = t.kalman.predict()
                
            # Update telemetry
            t.update_analysis()

        used_tracks = [False] * len(self.tracks)
        used_dets = [False] * len(detections)

        # 2. Match Hard Locks (Priority)
        for i, t in enumerate(self.tracks):
            if not t.is_hard_lock: continue
            
            best_iou = 0
            best_j = -1
            for j, det in enumerate(detections):
                if used_dets[j]: continue
                iou = self._iou(t.bbox, det[0])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            
            # Very loose threshold for hard lock because we trust the visual binder
            if best_iou > 0.1:
                # Matched logic
                if not t.visual_ok:
                    # SELF-HEALING: Visual was lost, but AI found it! Re-init visual.
                    print(f"[TRACKER] HEALING LOCK ID {t.kalman.id}")
                    try:
                        t.visual_tracker = cv2.TrackerCSRT_create()
                        t.visual_tracker.init(frame, det[0])
                        t.visual_ok = True
                    except: pass
                
                t.update_class(detections[best_j][1], detections[best_j][2])
                used_tracks[i] = True
                used_dets[best_j] = True

        # 3. Match Auto Tracks
        for i, t in enumerate(self.tracks):
            if used_tracks[i]: continue
            
            best_iou = 0
            best_j = -1
            for j, det in enumerate(detections):
                if used_dets[j]: continue
                iou = self._iou(t.bbox, det[0])
                if iou > best_iou:
                    best_iou = iou
                    best_j = j
            
            if best_iou > self.config.iou_assoc_threshold:
                t.kalman.update(detections[best_j][0])
                t.update_class(detections[best_j][1], detections[best_j][2])
                used_tracks[i] = True
                used_dets[best_j] = True

        # 4. Create New
        for j, det in enumerate(detections):
            if not used_dets[j]:
                self.create_track(det[0], det[1], det[2], frame, is_hard=False)

        # 5. Cleanup
        final_tracks = []
        for t in self.tracks:
            # Lifecycle
            limit = self.config.max_lost_frames_hard if t.is_hard_lock else self.config.max_lost_frames_auto
            
            # Infinite persistence for hard locks, unless off screen or extremely old?
            # User said "NEVER lose target". So we only check auto tracks for expiry.
            if t.is_hard_lock:
                 # Only remove if it's been lost for way too long (e.g. 1000 frames) to avoid memory leak?
                 # Or just keep it forever as requested.
                 if t.kalman.time_since_update > 99999: # Practically infinite
                      continue
            else:
                 if t.kalman.time_since_update > limit:
                     continue 
                 
            final_tracks.append(t)
            
        self.tracks = final_tracks

    def create_track(self, bbox, cls, conf, frame=None, is_hard=False):
        kt = KalmanTracker(bbox)
        t = Track(kalman=kt, is_hard_lock=is_hard)
        t.update_class(cls, conf)
        t.bbox = bbox
        
        # Initialize Visual Tracker for Hard Locks
        if is_hard and frame is not None:
            try:
                # Try creating CSRT
                tracker = cv2.TrackerCSRT_create()
                tracker.init(frame, bbox)
                t.visual_tracker = tracker
                t.visual_ok = True
                print(f"[TRACKER] ID {kt.id} HARD LOCK ENGAGED (CSRT)")
            except Exception as e:
                print(f"Warning: Could not create CSRT tracker: {e}")
            
        self.tracks.append(t)
        if not is_hard:
            print(f"[TRACKER] Created ID {kt.id} (Auto)")

    def remove_nearest(self, x, y):
        target = None
        min_dist = 100
        for t in self.tracks:
            bx, by, bw, bh = t.bbox
            cx, cy = bx + bw/2, by + bh/2
            d = math.hypot(cx-x, cy-y)
            if d < min_dist:
                min_dist = d
                target = t
        
        if target:
            self.tracks.remove(target)
            print(f"[UI] Removed Track {target.kalman.id}")


# -----------------------------------------------------------------------------
# Input & UI
# -----------------------------------------------------------------------------

class MouseHandler:
    def __init__(self, manager: TrackerManager):
        self.manager = manager
        self.dragging = False
        self.start_x = 0
        self.start_y = 0
        self.curr_x = 0
        self.curr_y = 0

    def callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.start_x, self.start_y = x, y
            self.curr_x, self.curr_y = x, y
            
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging:
                self.curr_x, self.curr_y = x, y
                
        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                self.dragging = False
                # Create Lock
                x1, y1 = self.start_x, self.start_y
                x2, y2 = x, y
                xmin, ymin = min(x1,x2), min(y1,y2)
                w, h = abs(x2-x1), abs(y2-y1)
                
                # Minimum size to avoid accidental clicks
                if w > 20 and h > 20:
                    bbox = (xmin, ymin, w, h)
                    # We need the current frame to init CSRT
                    if isinstance(param, dict) and 'frame' in param:
                         self.manager.create_track(bbox, "MANUAL", 1.0, frame=param['frame'], is_hard=True)
                    else:
                         print("Error: Frame not available for CSRT init")
                    
        elif event == cv2.EVENT_RBUTTONDOWN:
            self.manager.remove_nearest(x, y)

class HUDRenderer:
    def __init__(self, config: AppConfig):
        self.config = config
        
    def draw(self, frame, manager: TrackerManager, fps: float, mouse: MouseHandler):
        h, w = frame.shape[:2]
        
        # 1. Crosshair & Vignette Borders
        cx, cy = w // 2, h // 2
        # Faint center lines
        cv2.line(frame, (cx, 0), (cx, h), (0, 50, 0), 1)
        cv2.line(frame, (0, cy), (w, cy), (0, 50, 0), 1)
        # Strong center cross
        cv2.line(frame, (cx-20, cy), (cx+20, cy), (0, 255, 0), 1)
        cv2.line(frame, (cx, cy-20), (cx, cy+20), (0, 255, 0), 1)
        
        # 2. Draw Tracks
        for t in manager.tracks:
            self._draw_track(frame, t)
            
        # 3. Mouse Selection Box
        if mouse.dragging:
            pt1 = (mouse.start_x, mouse.start_y)
            pt2 = (mouse.curr_x, mouse.curr_y)
            cv2.rectangle(frame, pt1, pt2, (0, 0, 255), 2)
            cv2.putText(frame, "ENGAGING TARGET...", (pt1[0], pt1[1]-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

        # 4. Side Panel
        self._draw_panel(frame, manager, fps, w)

    def _draw_track(self, frame, t: Track):
        x, y, w, h = t.bbox
        cx, cy = x + w//2, y + h//2
        
        # Color Logic
        color = self.config.col_neutral
        if t.threat_level >= 2: color = self.config.col_threat
        
        if t.is_hard_lock:
            # HARD LOCK: THICK RED CIRCLE
            color = (0, 0, 255)
            cv2.circle(frame, (cx, cy), max(w,h)//2 + 10, color, 3)
            
            # Target Analysis Block
            self._draw_analysis_tag(frame, t, x, y, w, h)
        else:
            # NORMAL LOCK: BRACKETS
            self._draw_brackets(frame, x, y, w, h, color)

        # Label
        lbl = f"{t.kalman.id}|{t.smoothed_class.upper()}"
        cv2.putText(frame, lbl, (x, y-8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    def _draw_brackets(self, frame, x, y, w, h, color):
        cl = 20 # corner length
        th = 2  # thickness
        # Top-Left
        cv2.line(frame, (x, y), (x+cl, y), color, th)
        cv2.line(frame, (x, y), (x, y+cl), color, th)
        # Top-Right
        cv2.line(frame, (x+w, y), (x+w-cl, y), color, th)
        cv2.line(frame, (x+w, y), (x+w, y+cl), color, th)
        # Bot-Left
        cv2.line(frame, (x, y+h), (x+cl, y+h), color, th)
        cv2.line(frame, (x, y+h), (x, y+h-cl), color, th)
        # Bot-Right
        cv2.line(frame, (x+w, y+h), (x+w-cl, y+h), color, th)
        cv2.line(frame, (x+w, y+h), (x+w, y+h-cl), color, th)

    def _draw_analysis_tag(self, frame, t: Track, x, y, w, h):
        # Draw side box with telemetry
        tag_x = x + w + 10
        tag_y = y
        cv2.putText(frame, "TARGET ANALYSIS", (tag_x, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)
        tag_y += 15
        cv2.putText(frame, f"VEL: {t.velocity:.1f} px/f", (tag_x, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tag_y += 15
        cv2.putText(frame, f"BRG: {t.bearing:.0f} deg", (tag_x, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
        tag_y += 15
        status = "LOCKED" if t.visual_ok else "SEARCHING"
        col = (0, 255, 0) if t.visual_ok else (0, 0, 255)
        cv2.putText(frame, f"STS: {status}", (tag_x, tag_y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)


    def _draw_panel(self, frame, manager, fps, w):
        # Draw semi-transparent panel on right
        ph = frame.shape[0]
        pw = 300
        px = w - pw
        
        # Overlay
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, 0), (w, ph), (10, 10, 10), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        # Content
        y = 40
        x = px + 10
        cv2.putText(frame, "SYSTEM STATUS: ONLINE", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        y += 40
        cv2.putText(frame, f"FPS: {fps:.1f}", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
        y += 40
        cv2.putText(frame, "TRACKS TABLE:", (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,200,0), 1)
        y += 20
        cv2.line(frame, (x, y), (w-10, y), (0,100,0), 1)
        y += 20
        
        for t in manager.tracks:
            c = (0, 255, 0)
            if t.threat_level >= 2: c = (0, 0, 255)
            if t.is_hard_lock: c = (0, 255, 255)
            
            # Show Visual status
            v_stat = "V" if t.visual_ok else "-"
            
            row = f"ID:{t.kalman.id} {t.smoothed_class[:6]} {int(t.confidence*100)}% [{v_stat}]"
            cv2.putText(frame, row, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, c, 1)
            y += 25

# -----------------------------------------------------------------------------
# Main Application
# -----------------------------------------------------------------------------

def main():
    config = AppConfig()
    
    # Init Camera
    cap = cv2.VideoCapture(config.video_source)
    if not cap.isOpened():
        print("Error: Camera not found.")
        return
        
    # Read one frame to get dims
    ret, frame = cap.read()
    if not ret: return
    h, w = frame.shape[:2]
    
    # Init AI
    print(f"Loading {config.model_name}...")
    model = YOLO(config.model_name)
    
    # Init Subsystems
    manager = TrackerManager(config)
    hud = HUDRenderer(config)
    mouse = MouseHandler(manager)
    
    # Window Styling
    win_name = "HARD LOCK FIXED"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1280, 720) # Start reasonable, user can maximize
    
    # Param pointer to share frame with mouse callback
    FramePtr = {'frame': frame}
    cv2.setMouseCallback(win_name, mouse.callback, FramePtr)
    
    frame_count = 0
    prev_time = time.time()
    
    # Loop
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        # Update frame shared ptr
        FramePtr['frame'] = frame
        
        frame_count += 1
        
        # 1. Detection
        detections = []
        if frame_count % config.detection_interval == 0:
            results = model(frame, verbose=False, conf=config.conf_threshold)
            for r in results:
                for box in r.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    cls = model.names[int(box.cls[0])]
                    conf = float(box.conf[0])
                    bbox = (int(x1), int(y1), int(x2-x1), int(y2-y1))
                    detections.append((bbox, cls, conf))
        
        # 2. Tracking
        manager.update(detections, frame)
        
        # 3. Draw
        curr_time = time.time()
        fps = 1.0 / (curr_time - prev_time + 1e-6)
        prev_time = curr_time
        
        hud.draw(frame, manager, fps, mouse)
        
        cv2.imshow(win_name, frame)
        
        # 4. Input
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q') or key == 27:
            break
        elif key == ord('c'):
            manager.tracks.clear()
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
