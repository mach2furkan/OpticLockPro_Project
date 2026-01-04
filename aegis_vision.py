#!/usr/bin/env python3
"""
AegisVision: World-Class Military Targeting & Tracking Console
==============================================================

Architecture:
-------------
1.  **Config**: Centralized configuration dataclass.
2.  **Core Types**: `Detection` and `Track` dataclasses.
3.  **Vision Engine**: `TargetDetector` wrapping YOLOv8 with temporal class smoothing.
4.  **Tracking Engine**:
    *   `BBoxEstimator`: Abstract base for state estimation.
    *   `KalmanEstimator`: Constant Velocity Kalman Filter.
    *   `HybridEstimator`: Kalman Filter + Visual Tracker (CSRT) for Hard Locks.
    *   `TrackerManager`: Handles data association (IoU/Hungarian), lifecycle, and threat scoring.
5.  **System IO**:
    *   `VideoRecorder`: CV2 VideoWriter wrapper.
    *   `DataLink`: UDP JSON telemetry exporter.
    *   `InputController`: Mouse/Keyboard state management.
6.  **UI/HUD**: `TacticalHUD` for defense-grade visuals (1080p target).
7.  **Controller**: `AegisApp` main loop.

Refactored from "Hard Lock" prototypes into a cohesive, production-ready suite.
"""

from __future__ import annotations

import sys
import time
import math
import logging
import json
import socket
import threading
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from collections import deque, Counter
from typing import List, Tuple, Optional, Any, Dict, Union
from datetime import datetime
from pathlib import Path

# Third-party imports
import cv2
import numpy as np

# Attempt Ultralytics import
try:
    from ultralytics import YOLO
except ImportError:
    print("CRITICAL: 'ultralytics' not installed. Run: pip install ultralytics")
    sys.exit(1)

# -----------------------------------------------------------------------------
# 0. Logging & Utilities
# -----------------------------------------------------------------------------

def setup_logging(level=logging.INFO):
    logging.basicConfig(
        level=level,
        format='[%(asctime)s] [%(levelname)s] %(message)s',
        datefmt='%H:%M:%S'
    )

logger = logging.getLogger("AegisVision")

def get_compute_device() -> str:
    """Auto-detect best available compute device."""
    try:
        import torch
        if torch.cuda.is_available(): return "cuda"
        if torch.backends.mps.is_available(): return "mps"
    except ImportError:
        pass
    return "cpu"

# -----------------------------------------------------------------------------
# 1. Configuration & Core Types
# -----------------------------------------------------------------------------

@dataclass
class AegisConfig:
    """Central Application Configuration."""
    # Display
    window_name: str = "AEGIS VISION :: TACTICAL SUITE"
    win_w: int = 1280
    win_h: int = 720
    fullscreen: bool = False
    
    # Camera
    cam_id: int | str = 0
    
    # AI / Detection
    model_size: str = "auto" # 'n', 's', 'm', 'l', 'x' or 'auto'
    conf_threshold: float = 0.45
    iou_assoc_threshold: float = 0.30
    detection_interval: int = 2 # Frames between AI inference
    
    # Tracking
    max_lost_auto: int = 15
    max_lost_hard: int = 90
    hard_lock_persistence: bool = True # Infinite wait for hard locks
    
    # System
    recording_dir: str = "./records"
    export_ip: str = "127.0.0.1"
    export_port: int = 9999
    export_enabled: bool = False

@dataclass
class Detection:
    """Raw detection from AI."""
    bbox: Tuple[int, int, int, int] # x,y,w,h
    class_id: int
    class_name: str
    conf: float

@dataclass
class TrackState:
    """State of a tracked object."""
    id: int
    bbox: Tuple[int, int, int, int] # Current estimated bbox
    velocity: Tuple[float, float] = (0.0, 0.0)
    
    class_name: str = "Unknown"
    confidence: float = 0.0
    threat_score: float = 0.0
    
    is_hard_lock: bool = False
    is_primary: bool = False # Explicit Primary Lock flag
    age: int = 0
    missed_frames: int = 0
    
    visual_locked: bool = False # For hybrid tracking status


# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 2. Vision Layer
# -----------------------------------------------------------------------------

class TargetDetector:
    """Wraps YOLOv8 for detection and classification."""
    
    def __init__(self, config: AegisConfig):
        self.config = config
        self.device = get_compute_device()
        self.model = self._load_model()
        logger.info(f"Vision Engine Online. Device: {self.device.upper()}")
        
    def _load_model(self):
        # Auto-select model size based on device
        size = self.config.model_size
        if size == "auto":
            size = "m" if self.device in ["cuda", "mps"] else "n"
        
        model_name = f"yolov8{size}.pt"
        logger.info(f"Loading Model: {model_name}...")
        try:
            return YOLO(model_name)
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            sys.exit(1)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        results = self.model(frame, verbose=False, device=self.device, conf=self.config.conf_threshold)
        detections = []
        
        for r in results:
            boxes = r.boxes
            for box in boxes:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                cls_name = self.model.names[cls_id]
                
                w = int(x2 - x1)
                h = int(y2 - y1)
                x = int(x1)
                y = int(y1)
                
                detections.append(Detection((x,y,w,h), cls_id, cls_name, conf))
                
        return detections

# -----------------------------------------------------------------------------
# -----------------------------------------------------------------------------
# 3. Tracking Engine (Physics + Logic)
# -----------------------------------------------------------------------------

class BBoxEstimator(ABC):
    """Abstract Base Class for state estimation strategies."""
    @abstractmethod
    def predict(self) -> Tuple[int, int, int, int]: pass
    @abstractmethod
    def update(self, bbox: Tuple[int, int, int, int], frame: Optional[np.ndarray]) -> None: pass
    @property
    @abstractmethod
    def velocity(self) -> Tuple[float, float]: pass

class KalmanEstimator(BBoxEstimator):
    """Constant Velocity Kalman Filter."""
    def __init__(self, bbox):
        # 7 state vars: [cx, cy, s, r, vx, vy, vs]
        # 4 measurements: [cx, cy, s, r]
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.transitionMatrix = np.eye(7, dtype=np.float32)
        # Velocity terms
        self.kf.transitionMatrix[0, 4] = 1
        self.kf.transitionMatrix[1, 5] = 1
        self.kf.transitionMatrix[2, 6] = 1
        
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        
        # Tuning
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 1e-2
        self.kf.processNoiseCov[4:, 4:] *= 5.0 
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1
        self.kf.errorCovPost = np.eye(7, dtype=np.float32)

        # Init state
        self.kf.statePost[:4] = self._bbox_to_z(bbox)
        
    def _bbox_to_z(self, bbox):
        x, y, w, h = bbox
        return np.array([[x+w/2], [y+h/2], [w*h], [w/(h+1e-6)]], dtype=np.float32)

    def _x_to_bbox(self, x):
        x = x.flatten()
        cx, cy, s, r = x[0], x[1], x[2], x[3]
        if s <= 0: s = 1.0
        if r <= 0: r = 1.0
        w = np.sqrt(s * r)
        h = s / w
        return int(cx - w/2), int(cy - h/2), int(w), int(h)

    def predict(self) -> Tuple[int, int, int, int]:
        if (self.kf.statePost[6] + self.kf.statePost[2]) <= 0:
            self.kf.statePost[6] *= 0.0
        self.kf.predict()
        return self._x_to_bbox(self.kf.statePost)

    def update(self, bbox, frame=None):
        self.kf.correct(self._bbox_to_z(bbox))

    @property
    def velocity(self) -> Tuple[float, float]:
        return float(self.kf.statePost[4]), float(self.kf.statePost[5])

class HybridEstimator(KalmanEstimator):
    """Kalman Filter + CSRT Visual Tracker for 'Sticky' Hard Locks."""
    def __init__(self, bbox, frame: np.ndarray):
        super().__init__(bbox)
        self.visual_tracker = None
        self.visual_ok = False
        self.frame_h, self.frame_w = frame.shape[:2]
        self._init_visual(frame, bbox)

    def _init_visual(self, frame, bbox):
        try:
            self.visual_tracker = cv2.TrackerCSRT_create()
            self.visual_tracker.init(frame, bbox)
            self.visual_ok = True
        except Exception:
            self.visual_ok = False

    def predict(self) -> Tuple[int, int, int, int]:
        # Kalman predict always runs to keep state alive
        k_bbox = super().predict()
        return k_bbox 

    def update(self, bbox, frame=None):
        # We manually update kalman with the AI or Visual bbox
        super().update(bbox, frame)
        # Re-init visual if we get a strong AI confirmation
        if frame is not None and not self.visual_ok:
            self._init_visual(frame, bbox)

    def visual_update(self, frame) -> Tuple[bool, Tuple[int, int, int, int]]:
        if not self.visual_tracker or not self.visual_ok:
            return False, (0,0,0,0)
        
        ok, box = self.visual_tracker.update(frame)
        self.visual_ok = ok
        if ok:
            # Sync Kalman to Visual
            bbox = (int(box[0]), int(box[1]), int(box[2]), int(box[3]))
            super().update(bbox)
            return True, bbox
        return False, (0,0,0,0)

class Track:
    """Represents a single target track."""
    _id_counter = 0
    
    def __init__(self, bbox: Tuple[int, int, int, int], class_name: str, conf: float, frame: Optional[np.ndarray] = None, hard_lock: bool = False):
        Track._id_counter += 1
        self.id = Track._id_counter
        
        self.is_hard_lock = hard_lock
        self.class_history = deque(maxlen=15)
        self.class_history.append((class_name, conf))
        
        if hard_lock and frame is not None:
             self.estimator: BBoxEstimator = HybridEstimator(bbox, frame)
        else:
             self.estimator: BBoxEstimator = KalmanEstimator(bbox)
             
        self.state = TrackState(self.id, bbox, class_name=class_name, confidence=conf, is_hard_lock=hard_lock, is_primary=hard_lock)
        self.age = 0
        self.missed_frames = 0
        
    def update(self, detection: Optional[Detection], frame: np.ndarray):
        self.age += 1
        
        # ... (Prediction/Update logic same as before) ...
        # 1. Prediction Step
        pred_bbox = self.estimator.predict()
        current_bbox = pred_bbox
        
        if hasattr(self.estimator, 'visual_update'):
             ok, v_bbox = self.estimator.visual_update(frame)
             self.state.visual_locked = ok
             if ok:
                 current_bbox = v_bbox
                 self.missed_frames = 0 
        
        if detection:
            self.missed_frames = 0
            self.class_history.append((detection.class_name, detection.conf))
            self.estimator.update(detection.bbox, frame)
            current_bbox = detection.bbox
        else:
            if not self.state.visual_locked:
                self.missed_frames += 1

        # 3. State Output
        self.state.bbox = current_bbox
        self.state.velocity = self.estimator.velocity
        self._update_classification()
        self._calculate_threat()
        self.state.age = self.age
        self.state.missed_frames = self.missed_frames
        self.state.is_hard_lock = self.is_hard_lock
        self.state.is_primary = self.is_hard_lock # Sync
        
    def _update_classification(self):
        classes = [c[0] for c in self.class_history]
        self.state.class_name = Counter(classes).most_common(1)[0][0]
        self.state.confidence = sum(c[1] for c in self.class_history) / len(self.class_history)

    def _calculate_threat(self):
        score = 0
        cls = self.state.class_name.lower()
        if cls in ['person', 'soldier']: score += 60
        elif cls in ['car', 'truck', 'tank']: score += 80
        elif cls in ['drone', 'aircraft']: score += 90
        
        if self.is_hard_lock: score = 100
        
        spd = math.hypot(*self.state.velocity)
        if spd > 2.0: score += 10
        self.state.threat_score = min(100, score)

class TrackerManager:
    def __init__(self, config: AegisConfig):
        self.config = config
        self.tracks: List[Track] = []
        
    @property
    def primary_track(self) -> Optional[Track]:
        for t in self.tracks:
            if t.state.is_primary: return t
        return None

    def update(self, detections: List[Detection], frame: np.ndarray):
        # 1. Update all tracks (Predict)
        for t in self.tracks:
            t.update(None, frame)
            
        used_tracks = set()
        used_dets = set()
        
        # Pass 1: Primary Lock (Strict Priority)
        primary = self.primary_track
        if primary:
            best_iou = 0
            best_idx = -1
            # Primary gets first dibs on ALL detections
            for j, d in enumerate(detections):
                iou = self._iou(primary.state.bbox, d.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            
            # Loose threshold for primary re-acquisition
            if best_iou > 0.1:
                primary.update(detections[best_idx], frame)
                # We mark this track index as used
                # We need to find the index of primary in self.tracks
                try:
                    p_idx = self.tracks.index(primary)
                    used_tracks.add(p_idx)
                    used_dets.add(best_idx)
                except ValueError: pass

        # Pass 2: Auto Tracks
        for i, t in enumerate(self.tracks):
            if i in used_tracks: continue
            
            best_iou = 0
            best_idx = -1
            for j, d in enumerate(detections):
                if j in used_dets: continue
                iou = self._iou(t.state.bbox, d.bbox)
                if iou > best_iou:
                    best_iou = iou
                    best_idx = j
            
            if best_iou > self.config.iou_assoc_threshold:
                t.update(detections[best_idx], frame)
                used_tracks.add(i)
                used_dets.add(best_idx)
                
        # 3. Create New Tracks
        for j, d in enumerate(detections):
            if j not in used_dets:
                self.tracks.append(Track(d.bbox, d.class_name, d.conf, frame=frame))
                
        # 4. Pruning
        final_tracks = []
        for t in self.tracks:
            limit = self.config.max_lost_hard if t.is_hard_lock else self.config.max_lost_auto
            
            if t.is_hard_lock and self.config.hard_lock_persistence:
                 final_tracks.append(t) 
            elif t.missed_frames < limit:
                 final_tracks.append(t)
            else:
                 logger.debug(f"Track {t.id} lost.")
                 
        self.tracks = final_tracks
        
    def create_primary_lock(self, bbox, frame):
        # Enforce Single Primary Lock: Remove existing hard locks
        self.clear_primary()
        
        logger.info(f"Creating PRIMARY LOCK at {bbox}")
        # Create new primary
        t = Track(bbox, "MANUAL", 1.0, frame=frame, hard_lock=True)
        self.tracks.append(t)
        
    def clear_primary(self):
        # Remove any track marked as hard lock / primary
        to_remove = [t for t in self.tracks if t.is_hard_lock]
        for t in to_remove:
            self.tracks.remove(t)
            logger.info(f"Cleared Primary Lock ID {t.id}")
            
    def remove_nearest_auto(self, x, y):
        # Remove closest NON-Primary track
        target = None
        min_dist = 50.0
        for t in self.tracks:
            if t.is_hard_lock: continue # Protect primary
            
            bx, by, bw, bh = t.state.bbox
            cx, cy = bx + bw/2, by + bh/2
            d = math.hypot(cx-x, cy-y)
            if d < min_dist:
                min_dist = d
                target = t
        if target:
            self.tracks.remove(target)
            logger.info(f"Removed Auto Track {target.id}")
        
    def _iou(self, b1, b2):
        x1 = max(b1[0], b2[0])
        y1 = max(b1[1], b2[1])
        x2 = min(b1[0]+b1[2], b2[0]+b2[2])
        y2 = min(b1[1]+b1[3], b2[1]+b2[3])
        
        inter = max(0, x2-x1) * max(0, y2-y1)
        area1 = b1[2]*b1[3]
        area2 = b2[2]*b2[3]
        return inter / (area1 + area2 - inter + 1e-6)

# -----------------------------------------------------------------------------
# 4. Tactical HUD / UI
# -----------------------------------------------------------------------------

class TacticalHUD:
    """Defense-Grade Rendering Engine."""
    
    # Palette (BGR)
    COL_BG = (10, 10, 10)
    COL_CYAN = (255, 255, 0)
    COL_GREEN = (0, 255, 0)
    COL_RED = (0, 0, 255)
    COL_AMBER = (0, 165, 255)
    COL_WHITE = (255, 255, 255)
    
    def __init__(self, config: AegisConfig):
        self.config = config
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        
    def render(self, frame: np.ndarray, tracks: List[Track], fps: float, recording: bool, mode: str):
        h, w = frame.shape[:2]
        
        # 1. Background Dimming (Simulate visor)
        # overlay = frame.copy()
        # cv2.addWeighted(overlay, 0.8, frame, 0.2, 0, frame) # Keep it clearer for now
        
        # 2. Reticle / Sectors
        cx, cy = w//2, h//2
        self._draw_reticle(frame, cx, cy, w, h)
        
        # 3. Tracks
        for t in tracks:
            self._draw_track(frame, t.state)
            
        # 4. Status Panel (Right)
        self._draw_status_panel(frame, tracks, fps, w, h, mode)
        
        # 5. Bottom Bar
        self._draw_bottom_bar(frame, h, w, recording)
        
        # 6. PiP (Picture in Picture) of Primary Target
        primary = self._get_primary_target(tracks, w, h)
        if primary:
            self._draw_pip(frame, primary, w, h)
            
    def _draw_reticle(self, frame, cx, cy, w, h):
        # Center Cross
        cv2.line(frame, (cx-20, cy), (cx+20, cy), self.COL_GREEN, 1)
        cv2.line(frame, (cx, cy-20), (cx, cy+20), self.COL_GREEN, 1)
        # Sector Lines
        cv2.line(frame, (cx, 0), (cx, h), (0, 50, 0), 1)
        cv2.line(frame, (0, cy), (w, cy), (0, 50, 0), 1)
        # Vignette corners
        cv2.line(frame, (0,0), (0, 100), self.COL_CYAN, 2)
        cv2.line(frame, (0,0), (100, 0), self.COL_CYAN, 2)
        cv2.line(frame, (w,0), (w, 100), self.COL_CYAN, 2)
        cv2.line(frame, (w,0), (w-100, 0), self.COL_CYAN, 2)
        
    def _draw_track(self, frame, state: TrackState):
        x, y, w, h = state.bbox
        
        color = self.COL_CYAN
        if state.threat_score > 50: color = self.COL_AMBER
        if state.threat_score > 80: color = self.COL_RED
        
        if state.is_hard_lock:
            # KILL BOX (Thick Red Circle)
            cx, cy = x+w//2, y+h//2
            radius = max(w,h)//2 + 10
            cv2.circle(frame, (cx, cy), radius, self.COL_RED, 2)
            cv2.putText(frame, "HARD LOCK", (x, y-10), self.font, 0.5, self.COL_RED, 1)
            
            # Telemetry
            self._draw_telemetry(frame, state, x+w+10, y)
        else:
            # Brackets
            self._draw_brackets(frame, x, y, w, h, color)
            label = f"{state.id} {state.class_name[:3].upper()}"
            cv2.putText(frame, label, (x, y-5), self.font, 0.5, color, 1)

    def _draw_telemetry(self, frame, state: TrackState, x, y):
        # Velocity / Bearing
        vx, vy = state.velocity
        vel = math.hypot(vx, vy) * 30.0 # Approx px/sec
        brg = (math.degrees(math.atan2(vy, vx)) + 360) % 360
        
        lines = [
            f"ID: {state.id}",
            f"CLS: {state.class_name.upper()}",
            f"CNF: {state.confidence:.2f}",
            f"VEL: {vel:.0f} PX/S",
            f"BRG: {brg:.0f} DEG"
        ]
        
        for i, line in enumerate(lines):
            cv2.putText(frame, line, (x, y + i*15), self.font, 0.4, self.COL_AMBER, 1)

    def _draw_brackets(self, frame, x, y, w, h, color):
        l = min(w,h)//4
        t = 1
        # TF
        cv2.line(frame, (x,y), (x+l,y), color, t)
        cv2.line(frame, (x,y), (x,y+l), color, t)
        # TR
        cv2.line(frame, (x+w,y), (x+w-l,y), color, t)
        cv2.line(frame, (x+w,y), (x+w,y+l), color, t)
        # BL
        cv2.line(frame, (x,y+h), (x+l,y+h), color, t)
        cv2.line(frame, (x,y+h), (x,y+h-l), color, t)
        # BR
        cv2.line(frame, (x+w,y+h), (x+w-l,y+h), color, t)
        cv2.line(frame, (x+w,y+h), (x+w,y+h-l), color, t)

    def _draw_status_panel(self, frame, tracks, fps, w, h, mode):
        pw = 250
        px = w - pw
        # BG
        overlay = frame.copy()
        cv2.rectangle(overlay, (px, 0), (w, h), (0,0,0), -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        
        # Header
        y = 30
        cv2.putText(frame, "AEGIS ORBITAL VIEW", (px+10, y), self.font, 0.6, self.COL_GREEN, 1)
        y += 20
        cv2.putText(frame, f"FPS: {fps:.1f}", (px+10, y), self.font, 0.5, self.COL_CYAN, 1)
        y += 20
        cv2.putText(frame, f"MODE: {mode}", (px+10, y), self.font, 0.5, self.COL_WHITE, 1)
        y += 30
        
        # Table
        cv2.line(frame, (px, y), (w, y), self.COL_GREEN, 1)
        y += 20
        cv2.putText(frame, "ID  CLASS   THR  STS", (px+10, y), self.font, 0.4, self.COL_GREEN, 1)
        y += 10
        
        for t in tracks[:15]: # Show max 15
            y += 20
            s = t.state
            col = self.COL_CYAN
            status = "TRK"
            if s.is_hard_lock: 
                col = self.COL_RED
                status = "LCK"
            elif s.threat_score > 70:
                col = self.COL_AMBER
            
            row = f"{s.id:<3} {s.class_name[:6]:<7} {int(s.threat_score):<3} {status}"
            cv2.putText(frame, row, (px+10, y), self.font, 0.4, col, 1)

    def _draw_bottom_bar(self, frame, h, w, recording):
        # BG
        cv2.rectangle(frame, (0, h-40), (w, h), (0,0,0), -1)
        # Help
        help_txt = "LMB: LOCK | RMB: UNLOCK | [C]LEAR | [R]ECORD | [Q]UIT"
        cv2.putText(frame, help_txt, (20, h-12), self.font, 0.5, self.COL_WHITE, 1)
        
        if recording:
            cv2.circle(frame, (w-50, h-20), 8, self.COL_RED, -1)
            cv2.putText(frame, "REC", (w-35, h-15), self.font, 0.5, self.COL_WHITE, 1)

    def _get_primary_target(self, tracks, w, h):
        # Strict Primary Lock
        for t in tracks:
            if t.state.is_primary: return t.state
        return None

    def _draw_pip(self, frame, state: Optional[TrackState], w, h):
        # Pipe Dimensions
        pip_w, pip_h = 240, 180
        pip_rect_start = (w - 250 - pip_w, h - 40 - pip_h)
        pip_rect_end = (w - 250, h - 40)
        
        # 1. Background Fill
        frame[pip_rect_start[1]:pip_rect_end[1], pip_rect_start[0]:pip_rect_end[0]] = (0,0,0)
        
        img = None
        label = "NO TARGET"
        color = self.COL_CYAN
        
        if state:
            label = "TARGET CAM"
            color = self.COL_RED if state.is_hard_lock else self.COL_CYAN
            
            # Crop logic
            x, y, bw, bh = state.bbox
            # Padding
            pad = 20
            x, y = x - pad, y - pad
            bw, bh = bw + 2*pad, bh + 2*pad
            
            x, y, bw, bh = max(0, x), max(0, y), min(w, bw), min(h, bh)
            roi = frame[y:y+bh, x:x+bw]
            
            if roi.size > 0:
                try:
                    img = cv2.resize(roi, (pip_w, pip_h))
                except: pass
                
        # If no image, create placeholder text
        if img is None:
            img = np.zeros((pip_h, pip_w, 3), dtype=np.uint8)
            cv2.putText(img, "NO SIGNAL", (pip_w//2-40, pip_h//2), self.font, 0.5, (50,50,50), 1)
            
        # Place in main frame
        frame[pip_rect_start[1]:pip_rect_end[1], pip_rect_start[0]:pip_rect_end[0]] = img
        
        # Border & Label
        cv2.rectangle(frame, pip_rect_start, pip_rect_end, color, 2)
        cv2.putText(frame, label, (pip_rect_start[0], pip_rect_start[1]-5), self.font, 0.5, self.COL_WHITE, 1)


# -----------------------------------------------------------------------------
# 5. System IO
# -----------------------------------------------------------------------------

class VideoRecorder:
    def __init__(self, output_dir: str):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.writer = None
        self.is_recording = False
        
    def toggle(self, w, h):
        if self.is_recording:
            self.stop()
        else:
            self.start(w, h)
            
    def start(self, w, h):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = self.output_dir / f"mission_{timestamp}.mp4"
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(str(filename), fourcc, 30.0, (w, h))
        self.is_recording = True
        logger.info(f"Recording started: {filename}")
        
    def stop(self):
        if self.writer:
            self.writer.release()
        self.is_recording = False
        logger.info("Recording stopped")
        
    def write(self, frame):
        if self.is_recording and self.writer:
            self.writer.write(frame)

class DataLink:
    """UDP Telemetry Stream."""
    def __init__(self, ip, port, enabled=False):
        self.addr = (ip, port)
        self.enabled = enabled
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM) if enabled else None
        
    def send(self, tracks: List[Track]):
        if not self.enabled or not self.sock: return
        
        data = {
            "ts": time.time(),
            "count": len(tracks),
            "tracks": [asdict(t.state) for t in tracks]
        }
        try:
            msg = json.dumps(data, default=str).encode('utf-8')
            self.sock.sendto(msg, self.addr)
        except Exception:
            pass


# -----------------------------------------------------------------------------
# 6. Main Application
# -----------------------------------------------------------------------------

class AegisApp:
    def __init__(self):
        self.config = AegisConfig()
        setup_logging()
        
        # Modules
        self.detector = TargetDetector(self.config)
        self.tracker = TrackerManager(self.config)
        self.hud = TacticalHUD(self.config)
        self.recorder = VideoRecorder(self.config.recording_dir)
        self.datalink = DataLink(self.config.export_ip, self.config.export_port, self.config.export_enabled)
        
        # State
        self.running = False
        self.mode = "AUTO" # AUTO, MANUAL
        self.frame_count = 0
        
        # Mouse State
        self.drag_start = None
        self.drag_curr = None
        self.dragging = False
        
    def run(self):
        logger.info("Initializing Sensor Feed...")
        cap = cv2.VideoCapture(self.config.cam_id)
        if not cap.isOpened():
            logger.error("Camera Init Failed.")
            return

        # Window Setup
        cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.config.window_name, self.config.win_w, self.config.win_h)
        cv2.setMouseCallback(self.config.window_name, self._mouse_cb)
        
        self.running = True
        prev_time = time.time()
        
        while self.running:
            ret, frame = cap.read()
            if not ret: break
            
            self.frame_count += 1
            
            # 1. Detection
            detections = []
            if self.frame_count % self.config.detection_interval == 0:
                detections = self.detector.detect(frame)
                
            # 2. Tracking
            self.tracker.update(detections, frame)
            
            # 3. Telemetry
            self.datalink.send(self.tracker.tracks)
            
            # 4. Rendering
            curr_time = time.time()
            dt = curr_time - prev_time
            fps = 1.0 / (dt + 1e-6)
            prev_time = curr_time
            
            # Draw Mouse Drag Box
            canvas = frame.copy()
            if self.dragging and self.drag_start and self.drag_curr:
                cv2.rectangle(canvas, self.drag_start, self.drag_curr, (0,255,255), 2)
            
            self.hud.render(canvas, self.tracker.tracks, fps, self.recorder.is_recording, self.mode)
            
            # 5. Recording
            self.recorder.write(canvas)
            
            # 6. Display
            cv2.imshow(self.config.window_name, canvas)
            
            # 7. Input
            key = cv2.waitKey(1) & 0xFF
            self._handle_input(key, canvas.shape[1], canvas.shape[0])
            
        cap.release()
        self.recorder.stop()
        cv2.destroyAllWindows()
        logger.info("System Shutdown.")

    def _handle_input(self, key, w, h):
        if key == ord('q'):
            self.running = False
        elif key == ord('r'):
            self.recorder.toggle(w, h)
        elif key == ord('c'):
            self.tracker.tracks.clear()
            logger.info("Tracks Cleared")
        elif key == ord('d'):
            # Toggle Mode (dummy)
            self.mode = "MANUAL" if self.mode == "AUTO" else "AUTO"
            
    def _mouse_cb(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.dragging = True
            self.drag_start = (x, y)
            self.drag_curr = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self.dragging:
                self.drag_curr = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            if self.dragging:
                self.dragging = False
                # Create Lock
                x1, y1 = self.drag_start
                x2, y2 = x, y
                w = abs(x2-x1)
                h = abs(y2-y1)
                if w > 10 and h > 10:
                    bbox = (min(x1,x2), min(y1,y2), w, h)
                    # Use Primary Lock Logic
                    self.tracker.create_primary_lock(bbox, None) 
                    
        elif event == cv2.EVENT_RBUTTONDOWN:
            # Check if we clicked ON the primary lock
            primary = self.tracker.primary_track
            if primary:
                bx, by, bw, bh = primary.state.bbox
                # Simple point in rect
                if (bx < x < bx+bw) and (by < y < by+bh):
                     self.tracker.clear_primary()
                     return
            
            # Otherwise remove nearest auto
            self.tracker.remove_nearest_auto(x, y)

if __name__ == "__main__":
    app = AegisApp()
    app.run()
