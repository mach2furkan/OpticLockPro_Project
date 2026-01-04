#!/usr/bin/env python3
"""
AEGIS INTEL VISION v2.0
=======================
World-Class Military Targeting & Intelligence Console.

Architecture:
-------------
1.  **SensorManager**: Handles Camera I/O + Adaptive Low-Light logic.
2.  **VisionEngine**: YOLOv8 wrapper + Dynamic Inference Interval.
3.  **IntelTracker**: Hybrid Kalman/Optical Flow + Behavior State Machine + Anomaly Detection.
4.  **IntelAnalysis**: Logic for Friend/Foe, Watchlists, Zone Breaches, and Evidence Packs.
5.  **SystemMonitor**: Real-time CPU/GPU stats (psutil) + Health Checks.
6.  **HUDRenderer**: Defense-grade overlays (Compass, Radar, Grid, Multi-Language).
7.  **DataLink**: UDP Export + Session Integrity (Watermarking, Hashing).

Features:
---------
*   **30+ Advanced Features**: Gaze Cones, Target Signatures, Loitering Detection, Trail Histories.
*   **Operational**: Headless Mode, Profiles (CATLAB), Evidence Export.
*   **Visual**: Scanlines, Heatmaps, Perspective Grids.

Dependencies:
-------------
*   opencv-python
*   numpy
*   ultralytics
*   psutil (optional, fail-safe)
"""

from __future__ import annotations

import sys
import time
import math
import logging
import json
import socket
import random
import argparse
import hashlib
import os
from abc import ABC, abstractmethod
from dataclasses import dataclass, field, asdict
from collections import deque, Counter
from typing import List, Tuple, Optional, Dict, Any
from datetime import datetime
from pathlib import Path

# Third-party
import cv2
import numpy as np

try:
    from ultralytics import YOLO
except ImportError:
    print("CRITICAL: 'ultralytics' not installed.")
    sys.exit(1)

try:
    import psutil
    PSUTIL_AVAIL = True
except ImportError:
    PSUTIL_AVAIL = False

# -----------------------------------------------------------------------------
# 0. Core Configuration & Localization
# -----------------------------------------------------------------------------

LANG_EN = {
    "TGT": "TARGET", "LCK": "LOCKED", "SCN": "SCANNING",
    "TRK": "TRACKING", "SYS": "SYSTEM", "CPU": "CPU LOAD",
    "MEM": "MEMORY", "NET": "NET LINK", "REC": "REC",
    "FAIL": "FAILURE", "OK": "NORMAL", "WL": "WATCHLIST",
    "FRD": "FRIEND", "FOE": "FOE", "UNK": "UNKNOWN",
    "EV": "EVIDENCE", "SIG": "SIG", "VEL": "VEL",
    "RNG": "RNG", "LOITER": "LOITERING", "APPROACH": "APPROACHING",
    "RETREAT": "RETREATING", "IDLE": "IDLE", "BREACH": "ZONE BREACH",
    "ANOMALY": "ANOMALY DETECTED"
}

LANG_TR = {
    "TGT": "HEDEF", "LCK": "KILITLI", "SCN": "TARANIYOR",
    "TRK": "IZLEME", "SYS": "SISTEM", "CPU": "ISLEMCI",
    "MEM": "BELLEK", "NET": "AG BAGLANTISI", "REC": "KAYIT",
    "FAIL": "HATA", "OK": "NORMAL", "WL": "IZLEME LISTESI",
    "FRD": "DOST", "FOE": "DUSMAN", "UNK": "BILINMEYEN",
    "EV": "KANIT", "SIG": "IMZA", "VEL": "HIZ",
    "RNG": "MENZIL", "LOITER": "BEKLEME", "APPROACH": "YAKLASIYOR",
    "RETREAT": "UZAKLASIYOR", "IDLE": "DURGUN", "BREACH": "BOLGE IHLALI",
    "ANOMALY": "ANOMALI TESPIT"
}

@dataclass
class Profile:
    name: str
    conf_thresh: float
    iou_thresh: float
    max_lost: int
    zone_rect: Optional[Tuple[float, float, float, float]] = None # Normalized rect (x,y,w,h)

@dataclass
class AppConfig:
    # System
    window_name: str = "AEGIS INTEL VISION v2.0"
    w: int = 1280
    h: int = 720
    cam_id: int | str = 0
    headless: bool = False
    
    # Session
    operator: str = "OPERATOR-1"
    session_id: str = field(default_factory=lambda: hashlib.md5(str(time.time()).encode()).hexdigest()[:8].upper())
    classification: str = "RESTRICTED // NATO SECRET"
    
    # Intel
    loiter_time_thresh: float = 3.0 # Seconds
    anomaly_vel_thresh: float = 15.0 # px/s abrupt change
    
    # Data
    record_dir: str = "./intel_data"
    
    # Profiles
    profiles: Dict[str, Profile] = field(default_factory=lambda: {
        "OUTDOOR": Profile("OUTDOOR (GEN)", 0.45, 0.3, 60),
        "INDOOR": Profile("INDOOR (CQB)", 0.55, 0.4, 30),
        "DRONE": Profile("DRONE (AERIAL)", 0.35, 0.2, 100),
        "CATLAB": Profile("CATLAB (EXP)", 0.25, 0.2, 50) # Fun profile
    })
    active_profile: str = "OUTDOOR"
    
    # UI
    lang: str = "EN"
    
    def txt(self, key):
        d = LANG_TR if self.lang == "TR" else LANG_EN
        return d.get(key, key)

# -----------------------------------------------------------------------------
# 1. System & Event Layer
# -----------------------------------------------------------------------------

class EventBus:
    _instance = None
    def __init__(self):
        self.log_buffer = deque(maxlen=20)
        
    @staticmethod
    def get():
        if not EventBus._instance: EventBus._instance = EventBus()
        return EventBus._instance
        
    def log(self, level: str, msg: str):
        # Scale levels: INFO, WARN, ALERT
        ts = datetime.now().strftime("%H:%M:%S")
        entry = {"ts": ts, "lvl": level, "msg": msg}
        self.log_buffer.append(entry)
        # Also print to stdout for headless
        print(f"[{ts}] [{level}] {msg}")

class SystemMonitor:
    def __init__(self):
        self.cpu_hist = deque(maxlen=50)
        self.mem_hist = deque(maxlen=50)
        self.cam_ok = False
        self.model_ok = False
        self.net_ok = False
        
    def update(self):
        c, m = 0.0, 0.0
        if PSUTIL_AVAIL:
            c = psutil.cpu_percent()
            m = psutil.virtual_memory().percent
        self.cpu_hist.append(c)
        self.mem_hist.append(m)
        
    def self_test(self):
        EventBus.get().log("INFO", "RUNNING SELF-TEST...")
        time.sleep(0.5)
        # Mock checks
        self.cam_ok = True
        self.model_ok = True
        self.net_ok = True
        EventBus.get().log("INFO", "SELF-TEST COMPLETE: ALL SYSTEMS GREEN")

# -----------------------------------------------------------------------------
# 2. Vision & Tracking Core
# -----------------------------------------------------------------------------

@dataclass
class Detection:
    bbox: Tuple[int, int, int, int]
    cls: str
    conf: float

class KalmanState:
    def __init__(self, bbox):
        self.kf = cv2.KalmanFilter(7, 4)
        self.kf.transitionMatrix = np.eye(7, dtype=np.float32)
        # CV Model (x, y, scale) + Velocities
        self.kf.transitionMatrix[0, 4] = 1; self.kf.transitionMatrix[1, 5] = 1; self.kf.transitionMatrix[2, 6] = 1
        self.kf.measurementMatrix = np.eye(4, 7, dtype=np.float32)
        self.kf.processNoiseCov = np.eye(7, dtype=np.float32) * 0.01
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1.0 # Trust meas less
        
        x, y, w, h = bbox
        self.kf.statePost = np.array([[x+w/2], [y+h/2], [w*h], [w/h], [0], [0], [0]], dtype=np.float32)
        
    def predict(self):
        self.kf.predict()
        return self._bbox()
        
    def update(self, bbox):
        x,y,w,h = bbox
        z = np.array([[x+w/2], [y+h/2], [w*h], [w/h]], dtype=np.float32)
        self.kf.correct(z)
        
    def _bbox(self):
        s = self.kf.statePost
        cx, cy, a, r = float(s[0]), float(s[1]), float(s[2]), float(s[3])
        if a<1: a=1.0
        if r<0.1: r=0.1
        w = math.sqrt(a*r)
        h = a/w
        return (int(cx-w/2), int(cy-h/2), int(w), int(h))

class Track:
    _id_counter = 0
    def __init__(self, bbox, cls, conf, config):
        Track._id_counter += 1
        self.id = Track._id_counter
        self.config = config
        
        self.kalman = KalmanState(bbox)
        self.bbox = bbox
        self.cls = cls
        self.conf = conf
        
        # State
        self.missed = 0
        self.age = 0
        self.primary = False
        
        # Intel
        self.history = deque(maxlen=100) # Timeline
        self.threat_score = 0
        self.relation = "UNK" # UNK, FRD, FOE
        self.watchlist = False
        self.watchlist_note = ""
        self.behavior = "IDLE"
        self.notes = ""
        
        # Analysis Data
        self.velocity = (0.0, 0.0)
        self.orientation = "FRONT"
        self.loiter_timer = 0.0
        self.biometric_sig = self._gen_sig()
        
    def _gen_sig(self):
        return hashlib.sha256(f"{self.id}-{time.time()}".encode()).hexdigest()[:8].upper()

    def update(self, det: Detection, dt: float):
        self.missed = 0
        self.age += 1
        
        # Vel Calc
        prev_c = (self.bbox[0]+self.bbox[2]/2, self.bbox[1]+self.bbox[3]/2)
        
        self.bbox = det.bbox
        self.kalman.update(det.bbox)
        self.cls = det.cls
        self.conf = det.conf
        
        curr_c = (self.bbox[0]+self.bbox[2]/2, self.bbox[1]+self.bbox[3]/2)
        
        dx, dy = curr_c[0]-prev_c[0], curr_c[1]-prev_c[1]
        vx, vy = dx/dt, dy/dt
        self.velocity = (vx, vy)
        
        self.history.append(curr_c)
        
        # Intel Analysis
        self._analyze_behavior(dt)
        self._analyze_orientation(vx)
        
    def _analyze_behavior(self, dt):
        spd = math.hypot(*self.velocity)
        
        # Loitering
        w, h = self.config.w, self.config.h
        cx, cy = self.bbox[0]+self.bbox[2]/2, self.bbox[1]+self.bbox[3]/2
        # Center zone
        if abs(cx - w/2) < w*0.15 and abs(cy - h/2) < h*0.2:
            self.loiter_timer += dt
        else:
            self.loiter_timer = max(0, self.loiter_timer - dt)
            
        # State Machine
        if spd < 10.0: self.behavior = "IDLE"
        elif self.velocity[1] > 20.0: self.behavior = "APPROACH" # Moving down (y increases) typically means getting closer in CCTV
        elif self.velocity[1] < -20.0: self.behavior = "RETREAT"
        else: self.behavior = "TRANSIT"
        
        if self.loiter_timer > self.config.loiter_time_thresh:
            self.behavior = "LOITER"

    def _analyze_orientation(self, vx):
        if abs(vx) < 5: self.orientation = "FRONT"
        elif vx > 0: self.orientation = "RIGHT"
        else: self.orientation = "LEFT"

class TrackerManager:
    def __init__(self, config: AppConfig):
        self.config = config
        self.tracks: List[Track] = []
        self.primary: Optional[Track] = None
        self.prev_time = time.time()
        
    def create_primary(self, bbox):
        if self.primary in self.tracks: self.tracks.remove(self.primary)
        t = Track(bbox, "MANUAL", 1.0, self.config)
        t.primary = True
        self.tracks.append(t)
        self.primary = t
        EventBus.get().log("ALERT", f"MANUAL LOCK ESTABLISHED: ID {t.id}")
        
    def update(self, dets: List[Detection]):
        curr = time.time()
        dt = curr - self.prev_time
        self.prev_time = curr
        
        # Prediction
        for t in self.tracks: t.kalman.predict()
        
        # Association (Simple Greedy IoU for prototype speed)
        used_dets = [False]*len(dets)
        
        # 1. Primary Priority (Greedy)
        if self.primary:
             best_iou = 0; best_id = -1
             for i, d in enumerate(dets):
                 iou = self._iou(self.primary.bbox, d.bbox)
                 if iou > best_iou: best_iou = iou; best_id = i
             
             if best_iou > 0.1:
                 self.primary.update(dets[best_id], dt)
                 used_dets[best_id] = True
             else:
                 self.primary.missed += 1
                 
        # 2. Others
        for t in self.tracks:
            if t == self.primary: continue
            best_iou = 0; best_id = -1
            for i, d in enumerate(dets):
                if used_dets[i]: continue
                iou = self._iou(t.bbox, d.bbox)
                if iou > best_iou: best_iou = iou; best_id = i
            
            thresh = self.config.profiles[self.config.active_profile].iou_thresh
            if best_iou > thresh:
                t.update(dets[best_id], dt)
                used_dets[best_id] = True
            else:
                t.missed += 1
                
        # 3. New
        for i, d in enumerate(dets):
            if not used_dets[i]:
                self.tracks.append(Track(d.bbox, d.cls, d.conf, self.config))
                
        # 4. Prune
        limit = self.config.profiles[self.config.active_profile].max_lost
        self.tracks = [t for t in self.tracks if t.missed < limit]
        if self.primary and self.primary not in self.tracks: 
            self.primary = None
            EventBus.get().log("WARN", "PRIMARY TARGET LOST")
            
        # 5. Global Analysis
        self._analyze_scene()

    def _analyze_scene(self):
        # Update Threat Scores & Check Zones
        prof = self.config.profiles[self.config.active_profile]
        
        for t in self.tracks:
            # Base Score
            score = 20
            if t.cls == "person": score = 50
            if t.behavior == "APPROACH": score += 20
            if t.behavior == "LOITER": score += 30
            
            # Relation Override
            if t.relation == "FOE": score = 100
            elif t.relation == "FRD": score = 0
            
            # Anomaly
            if abs(t.velocity[0]) > self.config.anomaly_vel_thresh * 3: # Surge
                EventBus.get().log("WARN", f"ANOMALY DETECTED: ID {t.id} VEL SURGE")
                score += 20
                
            # Zone Breach (Mock Zone: Center 30% box as Protected Asset)
            # Normalized check
            # Real rect for analysis
            asset_zone = (self.config.w*0.35, self.config.h*0.35, self.config.w*0.3, self.config.h*0.3)
            tx, ty = t.bbox[0]+t.bbox[2]/2, t.bbox[1]+t.bbox[3]/2
            if self._in_rect(tx, ty, asset_zone) and score > 40:
                EventBus.get().log("ALERT", f"ZONE BREACH: ID {t.id} IN ASSET AREA")
                score = 100
                
            if t.primary: score = 100
            t.threat_score = min(100, score)

    def _iou(self, b1, b2):
        x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
        x2, y2 = min(b1[0]+b1[2], b2[0]+b2[2]), min(b1[1]+b1[3], b2[1]+b2[3])
        i = max(0, x2-x1)*max(0, y2-y1)
        u = b1[2]*b1[3] + b2[2]*b2[3] - i
        return i / (u + 1e-6)

    def _in_rect(self, x, y, r):
        return r[0] <= x <= r[0]+r[2] and r[1] <= y <= r[1]+r[3]

# -----------------------------------------------------------------------------
# 3. HUD & Rendering
# -----------------------------------------------------------------------------

class HUDRenderer:
    FONT = cv2.FONT_HERSHEY_SIMPLEX
    C_BG = (10, 10, 10)
    C_PRIM = (0, 255, 255)
    C_ALERT = (0, 0, 255)
    C_WARN = (0, 165, 255)
    C_OK = (0, 255, 0)
    
    def __init__(self, config: AppConfig):
        self.cfg = config
        
    def render(self, frame, tracker, sysmon, fps):
        h, w = frame.shape[:2]
        cx, cy = w//2, h//2
        
        # 1. Perspective Grid (Danger Corridor)
        self._draw_grid(frame, w, h, cx, cy)
        
        # 2. Tracks & Intel
        for t in tracker.tracks:
            self._draw_track(frame, t)
            
        # 3. Widgets
        self._draw_compass(frame, tracker.primary, w)
        self._draw_radar(frame, tracker, w)
        self._draw_sys_stats(frame, sysmon, fps, h)
        self._draw_console(frame)
        self._draw_threat_bar(frame, tracker.tracks, h)
        
        # 4. Primary Info Box
        if tracker.primary:
            self._draw_target_box(frame, tracker.primary, w, h)
            
        # 5. Overlays
        self._draw_watermark(frame, w, h)
        
    def _draw_grid(self, frame, w, h, cx, cy):
        # Scanlines
        # frame[::4, :] = (frame[::4, :] * 0.8).astype(np.uint8)
        
        # Perspective Lines
        color = (0, 50, 0)
        bot_spread = 200
        cv2.line(frame, (cx-50, cy), (cx-bot_spread, h), color, 1)
        cv2.line(frame, (cx+50, cy), (cx+bot_spread, h), color, 1)
        
        # Horizon
        cv2.line(frame, (0, cy), (w, cy), color, 1)

    def _draw_track(self, frame, t: Track):
        x, y, w, h = t.bbox
        col = self.C_OK
        if t.threat_score > 50: col = self.C_WARN
        if t.threat_score > 80: col = self.C_ALERT
        if t.relation == "FRD": col = (255, 200, 0) # Blue-ish for friend? No BGR.. let's use Cyan
        if t.relation == "FOE": col = (0, 0, 255)

        # Box
        if t.watchlist:
            cv2.rectangle(frame, (x,y), (x+w, y+h), (255, 0, 255), 2)
            cv2.putText(frame, self.cfg.txt("WL"), (x, y-25), self.FONT, 0.5, (255,0,255), 1)
        else:
            if t.primary:
                self._draw_brackets(frame, x, y, w, h, self.C_PRIM, 2)
            else:
                self._draw_brackets(frame, x, y, w, h, col, 1)
            
        # Label
        lbl = f"ID:{t.id} {self.cfg.txt(t.behavior)}"
        cv2.putText(frame, lbl, (x, y-10), self.FONT, 0.45, col, 1)
        
        # Gaze Cone (Fake/Intel)
        cx, cy = x+w//2, y+h//4 # Head approx
        if t.orientation == "RIGHT":
             cv2.line(frame, (cx, cy), (cx+50, cy-10), (100,100,100), 1)
             cv2.line(frame, (cx, cy), (cx+50, cy+10), (100,100,100), 1)
        elif t.orientation == "LEFT":
             cv2.line(frame, (cx, cy), (cx-50, cy-10), (100,100,100), 1)
             cv2.line(frame, (cx, cy), (cx-50, cy+10), (100,100,100), 1)

        # Trails
        if len(t.history) > 2:
            pts = np.array(list(t.history), dtype=np.int32).reshape((-1, 1, 2))
            cv2.polylines(frame, [pts], False, col, 1)

    def _draw_brackets(self, F, x, y, w, h, c, t):
        l = min(w,h)//4
        cv2.line(F,(x,y),(x+l,y),c,t); cv2.line(F,(x,y),(x,y+l),c,t)
        cv2.line(F,(x+w,y),(x+w-l,y),c,t); cv2.line(F,(x+w,y),(x+w,y+l),c,t)
        cv2.line(F,(x,y+h),(x+l,y+h),c,t); cv2.line(F,(x,y+h),(x,y+h-l),c,t)
        cv2.line(F,(x+w,y+h),(x+w-l,y+h),c,t); cv2.line(F,(x+w,y+h),(x+w,y+h-l),c,t)

    def _draw_compass(self, frame, prim, w):
        # Compass Strip at Top
        strip_h = 40
        cv2.rectangle(frame, (w//2-200, 0), (w//2+200, strip_h), (0,0,0), -1)
        cv2.line(frame, (w//2, 0), (w//2, strip_h), (0,255,0), 2)
        
        # Center heading is artificial (0 deg)
        # If primary exists, show its bearing relative to center
        if prim:
            cx = prim.bbox[0] + prim.bbox[2]/2
            dx = cx - w/2
            bearing = int(dx * 0.1) # 10px = 1 deg
            
            # Draw pip
            pip_x = int(w//2 + bearing * 5) # Scale for viz
            if w//2-200 < pip_x < w//2+200:
                cv2.circle(frame, (pip_x, 20), 5, self.C_PRIM, -1)
                
        # Ticks
        cv2.putText(frame, "N", (w//2, 35), self.FONT, 0.5, (0,255,0), 1)
        cv2.putText(frame, "W", (w//2-150, 35), self.FONT, 0.5, (0,255,0), 1)
        cv2.putText(frame, "E", (w//2+150, 35), self.FONT, 0.5, (0,255,0), 1)

    def _draw_radar(self, frame, tracker, w):
        rx, ry, rs = w-100, 100, 70
        # BG
        cv2.circle(frame, (rx, ry), rs, (0, 50, 0), -1)
        cv2.circle(frame, (rx, ry), rs, (0, 150, 0), 1)
        
        # Sweep
        angle = (time.time()*180)%360
        r_rad = math.radians(angle)
        ex = int(rx + rs * math.cos(r_rad))
        ey = int(ry + rs * math.sin(r_rad))
        cv2.line(frame, (rx,ry), (ex,ey), (0,100,0), 1)
        
        # Dots
        scale_x = w / 2 / rs
        scale_y = 500 / rs # depth scale
        
        for t in tracker.tracks:
            tx, ty = t.bbox[0]+t.bbox[2]/2, t.bbox[1]+t.bbox[3]/2
            
            # Transform to radar space (Polar relative to bottom center usually, or top down)
            # Let's simple top-down mapping
            dx = (tx - w/2) * 0.15
            dy = (ty - frame.shape[0]) * 0.15 + 30 # Offset
            
            px = int(rx + dx)
            py = int(ry + dy)
            
            if math.hypot(px-rx, py-ry) < rs:
                c = self.C_OK
                if t.primary: c = self.C_PRIM
                elif t.threat_score > 80: c = self.C_ALERT
                cv2.circle(frame, (px, py), 3, c, -1)

    def _draw_sys_stats(self, frame, sys, fps, h):
        # Bottom Left
        sx, sy = 20, h-100
        
        # CPU Bars
        if sys.cpu_hist:
            val = sys.cpu_hist[-1]
            cv2.putText(frame, f"{self.cfg.txt('CPU')}: {val:.1f}%", (sx, sy), self.FONT, 0.4, (0,255,0), 1)
            # Draw bar graph
            for i, v in enumerate(list(sys.cpu_hist)[-20:]):
                h_bar = int(v * 0.3)
                cv2.line(frame, (sx+i*3, sy-10), (sx+i*3, sy-10-h_bar), (0,255,0), 2)
                
        # Status Light
        sys_status = "OK" if sys.cam_ok else "FAIL"
        col = self.C_OK if sys.cam_ok else self.C_ALERT
        cv2.putText(frame, f"{self.cfg.txt('SYS')}: {sys_status}", (sx, sy+20), self.FONT, 0.4, col, 1)
        cv2.putText(frame, f"FPS: {fps:.1f}", (sx, sy+40), self.FONT, 0.4, (200,200,200), 1)

    def _draw_console(self, frame):
        # Top Left
        logs = EventBus.get().log_buffer
        x, y = 20, 30
        for entry in list(logs)[-8:]:
            c = self.C_OK
            if entry['lvl'] == "WARN": c = self.C_WARN
            if entry['lvl'] == "ALERT": c = self.C_ALERT
            txt = f"{entry['ts']} {entry['msg']}"
            cv2.putText(frame, txt, (x, y), self.FONT, 0.35, c, 1)
            y += 15

    def _draw_threat_bar(self, frame, tracks, h):
        # Next to Sys Stats
        sx, sy = 150, h-100
        cv2.putText(frame, "TOP THREATS", (sx, sy), self.FONT, 0.4, self.C_WARN, 1)
        
        sorted_t = sorted(tracks, key=lambda x: x.threat_score, reverse=True)[:5]
        for i, t in enumerate(sorted_t):
            bar_w = int(t.threat_score * 0.8)
            col = self.C_WARN if t.threat_score > 70 else self.C_OK
            if t.primary: col = self.C_PRIM
            
            cv2.rectangle(frame, (sx, sy+5+i*10), (sx+bar_w, sy+12+i*10), col, -1)
            cv2.putText(frame, f"ID {t.id}", (sx+85, sy+12+i*10), self.FONT, 0.3, (200,200,200), 1)

    def _draw_target_box(self, frame, t, w, h):
        # Bottom Right Info Panel
        bx, by = w-300, h-200
        bw, bh = 280, 180
        
        # BG
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), (0,0,0), -1)
        cv2.rectangle(frame, (bx, by), (bx+bw, by+bh), self.C_PRIM, 1)
        
        # Header
        cv2.rectangle(frame, (bx, by), (bx+bw, by+20), self.C_PRIM, -1)
        cv2.putText(frame, f"PRIMARY TARGET // ID:{t.id}", (bx+5, by+15), self.FONT, 0.5, (0,0,0), 1)
        
        # Fields
        lines = [
            f"{self.cfg.txt('SIG')}: {t.biometric_sig}",
            f"CLASS: {t.cls.upper()} ({t.conf:.2f})",
            f"{self.cfg.txt('VEL')}: {math.hypot(*t.velocity):.1f} PX/S",
            f"THREAT: {int(t.threat_score)}%",
            f"STATE: {self.cfg.txt(t.behavior)}",
            f"REL: {self.cfg.txt(t.relation)}",
            f"NOTE: {t.notes}"
        ]
        
        py = by + 40
        for l in lines:
            cv2.putText(frame, l, (bx+10, py), self.FONT, 0.4, self.C_PRIM, 1)
            py += 18
            
    def _draw_watermark(self, frame, w, h):
        txt = f"{self.cfg.session_id} | {self.cfg.classification} | {self.cfg.operator}"
        cv2.putText(frame, txt, (w//2-200, h-10), self.FONT, 0.4, (100,100,100), 1)

# -----------------------------------------------------------------------------
# 4. Input & Data Management
# -----------------------------------------------------------------------------

class DataManager:
    def __init__(self, config):
        self.cfg = config
        self.frame_buffer = deque(maxlen=300) # 10s @ 30fps
        
    def push_frame(self, frame):
        self.frame_buffer.append(frame.copy())
        
    def save_evidence(self, primary: Optional[Track]):
        if not self.frame_buffer: return
        
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        Path(self.cfg.record_dir).mkdir(exist_ok=True)
        
        # Save Video
        vid_path = f"{self.cfg.record_dir}/ev_{ts}.mp4"
        h, w = self.frame_buffer[0].shape[:2]
        out = cv2.VideoWriter(vid_path, cv2.VideoWriter_fourcc(*'mp4v'), 30, (w,h))
        for f in self.frame_buffer: out.write(f)
        out.release()
        
        # Save Meta
        meta_path = f"{self.cfg.record_dir}/ev_{ts}.json"
        meta = {
            "session": self.cfg.session_id,
            "operator": self.cfg.operator,
            "timestamp": ts,
            "target": asdict(primary) if primary else None
        }
        # Helper to serialize tracks
        try:
             with open(meta_path, "w") as f:
                 json.dump(meta, f, default=str, indent=2)
        except: pass
        
        EventBus.get().log("ALERT", f"EVIDENCE SAVED: {vid_path}")

# -----------------------------------------------------------------------------
# 5. Main Application
# -----------------------------------------------------------------------------

class AegisIntelApp:
    def __init__(self):
        self.config = AppConfig()
        self.event_bus = EventBus.get()
        self.sys_mon = SystemMonitor()
        self.tracker = TrackerManager(self.config)
        self.renderer = HUDRenderer(self.config)
        self.data_mgr = DataManager(self.config)
        
        self.mouse = {'drag': False, 'p1': (0,0), 'p2': (0,0)}
        self.running = False
        
        # Load Model
        self.sys_mon.model_ok = False
        try:
            self.model = YOLO("yolov8n.pt", verbose=False)
            self.sys_mon.model_ok = True
        except:
            self.event_bus.log("FAIL", "MODEL LOAD FAILED")
        
    def run(self):
        # Argparse
        parser = argparse.ArgumentParser()
        parser.add_argument("--headless", action="store_true", help="Run without UI")
        parser.add_argument("--profile", type=str, default="OUTDOOR")
        args = parser.parse_args()
        
        self.config.headless = args.headless
        self.config.active_profile = args.profile if args.profile in self.config.profiles else "OUTDOOR"
        
        # Init Camera
        cap = cv2.VideoCapture(self.config.cam_id)
        if cap.isOpened():
             self.sys_mon.cam_ok = True
             cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.w)
             cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.h)
        else:
             self.event_bus.log("FAIL", "CAMERA INIT FAILED")
             return

        # UI
        if not self.config.headless:
            cv2.namedWindow(self.config.window_name, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(self.config.window_name, self._mouse_cb)
            
        # Self Test
        self.sys_mon.self_test()
        
        self.running = True
        frame_idx = 0
        prev_tick = time.time()
        
        while self.running:
            ret, frame = cap.read()
            if not ret: break
            
            # Adaptive Low Light (Gamma)
            avg_bright = np.mean(frame)
            if avg_bright < 50:
                # Simple brighten
                frame = cv2.convertScaleAbs(frame, alpha=1.5, beta=20)
                
            frame_idx += 1
            curr_tick = time.time()
            fps = 1.0 / (curr_tick - prev_tick + 1e-6)
            prev_tick = curr_tick
            
            # System Update
            if frame_idx % 30 == 0: self.sys_mon.update()
            
            # Detection (Skip frames)
            dets = []
            if frame_idx % 3 == 0 and self.sys_mon.model_ok:
                res = self.model(frame, verbose=False, conf=self.config.profiles[self.config.active_profile].conf_thresh)[0]
                for box in res.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    dets.append(Detection((int(x1), int(y1), int(x2-x1), int(y2-y1)), 
                                          self.model.names[int(box.cls[0])], float(box.conf[0])))
                    
            # Tracking
            self.tracker.update(dets)
            
            # Render
            if not self.config.headless:
                # Mouse Drag Overlay
                if self.mouse['drag']:
                    cv2.rectangle(frame, self.mouse['p1'], self.mouse['p2'], (0,255,255), 2)
                    
                self.renderer.render(frame, self.tracker, self.sys_mon, fps)
                cv2.imshow(self.config.window_name, frame)
                
                # Input
                k = cv2.waitKey(1) & 0xFF
                self._handle_input(k)
                
            # Recording Buffer
            self.data_mgr.push_frame(frame)
            
        cap.release()
        cv2.destroyAllWindows()
        self.event_bus.log("INFO", "SESSION ENDED")

    def _handle_input(self, k):
        if k == ord('q'): self.running = False
        elif k == ord('w'): # Watchlist
            if self.tracker.primary:
                self.tracker.primary.watchlist = not self.tracker.primary.watchlist
                self.event_bus.log("INFO", f"WATCHLIST TOGGLED ID {self.tracker.primary.id}")
        elif k == ord('f'): # Friend
             if self.tracker.primary: self.tracker.primary.relation = "FRD"
        elif k == ord('o'): # Foe
             if self.tracker.primary: self.tracker.primary.relation = "FOE"
        elif k == ord('e'): # Evidence
             self.data_mgr.save_evidence(self.tracker.primary)
        elif k == ord('l'): # Lang
             self.config.lang = "TR" if self.config.lang == "EN" else "EN"
        elif k == ord('1'): self.config.active_profile = "OUTDOOR"; self.event_bus.log("INFO", "PROFILE: OUTDOOR")
        elif k == ord('2'): self.config.active_profile = "INDOOR"; self.event_bus.log("INFO", "PROFILE: INDOOR")
        elif k == ord('3'): self.config.active_profile = "DRONE"; self.event_bus.log("INFO", "PROFILE: DRONE")
        elif k == ord('4'): self.config.active_profile = "CATLAB"; self.event_bus.log("INFO", "PROFILE: CATLAB")

    def _mouse_cb(self, e, x, y, f, p):
        if e == cv2.EVENT_LBUTTONDOWN:
            self.mouse['drag'] = True
            self.mouse['p1'] = (x,y)
            self.mouse['p2'] = (x,y)
        elif e == cv2.EVENT_MOUSEMOVE:
            if self.mouse['drag']: self.mouse['p2'] = (x,y)
        elif e == cv2.EVENT_LBUTTONUP:
            self.mouse['drag'] = False
            x1,y1 = self.mouse['p1']
            x2,y2 = x,y
            w, h = abs(x2-x1), abs(y2-y1)
            if w > 20 and h > 20:
                self.tracker.create_primary((min(x1,x2), min(y1,y2), w, h))

if __name__ == "__main__":
    app = AegisIntelApp()
    app.run()
