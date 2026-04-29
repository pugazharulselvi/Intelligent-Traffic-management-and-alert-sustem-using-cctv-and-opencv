import os
import time
from typing import List, Dict, Tuple, Optional
import cv2
import numpy as np
import uuid
from datetime import datetime
import numpy as np

from database import insert_violation, store_detection_image, store_helmet_violation
from email_service import send_violation_alert

# Use absolute paths for saving; return relative paths for UI/DB
BASE_DIR = os.path.dirname(__file__)
UPLOADS_BASE_ABS = os.path.join(BASE_DIR, 'static', 'uploads')
VIOLATIONS_DIR_ABS = os.path.join(UPLOADS_BASE_ABS, 'violations')
CROSSINGS_DIR_ABS = os.path.join(VIOLATIONS_DIR_ABS, 'crossings')
DETECTIONS_DIR_ABS = os.path.join(VIOLATIONS_DIR_ABS, 'detections')
HELMET_VIOLATIONS_DIR_ABS = os.path.join(VIOLATIONS_DIR_ABS, 'helmet_violations')
PLATES_DIR_ABS = os.path.join(VIOLATIONS_DIR_ABS, 'plates')

for p in [UPLOADS_BASE_ABS, VIOLATIONS_DIR_ABS, CROSSINGS_DIR_ABS, DETECTIONS_DIR_ABS, HELMET_VIOLATIONS_DIR_ABS, PLATES_DIR_ABS,
          os.path.join(CROSSINGS_DIR_ABS, 'green'), os.path.join(CROSSINGS_DIR_ABS, 'red')]:
    os.makedirs(p, exist_ok=True)

# Relative paths used by UI/DB
VIOLATIONS_DIR_REL = os.path.join('static', 'uploads', 'violations')
CROSSINGS_DIR_REL = os.path.join(VIOLATIONS_DIR_REL, 'crossings')
DETECTIONS_DIR_REL = os.path.join(VIOLATIONS_DIR_REL, 'detections')
HELMET_VIOLATIONS_DIR_REL = os.path.join(VIOLATIONS_DIR_REL, 'helmet_violations')
PLATES_DIR_REL = os.path.join(VIOLATIONS_DIR_REL, 'plates')

class ViolationDetector:
    def __init__(self):
        # Enhanced tracking system
        self.vehicle_tracks = {}  # track_id -> {last_pos, lane, signal_state, timestamps}
        self.recent_violations = []  # Store recent violations for real-time display
        self.helmet_detection_confidence = 0.3  # Threshold for helmet detection
        # Simple speed threshold in pixels/second for overspeed detection
        self.speed_threshold = 250.0
        # Recent crossings snapshots
        self.recent_crossings = { 'green': [], 'red': [] }
        self.accident_pairs = {}
        self.accident_speed_threshold = 300.0
        self.pixels_per_meter = float(os.environ.get('PIXELS_PER_METER', '0'))
        
    @staticmethod
    def _center_of_bbox(bbox: Tuple[int, int, int, int]) -> Tuple[int, int]:
        x, y, w, h = bbox
        return (int(x + w/2), int(y + h/2))
    
    def detect(self, frame, detections: List[Dict], roi_manager, signal_controller) -> List[Dict]:
        """Enhanced violation detection with detailed tracking"""
        violations = []
        current_green = signal_controller.get_current_green_lane()
        signals = signal_controller.get_all_signals()
        timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3]  # Include milliseconds
        date_str = datetime.now().strftime('%Y-%m-%d')
        location = 'Intersection-1'
        
        # Clean old tracks (older than 30 seconds)
        current_time = time.time()
        self.vehicle_tracks = {k: v for k, v in self.vehicle_tracks.items() 
                              if current_time - v.get('last_seen', 0) < 30}
        
        for i, det in enumerate(detections):
            bbox = det.get('bbox')
            label = det.get('label', '')
            confidence = det.get('confidence', 0.0)
            cx, cy = self._center_of_bbox(bbox)
            
            # Store detection image and check for helmet violations
            # Expand supported labels to align with detector outputs
            if label in ['car', 'truck', 'bus', 'motorcycle', 'bicycle', 'motorbike', 'bike', 'ambulance']:
                # Crop vehicle from frame
                x, y, w, h = bbox
                vehicle_img = self._make_nonempty_crop(frame, (x, y, w, h))
                img_filename = f"{date_str}_{uuid.uuid4()}.jpg"
                abs_path = os.path.join(DETECTIONS_DIR_ABS, img_filename)
                rel_path = os.path.join(DETECTIONS_DIR_REL, img_filename)
                # Save clearer evidence with higher JPEG quality
                if not self._safe_save_jpeg(vehicle_img, abs_path):
                    print(f'Failed to save detection image at {abs_path}')
                img_path = rel_path

                # Store detection in database with date information
                detection_data = {
                    'vehicle_type': label,
                    'timestamp': timestamp,
                    'date': date_str,
                    'image_path': img_path,
                    'location': location
                }
                store_detection_image(detection_data)

                # Check for helmet violations on motorcycles and bicycles
                if label in ['motorcycle', 'bicycle', 'motorbike', 'bike']:
                    helmet_detected = self._detect_helmet(frame, bbox)
                    if not helmet_detected:
                        # Store helmet violation
                        helmet_img_filename = f"helmet_violation_{date_str}_{uuid.uuid4()}.jpg"
                        helmet_abs = os.path.join(HELMET_VIOLATIONS_DIR_ABS, helmet_img_filename)
                        helmet_rel = os.path.join(HELMET_VIOLATIONS_DIR_REL, helmet_img_filename)
                        self._safe_save_jpeg(vehicle_img, helmet_abs)
                        helmet_img_path = helmet_rel
                        
                        violation_data = {
                            'image_path': helmet_img_path,
                            'timestamp': timestamp,
                            'date': date_str,
                            'location': location,
                            'confidence': confidence
                        }
                        store_helmet_violation(violation_data)
            
            # Generate or update track ID
            track_id = self._get_or_create_track_id(cx, cy, label)
            
            # Determine which lane ROI contains the detection
            lane_hit = None
            for lane_name, points in roi_manager.get_roi_points().items():
                if roi_manager.is_point_inside_roi((cx, cy), lane_name):
                    lane_hit = lane_name
                    break
            
            # Update vehicle track
            if track_id not in self.vehicle_tracks:
                self.vehicle_tracks[track_id] = {
                    'positions': [],
                    'lanes': [],
                    'signal_states': [],
                    'timestamps': [],
                    'label': label,
                    'violations': []
                }
            
            track = self.vehicle_tracks[track_id]
            track['last_seen'] = current_time
            track['positions'].append((cx, cy))
            track['lanes'].append(lane_hit)
            track['timestamps'].append(timestamp)
            track['last_bbox'] = bbox
            
            # Signal state tracking
            if lane_hit:
                lane_signal = signals.get(lane_hit, {})
                state = lane_signal.get('state', 'red')
                remaining_time = lane_signal.get('remaining_time', 0)
                track['signal_states'].append({
                    'state': state,
                    'remaining_time': remaining_time,
                    'lane': lane_hit
                })
                # Record crossing snapshot with throttling per track/state
                last_snapshots = track.get('last_snapshots', {})
                last_time = last_snapshots.get(state, 0)
                if current_time - last_time > 2.0:  # throttle to every 2s per state
                    snap_path = self._save_crossing_crop(frame, bbox, state, track_id)
                    crossing = {
                        'id': str(uuid.uuid4()),
                        'track_id': track_id,
                        'vehicle_type': label,
                        'lane': lane_hit,
                        'timestamp': timestamp,
                        'image_path': snap_path,
                        'state': state
                    }
                    self._add_crossing(crossing)
                    last_snapshots[state] = current_time
                    track['last_snapshots'] = last_snapshots
                
                # Signal jumping violation
                if state == 'red':
                    violation_id = str(uuid.uuid4())
                    img_path, plate_path = self._save_crop_with_plate(frame, bbox, f'signal_jump_{track_id}_{int(time.time())}.jpg')
                    violation = {
                        'id': violation_id,
                        'type': 'Signal Jumping',
                        'image_path': img_path,
                        'plate_image_path': plate_path,
                        'timestamp': timestamp,
                        'location': location,
                        'bbox': bbox,
                        'track_id': track_id,
                        'lane': lane_hit,
                        'signal_state': state,
                        'remaining_time': remaining_time,
                        'vehicle_type': label,
                        'confidence': confidence
                    }
                    violations.append(violation)
                    track['violations'].append(violation_id)
                    self._add_to_recent_violations(violation)
            else:
                track['signal_states'].append(None)
                
                # Lane cutting violation
                violation_id = str(uuid.uuid4())
                img_path, plate_path = self._save_crop_with_plate(frame, bbox, f'lane_cut_{track_id}_{int(time.time())}.jpg')
                violation = {
                    'id': violation_id,
                    'type': 'Lane Cutting',
                    'image_path': img_path,
                    'plate_image_path': plate_path,
                    'timestamp': timestamp,
                    'location': location,
                    'bbox': bbox,
                    'track_id': track_id,
                    'lane': 'Outside lanes',
                    'vehicle_type': label,
                    'confidence': confidence
                }
                violations.append(violation)
                track['violations'].append(violation_id)
                self._add_to_recent_violations(violation)

            # Overspeed detection based on pixel displacement over time
            try:
                if len(track['positions']) >= 2 and len(track['timestamps']) >= 2:
                    prev_pos = track['positions'][-2]
                    curr_pos = track['positions'][-1]
                    prev_ts = track['timestamps'][-2]
                    curr_ts = track['timestamps'][-1]
                    t0 = datetime.strptime(prev_ts, '%Y-%m-%d %H:%M:%S.%f')
                    t1 = datetime.strptime(curr_ts, '%Y-%m-%d %H:%M:%S.%f')
                    dt = (t1 - t0).total_seconds()
                    if dt > 0:
                        dx = curr_pos[0] - prev_pos[0]
                        dy = curr_pos[1] - prev_pos[1]
                        speed = (dx**2 + dy**2) ** 0.5 / dt  # pixels/second
                        last_spd_time = track.get('last_speed_violation_time', 0)
                        track['last_speed'] = speed
                        if speed >= self.speed_threshold and (current_time - last_spd_time) > 5.0:
                            spd_violation_id = str(uuid.uuid4())
                            spd_img_path, plate_path = self._save_crop_with_plate(frame, bbox, f'overspeed_{track_id}_{int(time.time())}.jpg')
                            spd_violation = {
                                'id': spd_violation_id,
                                'type': 'Overspeed',
                                'image_path': spd_img_path,
                                'plate_image_path': plate_path,
                                'timestamp': timestamp,
                                'location': location,
                                'bbox': bbox,
                                'track_id': track_id,
                                'lane': lane_hit or 'Unknown',
                                'vehicle_type': label,
                                'confidence': confidence,
                                'speed_pixels_per_sec': speed,
                                'speed_kmh': (speed / self.pixels_per_meter * 3.6) if self.pixels_per_meter > 0 else None
                            }
                            violations.append(spd_violation)
                            track['violations'].append(spd_violation_id)
                            track['last_speed_violation_time'] = current_time
                    self._add_to_recent_violations(spd_violation)
            except Exception:
                # Avoid overspeed detection breaking the pipeline
                pass

            # Enhanced helmet detection for two-wheelers
            if label in ['motorbike', 'motorcycle', 'bike', 'scooter']:
                helmet_detected = self._detect_helmet(frame, bbox)
                if not helmet_detected:
                    violation_id = str(uuid.uuid4())
                    img_path, plate_path = self._save_crop_with_plate(frame, bbox, f'no_helmet_{track_id}_{int(time.time())}.jpg')
                    violation = {
                        'id': violation_id,
                        'type': 'Helmet Absence',
                        'image_path': img_path,
                        'plate_image_path': plate_path,
                        'timestamp': timestamp,
                        'location': location,
                        'bbox': bbox,
                        'track_id': track_id,
                        'lane': lane_hit or 'Unknown',
                        'vehicle_type': label,
                        'confidence': confidence,
                        'helmet_confidence': 0.0
                    }
                    violations.append(violation)
                    track['violations'].append(violation_id)
                    self._add_to_recent_violations(violation)
        try:
            track_items = list(self.vehicle_tracks.items())
            n = len(track_items)
            for i in range(n):
                id_a, ta = track_items[i]
                bbox_a = ta.get('last_bbox')
                spd_a = ta.get('last_speed', 0.0)
                for j in range(i+1, n):
                    id_b, tb = track_items[j]
                    bbox_b = tb.get('last_bbox')
                    spd_b = tb.get('last_speed', 0.0)
                    if not bbox_a or not bbox_b:
                        continue
                    iou = self._bbox_iou(bbox_a, bbox_b)
                    if iou >= 0.3 and (spd_a + spd_b) >= self.accident_speed_threshold:
                        pair_key = frozenset((id_a, id_b))
                        last_time = self.accident_pairs.get(pair_key, 0)
                        if (current_time - last_time) > 10.0:
                            union = self._union_bbox(bbox_a, bbox_b)
                            acc_id = str(uuid.uuid4())
                            img_path, plate_path = self._save_crop_with_plate(frame, union, f'accident_{int(time.time())}_{acc_id}.jpg')
                            v = {
                                'id': acc_id,
                                'type': 'Accident Incident',
                                'image_path': img_path,
                                'plate_image_path': plate_path,
                                'timestamp': timestamp,
                                'location': location,
                                'bbox': union,
                                'track_id': f'{id_a},{id_b}',
                                'lane': 'Unknown',
                                'vehicle_type': 'multiple',
                                'confidence': 1.0
                            }
                            violations.append(v)
                            self._add_to_recent_violations(v)
                            self.accident_pairs[pair_key] = current_time
        except Exception:
            pass
        return violations

    def _bbox_iou(self, a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> float:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        ax2, ay2 = ax + aw, ay + ah
        bx2, by2 = bx + bw, by + bh
        ix1, iy1 = max(ax, bx), max(ay, by)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        union = aw * ah + bw * bh - inter
        return (inter / union) if union > 0 else 0.0

    def _union_bbox(self, a: Tuple[int,int,int,int], b: Tuple[int,int,int,int]) -> Tuple[int,int,int,int]:
        ax, ay, aw, ah = a
        bx, by, bw, bh = b
        x1 = min(ax, bx)
        y1 = min(ay, by)
        x2 = max(ax + aw, bx + bw)
        y2 = max(ay + ah, by + bh)
        return (x1, y1, max(0, x2 - x1), max(0, y2 - y1))
    
    def _get_or_create_track_id(self, cx: int, cy: int, label: str) -> str:
        """Simple tracking based on proximity"""
        min_distance = float('inf')
        closest_track = None
        
        for track_id, track_data in self.vehicle_tracks.items():
            if track_data.get('label') == label and track_data.get('positions'):
                last_pos = track_data['positions'][-1]
                distance = ((cx - last_pos[0])**2 + (cy - last_pos[1])**2)**0.5
                if distance < min_distance and distance < 100:  # 100 pixel threshold
                    min_distance = distance
                    closest_track = track_id
        
        return closest_track if closest_track else str(uuid.uuid4())

    def _make_nonempty_crop(self, frame, bbox: Tuple[int, int, int, int], min_size: int = 20) -> np.ndarray:
        """Create a non-empty crop from bbox; pad if needed and clamp to frame."""
        x, y, w, h = bbox
        height, width = frame.shape[:2]
        w = max(w, min_size)
        h = max(h, min_size)
        x = max(0, min(x, width - w))
        y = max(0, min(y, height - h))
        return frame[y:y+h, x:x+w]

    def _safe_save_jpeg(self, image: np.ndarray, abs_path: str) -> bool:
        """Save image with quality; return True if success, with basic error logging."""
        try:
            if image is None or image.size == 0:
                # Create tiny placeholder to avoid empty files
                image = np.zeros((20, 20, 3), dtype=np.uint8)
            ok = cv2.imwrite(abs_path, image, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
            if not ok:
                print(f'cv2.imwrite returned False for {abs_path}')
            return ok
        except Exception as e:
            print(f'Error saving JPEG at {abs_path}: {e}')
            return False

    def _detect_helmet(self, frame, bbox) -> bool:
        """Enhanced helmet detection logic"""
        x, y, w, h = bbox
        x, y = max(0, x), max(0, y)
        
        # Extract the upper portion of the bounding box (head area)
        head_region = frame[y:y+int(h*0.4), x:x+w]
        
        if head_region.size == 0:
            return False
        
        # Simple color-based helmet detection (placeholder)
        # In a real system, you would use a trained helmet detection model
        hsv = cv2.cvtColor(head_region, cv2.COLOR_BGR2HSV)
        
        # Define helmet color ranges (common helmet colors)
        helmet_ranges = [
            # Black helmets
            ([0, 0, 0], [180, 255, 50]),
            # White helmets  
            ([0, 0, 200], [180, 30, 255]),
            # Red helmets
            ([0, 120, 70], [10, 255, 255]),
            # Blue helmets
            ([100, 150, 0], [130, 255, 255])
        ]
        
        total_pixels = head_region.shape[0] * head_region.shape[1]
        helmet_pixels = 0
        
        for lower, upper in helmet_ranges:
            lower = np.array(lower, dtype=np.uint8)
            upper = np.array(upper, dtype=np.uint8)
            mask = cv2.inRange(hsv, lower, upper)
            helmet_pixels += cv2.countNonZero(mask)
        
        helmet_ratio = helmet_pixels / total_pixels if total_pixels > 0 else 0
        return helmet_ratio > self.helmet_detection_confidence
    
    def _add_to_recent_violations(self, violation: Dict) -> None:
        """Add violation to recent violations list"""
        self.recent_violations.append(violation)
        # Keep only last 50 violations
        if len(self.recent_violations) > 50:
            self.recent_violations = self.recent_violations[-50:]
    
    def get_recent_violations(self) -> List[Dict]:
        """Get recent violations for real-time display"""
        return self.recent_violations.copy()
    
    def get_vehicle_tracks(self) -> Dict:
        """Get current vehicle tracking data"""
        return self.vehicle_tracks.copy()

    def get_signal_crossings(self) -> Dict[str, List[Dict]]:
        """Get recent green/red crossings snapshots"""
        return {
            'green': self.recent_crossings['green'][-30:],
            'red': self.recent_crossings['red'][-30:]
        }
    
    def _save_crop(self, frame, bbox, filename: str) -> str:
        x, y, w, h = bbox
        crop = self._make_nonempty_crop(frame, (x, y, w, h))
        abs_path = os.path.join(VIOLATIONS_DIR_ABS, filename)
        rel_path = os.path.join(VIOLATIONS_DIR_REL, filename)
        if self._safe_save_jpeg(crop, abs_path):
            return rel_path
        return ''

    def _save_crop_with_plate(self, frame, bbox, filename: str) -> tuple[str, str]:
        """Save a high-quality vehicle crop and attempt to detect/save the number plate."""
        x, y, w, h = bbox
        # Expand box slightly for clearer crop
        pad_x = int(w * 0.1)
        pad_y = int(h * 0.1)
        x0 = max(0, x - pad_x)
        y0 = max(0, y - pad_y)
        x1 = min(frame.shape[1], x + w + pad_x)
        y1 = min(frame.shape[0], y + h + pad_y)
        crop = frame[y0:y1, x0:x1]
        abs_path = os.path.join(VIOLATIONS_DIR_ABS, filename)
        rel_path = os.path.join(VIOLATIONS_DIR_REL, filename)
        plate_rel = ''
        plate_abs = ''
        try:
            # Slight sharpening for clarity
            kernel = np.array([[0,-1,0],[-1,5,-1],[0,-1,0]])
            enhanced = cv2.filter2D(crop, -1, kernel)
            # Save with higher JPEG quality for clearer evidence
            self._safe_save_jpeg(enhanced, abs_path)

            # Try Haar cascade for license plate
            try:
                cascade_path = os.path.join(cv2.data.haarcascades, 'haarcascade_russian_plate_number.xml')
                plate_cascade = cv2.CascadeClassifier(cascade_path)
                if not plate_cascade.empty():
                    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                    gray = cv2.bilateralFilter(gray, 9, 75, 75)
                    plates = plate_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 20))
                    if len(plates) > 0:
                        x_p, y_p, w_p, h_p = max(plates, key=lambda r: r[2] * r[3])
                        plate_img = crop[y_p:y_p+h_p, x_p:x_p+w_p]
                        # Enhance readability
                        plate_img = cv2.resize(plate_img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
                        plate_gray = cv2.cvtColor(plate_img, cv2.COLOR_BGR2GRAY)
                        plate_gray = cv2.equalizeHist(plate_gray)
                        _, plate_bin = cv2.threshold(plate_gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                        plate_filename = os.path.splitext(filename)[0] + '_plate.jpg'
                        plate_abs = os.path.join(PLATES_DIR_ABS, plate_filename)
                        plate_rel = os.path.join(PLATES_DIR_REL, plate_filename)
                        self._safe_save_jpeg(plate_bin, plate_abs)
            except Exception as pe:
                print(f'Plate detection error: {pe}')
        except Exception as e:
            print(f'Error saving violation image/plate: {e}')
        return rel_path, plate_rel

    def _save_crossing_crop(self, frame, bbox, state: str, track_id: str) -> str:
        x, y, w, h = bbox
        crop = self._make_nonempty_crop(frame, (x, y, w, h))
        subdir = 'green' if state == 'green' else 'red'
        filename = f'{subdir}_cross_{track_id}_{int(time.time())}.jpg'
        abs_path = os.path.join(CROSSINGS_DIR_ABS, subdir, filename)
        rel_path = os.path.join(CROSSINGS_DIR_REL, subdir, filename)
        if self._safe_save_jpeg(crop, abs_path):
            return rel_path
        print('Error saving crossing image (cv2.imwrite failed)')
        return ''

    def _add_crossing(self, crossing: Dict) -> None:
        state = crossing.get('state', 'red')
        bucket = 'green' if state == 'green' else 'red'
        self.recent_crossings[bucket].append(crossing)
        # Keep only last 50 entries per bucket
        if len(self.recent_crossings[bucket]) > 50:
            self.recent_crossings[bucket] = self.recent_crossings[bucket][-50:]


def handle_violations(violations: List[Dict]) -> None:
    """Persist and alert for each violation."""
    for v in violations:
        vid = insert_violation(v['type'], v['image_path'], v['timestamp'], v.get('location'), 'pending')
        # Use absolute path for email attachments to avoid working-dir issues
        img_rel = v.get('image_path') or ''
        plate_rel = v.get('plate_image_path') or ''
        img_abs = os.path.join(BASE_DIR, img_rel) if img_rel and not os.path.isabs(img_rel) else img_rel
        plate_abs = os.path.join(BASE_DIR, plate_rel) if plate_rel and not os.path.isabs(plate_rel) else plate_rel
        sent = send_violation_alert(v['type'], img_abs, v['timestamp'], v.get('location'), plate_abs)
        # Update status accordingly (optional)
        # In sqlite helper, we could mark notification sent; skipping here for brevity
        if sent:
            print(f'Alert sent for violation {vid}: {v["type"]} at {v["timestamp"]}')