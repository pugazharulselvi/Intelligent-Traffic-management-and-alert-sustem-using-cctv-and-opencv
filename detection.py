import cv2
import numpy as np
import random
from typing import Dict, List, Tuple, Optional

try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

class VehicleDetector:
    def __init__(self):
        self.model = None
        self.net = None
        self.output_layers = None
        self.ultra_model = None
        # Include common vehicle classes; "ambulance" may appear in custom models
        self.classes = ["car", "truck", "bus", "motorbike", "bike", "ambulance"]

    def load_ultralytics_model(self, weights_path: str = 'yolov8n.pt') -> bool:
        """Load Ultralytics YOLO model if available."""
        try:
            if YOLO is None:
                raise RuntimeError('Ultralytics not installed')
            # Allow overriding weights via environment or presence of a more accurate local file
            import os
            env_path = os.environ.get('YOLO_WEIGHTS')
            candidate = env_path or (
                'yolov8s.pt' if os.path.exists('yolov8s.pt') else weights_path
            )
            self.ultra_model = YOLO(candidate)
            # Use model-provided names if available and keep common vehicle set
            try:
                name_map = self.ultra_model.names
                if isinstance(name_map, dict):
                    self.classes = [
                        'car','truck','bus','motorbike','motorcycle','bicycle','bike','ambulance'
                    ]
            except Exception:
                pass
            self.model = 'ultralytics'
            print(f"Ultralytics model loaded: {candidate}")
            return True
        except Exception as e:
            print(f"Error loading Ultralytics model: {e}")
            return False
        
    def load_yolo_model(self, weights_path: str = None, config_path: str = None, classes_path: str = None):
        """Load YOLO model for vehicle detection"""
        try:
            if weights_path and config_path:
                self.net = cv2.dnn.readNet(weights_path, config_path)
                layer_names = self.net.getLayerNames()
                self.output_layers = [layer_names[i[0] - 1] for i in self.net.getUnconnectedOutLayers()]
                
                if classes_path:
                    with open(classes_path, 'r') as f:
                        self.classes = [line.strip() for line in f.readlines()]
                
                self.model = "yolo"
                return True
            else:
                # Use placeholder model for demonstration
                self.model = "placeholder"
                return True
        except Exception as e:
            print(f"Error loading YOLO model: {e}")
            self.model = "placeholder"
            return False
    
    def detect_vehicles_yolo(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
        """Detect vehicles using YOLO model"""
        if self.net is None:
            return []
        
        height, width = frame.shape[:2]
        
        # Create blob from image
        blob = cv2.dnn.blobFromImage(frame, 0.00392, (416, 416), (0, 0, 0), True, crop=False)
        self.net.setInput(blob)
        outputs = self.net.forward(self.output_layers)
        
        boxes = []
        confidences = []
        class_ids = []
        
        for output in outputs:
            for detection in output:
                scores = detection[5:]
                class_id = np.argmax(scores)
                confidence = scores[class_id]
                
                if confidence > 0.5 and class_id < len(self.classes):
                    # Object detected
                    center_x = int(detection[0] * width)
                    center_y = int(detection[1] * height)
                    w = int(detection[2] * width)
                    h = int(detection[3] * height)
                    
                    # Rectangle coordinates
                    x = int(center_x - w / 2)
                    y = int(center_y - h / 2)
                    
                    boxes.append([x, y, w, h])
                    confidences.append(float(confidence))
                    class_ids.append(class_id)
        
        # Apply non-maximum suppression
        indexes = cv2.dnn.NMSBoxes(boxes, confidences, 0.5, 0.4)
        
        detections = []
        if len(indexes) > 0:
            for i in indexes.flatten():
                x, y, w, h = boxes[i]
                confidence = confidences[i]
                class_name = self.classes[class_ids[i]]
                detections.append((x, y, w, h, confidence, class_name))
        
        return detections

    def detect_vehicles_ultralytics(self, frame: np.ndarray) -> List[Tuple[int, int, int, int, float, str]]:
        """Detect vehicles using Ultralytics YOLO with robust class filtering."""
        if self.ultra_model is None:
            return []
        detections: List[Tuple[int,int,int,int,float,str]] = []
        try:
            results = self.ultra_model(frame, verbose=False)
            if not results:
                return []
            res = results[0]
            if res.boxes is None:
                return []
            names = res.names if hasattr(res, 'names') else {}
            allowed_names = {'car','truck','bus','motorcycle','bicycle','ambulance'}
            allowed_ids = set()
            if isinstance(names, dict):
                for cid, cname in names.items():
                    if cname in allowed_names:
                        allowed_ids.add(int(cid))
            # If names are not available, fallback to string matching per box
            seen_labels = set()
            for box in res.boxes:
                xyxy = box.xyxy[0].cpu().numpy()
                conf = float(box.conf[0].cpu().numpy()) if hasattr(box, 'conf') else 0.0
                cls_id = int(box.cls[0].cpu().numpy()) if hasattr(box, 'cls') else -1
                label = names.get(cls_id, str(cls_id)) if isinstance(names, dict) else str(cls_id)
                seen_labels.add(label)
                if allowed_ids and cls_id not in allowed_ids:
                    continue
                if not allowed_ids:
                    # Fallback string check
                    if label not in allowed_names and label not in {'motorbike','bike','ambulance'}:
                        continue
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                x, y, w, h = x1, y1, max(0, x2 - x1), max(0, y2 - y1)
                # Normalize label names to our set for downstream logic
                if label == 'motorcycle':
                    label = 'motorbike'
                if label == 'bicycle':
                    label = 'bike'
                detections.append((x, y, w, h, conf, label))
            if not detections:
                print(f"No vehicle detections after filtering; seen labels: {sorted(seen_labels)}")
        except Exception as e:
            print(f"Error in Ultralytics detection: {e}")
        return detections
    
    def simulate_vehicle_detection(self, frame: np.ndarray, roi_points: Dict) -> List[Tuple[int, int, int, int, float, str]]:
        """Simulate vehicle detection for demonstration purposes"""
        detections = []
        height, width = frame.shape[:2]
        
        if not roi_points:
            # No ROIs: generate a few random vehicles anywhere in the frame
            num_vehicles = random.randint(1, 4)
            for _ in range(num_vehicles):
                w = random.randint(40, 120)
                h = random.randint(30, 90)
                x = random.randint(0, max(0, width - w))
                y = random.randint(0, max(0, height - h))
                confidence = random.uniform(0.7, 0.95)
                vehicle_type = random.choice(self.classes)
                detections.append((x, y, w, h, confidence, vehicle_type))
        else:
            # Generate random vehicles in ROI areas
            for lane_name, points in roi_points.items():
                if len(points) >= 3:
                    # Calculate ROI bounding box
                    points_array = np.array(points)
                    min_x, min_y = np.min(points_array, axis=0)
                    max_x, max_y = np.max(points_array, axis=0)
                    
                    # Randomly generate 0-3 vehicles in this ROI
                    num_vehicles = random.randint(0, 3)
                    for _ in range(num_vehicles):
                        # Random position within ROI bounds
                        x = random.randint(int(min_x), int(max_x - 60))
                        y = random.randint(int(min_y), int(max_y - 40))
                        w = random.randint(40, 80)
                        h = random.randint(30, 50)
                        
                        # Ensure vehicle is within frame
                        x = max(0, min(x, width - w))
                        y = max(0, min(y, height - h))
                        
                        confidence = random.uniform(0.7, 0.95)
                        vehicle_type = random.choice(self.classes)
                        
                        detections.append((x, y, w, h, confidence, vehicle_type))
        
        return detections
    
    def process_detections(self, detections: List[Tuple], roi_points: Dict, vehicle_counts: Dict) -> Dict:
        """Process detections and count vehicles in each ROI"""
        # Reset counts
        for lane in roi_points.keys():
            vehicle_counts[lane] = 0
        
        # Count vehicles in each ROI
        for detection in detections:
            x, y, w, h, confidence, vehicle_type = detection
            center_x = x + w // 2
            center_y = y + h // 2
            
            for lane_name, points in roi_points.items():
                if len(points) >= 3 and self.point_in_polygon((center_x, center_y), points):
                    vehicle_counts[lane_name] += 1
        
        return vehicle_counts
    
    def point_in_polygon(self, point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
        """Check if a point is inside a polygon using ray casting algorithm"""
        x, y = point
        n = len(polygon)
        inside = False
        
        p1x, p1y = polygon[0]
        for i in range(1, n + 1):
            p2x, p2y = polygon[i % n]
            if y > min(p1y, p2y):
                if y <= max(p1y, p2y):
                    if x <= max(p1x, p2x):
                        if p1y != p2y:
                            xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                        if p1x == p2x or x <= xinters:
                            inside = not inside
            p1x, p1y = p2x, p2y
        
        return inside
    
    def draw_detections(self, frame: np.ndarray, detections: List[Tuple]) -> np.ndarray:
        """Draw detection boxes on frame"""
        for detection in detections:
            x, y, w, h, confidence, vehicle_type = detection
            
            # Draw bounding box
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
            
            # Draw label
            label = f"{vehicle_type}: {confidence:.2f}"
            label_size = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)[0]
            cv2.rectangle(frame, (x, y - label_size[1] - 10), (x + label_size[0], y), (0, 255, 0), -1)
            cv2.putText(frame, label, (x, y - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 2)
        
        return frame