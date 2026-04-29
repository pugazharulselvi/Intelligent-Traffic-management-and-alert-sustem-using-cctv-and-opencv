import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional
import json

class ROIManager:
    def __init__(self):
        self.roi_points = {}
        self.current_lane = None
        self.temp_points = []
        
    def add_roi_point(self, lane_name: str, x: int, y: int) -> bool:
        """Add a point to the ROI for a specific lane"""
        if lane_name not in self.roi_points:
            self.roi_points[lane_name] = []
        
        self.roi_points[lane_name].append((x, y))
        return True
    
    def set_roi_points(self, lane_name: str, points: List[Tuple[int, int]]) -> bool:
        """Set all ROI points for a specific lane"""
        self.roi_points[lane_name] = points
        return True
    
    def get_roi_points(self, lane_name: str = None) -> Dict or List:
        """Get ROI points for a specific lane or all lanes"""
        if lane_name:
            return self.roi_points.get(lane_name, [])
        return self.roi_points
    
    def remove_roi(self, lane_name: str) -> bool:
        """Remove ROI for a specific lane"""
        if lane_name in self.roi_points:
            del self.roi_points[lane_name]
            return True
        return False
    
    def clear_all_rois(self) -> bool:
        """Clear all ROI points"""
        self.roi_points.clear()
        return True
    
    def get_lane_names(self) -> List[str]:
        """Get list of all lane names"""
        return list(self.roi_points.keys())
    
    def validate_roi(self, lane_name: str) -> bool:
        """Validate if ROI has enough points to form a polygon"""
        points = self.roi_points.get(lane_name, [])
        return len(points) >= 3
    
    def draw_roi(self, frame: np.ndarray, lane_name: str = None, color: Tuple[int, int, int] = (255, 0, 0), thickness: int = 2) -> np.ndarray:
        """Draw ROI on frame"""
        if lane_name:
            # Draw specific lane ROI
            if lane_name in self.roi_points and len(self.roi_points[lane_name]) > 2:
                points = np.array(self.roi_points[lane_name], np.int32)
                cv2.polylines(frame, [points], True, color, thickness)
                
                # Add lane label
                if len(points) > 0:
                    label_pos = tuple(points[0])
                    cv2.putText(frame, lane_name, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        else:
            # Draw all ROIs with different colors
            colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255), (0, 255, 255)]
            for i, (lane_name, points) in enumerate(self.roi_points.items()):
                if len(points) > 2:
                    color = colors[i % len(colors)]
                    points_array = np.array(points, np.int32)
                    cv2.polylines(frame, [points_array], True, color, thickness)
                    
                    # Add lane label
                    if len(points_array) > 0:
                        label_pos = tuple(points_array[0])
                        cv2.putText(frame, lane_name, label_pos, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        
        return frame
    
    def draw_roi_filled(self, frame: np.ndarray, lane_name: str, color: Tuple[int, int, int] = (255, 0, 0), alpha: float = 0.3) -> np.ndarray:
        """Draw filled ROI on frame with transparency"""
        if lane_name in self.roi_points and len(self.roi_points[lane_name]) > 2:
            points = np.array(self.roi_points[lane_name], np.int32)
            overlay = frame.copy()
            cv2.fillPoly(overlay, [points], color)
            frame = cv2.addWeighted(frame, 1 - alpha, overlay, alpha, 0)
        
        return frame
    
    def point_in_roi(self, point: Tuple[int, int], lane_name: str) -> bool:
        """Check if a point is inside a specific ROI"""
        if lane_name not in self.roi_points or len(self.roi_points[lane_name]) < 3:
            return False
        
        return self._point_in_polygon(point, self.roi_points[lane_name])

    def is_point_inside_roi(self, point: Tuple[int, int], lane_name: str) -> bool:
        """Alias for compatibility with violation detector expecting this method name"""
        return self.point_in_roi(point, lane_name)
    
    def _point_in_polygon(self, point: Tuple[int, int], polygon: List[Tuple[int, int]]) -> bool:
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
    
    def get_roi_bounds(self, lane_name: str) -> Optional[Tuple[int, int, int, int]]:
        """Get bounding box of ROI (x, y, width, height)"""
        if lane_name not in self.roi_points or len(self.roi_points[lane_name]) < 3:
            return None
        
        points = np.array(self.roi_points[lane_name])
        x_min, y_min = np.min(points, axis=0)
        x_max, y_max = np.max(points, axis=0)
        
        return (int(x_min), int(y_min), int(x_max - x_min), int(y_max - y_min))
    
    def save_rois_to_file(self, filename: str) -> bool:
        """Save ROI data to JSON file"""
        try:
            with open(filename, 'w') as f:
                json.dump(self.roi_points, f, indent=2)
            return True
        except Exception as e:
            print(f"Error saving ROIs: {e}")
            return False
    
    def load_rois_from_file(self, filename: str) -> bool:
        """Load ROI data from JSON file"""
        try:
            with open(filename, 'r') as f:
                self.roi_points = json.load(f)
            return True
        except Exception as e:
            print(f"Error loading ROIs: {e}")
            return False
    
    def get_roi_area(self, lane_name: str) -> float:
        """Calculate the area of an ROI using the shoelace formula"""
        if lane_name not in self.roi_points or len(self.roi_points[lane_name]) < 3:
            return 0.0
        
        points = self.roi_points[lane_name]
        n = len(points)
        area = 0.0
        
        for i in range(n):
            j = (i + 1) % n
            area += points[i][0] * points[j][1]
            area -= points[j][0] * points[i][1]
        
        return abs(area) / 2.0
    
    def is_roi_valid(self, lane_name: str) -> bool:
        """Check if ROI is valid (has at least 3 points and forms a proper polygon)"""
        if lane_name not in self.roi_points:
            return False
        
        points = self.roi_points[lane_name]
        if len(points) < 3:
            return False
        
        # Check if area is greater than 0
        area = self.get_roi_area(lane_name)
        return area > 0