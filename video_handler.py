import cv2
import numpy as np
import os
import uuid
from typing import Optional, Tuple, Union
from werkzeug.utils import secure_filename

class VideoHandler:
    def __init__(self, upload_folder: str = "static/uploads"):
        self.cap = None
        self.current_source = None
        self.upload_folder = upload_folder
        self.supported_formats = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}
        self.max_file_size = 100 * 1024 * 1024  # 100MB
        
        # Ensure upload directory exists
        os.makedirs(self.upload_folder, exist_ok=True)
    
    def set_camera_source(self, camera_id: int = 0) -> Tuple[bool, str]:
        """Set camera as video source"""
        try:
            # Release existing capture
            self.release_current_source()
            
            # Try to open camera
            self.cap = cv2.VideoCapture(camera_id)
            
            if not self.cap.isOpened():
                return False, f"Could not open camera {camera_id}"
            
            # Test if camera is working
            ret, frame = self.cap.read()
            if not ret:
                self.cap.release()
                self.cap = None
                return False, f"Camera {camera_id} is not providing frames"
            
            self.current_source = f"camera_{camera_id}"
            return True, f"Camera {camera_id} connected successfully"
            
        except Exception as e:
            return False, f"Error connecting to camera: {str(e)}"
    
    def set_video_file_source(self, file_path: str) -> Tuple[bool, str]:
        """Set video file as source"""
        try:
            # Check if file exists
            if not os.path.exists(file_path):
                return False, "Video file not found"
            
            # Check file extension
            file_ext = os.path.splitext(file_path)[1].lower()
            if file_ext not in self.supported_formats:
                return False, f"Unsupported video format. Supported: {', '.join(self.supported_formats)}"
            
            # Release existing capture
            self.release_current_source()
            
            # Open video file
            self.cap = cv2.VideoCapture(file_path)
            
            if not self.cap.isOpened():
                return False, "Could not open video file"
            
            # Test if video is readable
            ret, frame = self.cap.read()
            if not ret:
                self.cap.release()
                self.cap = None
                return False, "Video file is corrupted or unreadable"
            
            # Reset to beginning
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            
            self.current_source = file_path
            return True, f"Video file loaded successfully: {os.path.basename(file_path)}"
            
        except Exception as e:
            return False, f"Error loading video file: {str(e)}"
    
    def save_uploaded_file(self, file) -> Tuple[bool, str, str]:
        """Save uploaded file and return success status, message, and file path"""
        try:
            if not file or file.filename == '':
                return False, "No file selected", ""
            
            # Check file size
            file.seek(0, os.SEEK_END)
            file_size = file.tell()
            file.seek(0)
            
            if file_size > self.max_file_size:
                return False, f"File too large. Maximum size: {self.max_file_size // (1024*1024)}MB", ""
            
            # Check file extension
            filename = secure_filename(file.filename)
            file_ext = os.path.splitext(filename)[1].lower()
            
            if file_ext not in self.supported_formats:
                return False, f"Unsupported format. Supported: {', '.join(self.supported_formats)}", ""
            
            # Generate unique filename
            unique_filename = f"{uuid.uuid4()}_{filename}"
            file_path = os.path.join(self.upload_folder, unique_filename)
            
            # Save file
            file.save(file_path)
            
            return True, "File uploaded successfully", file_path
            
        except Exception as e:
            return False, f"Error saving file: {str(e)}", ""
    
    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Get next frame from current video source"""
        if self.cap is None or not self.cap.isOpened():
            return False, None
        
        ret, frame = self.cap.read()
        
        # If video file ended, loop back to beginning
        if not ret and self.current_source and not self.current_source.startswith("camera_"):
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ret, frame = self.cap.read()
        
        return ret, frame
    
    def get_video_info(self) -> dict:
        """Get information about current video source"""
        if self.cap is None or not self.cap.isOpened():
            return {}
        
        info = {
            'source': self.current_source,
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
        }
        
        # Add video-specific info
        if self.current_source and not self.current_source.startswith("camera_"):
            info.update({
                'total_frames': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                'current_frame': int(self.cap.get(cv2.CAP_PROP_POS_FRAMES)),
                'duration': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) / self.cap.get(cv2.CAP_PROP_FPS) if self.cap.get(cv2.CAP_PROP_FPS) > 0 else 0
            })
        
        return info
    
    def is_source_active(self) -> bool:
        """Check if video source is active and providing frames"""
        return self.cap is not None and self.cap.isOpened()
    
    def release_current_source(self) -> None:
        """Release current video source"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.current_source = None
    
    def get_current_source(self) -> Optional[str]:
        """Get current video source identifier"""
        return self.current_source
    
    def set_video_position(self, frame_number: int) -> bool:
        """Set video position to specific frame (only for video files)"""
        if self.cap is None or not self.cap.isOpened():
            return False
        
        if self.current_source and self.current_source.startswith("camera_"):
            return False  # Cannot set position for camera
        
        try:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
            return True
        except Exception:
            return False
    
    def get_video_position(self) -> int:
        """Get current video position (frame number)"""
        if self.cap is None or not self.cap.isOpened():
            return 0
        
        return int(self.cap.get(cv2.CAP_PROP_POS_FRAMES))
    
    def cleanup_old_uploads(self, max_age_hours: int = 24) -> int:
        """Clean up old uploaded files"""
        if not os.path.exists(self.upload_folder):
            return 0
        
        import time
        current_time = time.time()
        max_age_seconds = max_age_hours * 3600
        deleted_count = 0
        
        try:
            for filename in os.listdir(self.upload_folder):
                file_path = os.path.join(self.upload_folder, filename)
                if os.path.isfile(file_path):
                    file_age = current_time - os.path.getctime(file_path)
                    if file_age > max_age_seconds:
                        os.remove(file_path)
                        deleted_count += 1
        except Exception as e:
            print(f"Error cleaning up uploads: {e}")
        
        return deleted_count
    
    def get_supported_formats(self) -> set:
        """Get supported video formats"""
        return self.supported_formats.copy()
    
    def get_max_file_size(self) -> int:
        """Get maximum allowed file size in bytes"""
        return self.max_file_size
    
    def set_max_file_size(self, size_bytes: int) -> None:
        """Set maximum allowed file size"""
        self.max_file_size = size_bytes
    
    def validate_video_file(self, file_path: str) -> Tuple[bool, str]:
        """Validate video file without opening it as source"""
        try:
            if not os.path.exists(file_path):
                return False, "File does not exist"
            
            # Check file extension
            file_ext = os.path.splitext(file_path)[1].lower()
            if file_ext not in self.supported_formats:
                return False, f"Unsupported format: {file_ext}"
            
            # Try to open with OpenCV
            test_cap = cv2.VideoCapture(file_path)
            if not test_cap.isOpened():
                test_cap.release()
                return False, "Cannot open video file"
            
            # Test reading a frame
            ret, frame = test_cap.read()
            test_cap.release()
            
            if not ret:
                return False, "Cannot read video frames"
            
            return True, "Video file is valid"
            
        except Exception as e:
            return False, f"Validation error: {str(e)}"