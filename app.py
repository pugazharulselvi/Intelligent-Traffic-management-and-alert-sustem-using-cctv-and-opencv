from flask import Flask, render_template, Response, request, jsonify
import cv2
import numpy as np
import os
import time
from collections import defaultdict

# Import our custom modules
from detection import VehicleDetector
from roi_manager import ROIManager
from signal_controller import TrafficSignalController
from video_handler import VideoHandler
from violations import ViolationDetector, handle_violations
from database import init_db, get_violations, get_violation_stats, get_detections_by_date, clear_all_detections, get_helmet_violations_by_date, get_violations_by_types, clear_violations_by_types, update_violation_status_by_ids, get_violations_by_ids
from email_service import send_violation_alert, get_email_config, set_email_config

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Initialize components
detector = VehicleDetector()
roi_manager = ROIManager()
signal_controller = TrafficSignalController()
video_handler = VideoHandler(UPLOAD_FOLDER)
violation_detector = None

# Global state variables
detection_active = False
vehicle_counts = {}

def initialize_system():
    """Initialize the traffic monitoring system"""
    global detector, roi_manager, signal_controller, video_handler, violation_detector
    
    # Ensure upload directory exists
    os.makedirs(UPLOAD_FOLDER, exist_ok=True)
    
    # Initialize database
    init_db()
    
    # Initialize violation detector
    violation_detector = ViolationDetector()
    
    # Try to load Ultralytics YOLO first; fallback to OpenCV DNN; else placeholder
    loaded = False
    try:
        loaded = detector.load_ultralytics_model('yolov8n.pt')
        if loaded:
            print("Ultralytics YOLO initialized")
    except Exception as e:
        print(f"Ultralytics load failed: {e}")

    if not loaded:
        try:
            loaded = detector.load_yolo_model()
            if loaded:
                print("OpenCV DNN YOLO initialized")
        except Exception as e:
            print(f"YOLO DNN load failed: {e}")

    if not loaded:
        detector.model = "placeholder"
        print("Using placeholder detection")

def generate_frames():
    """Generate video frames for streaming"""
    global detection_active, vehicle_counts
    
    while True:
        success, frame = video_handler.get_frame()
        if not success:
            # If no video source, create a blank frame
            frame = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(frame, "No Video Source", (200, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        else:
            frame = process_frame(frame)
        
        # Encode frame as JPEG
        ret, buffer = cv2.imencode('.jpg', frame)
        if ret:
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

def process_frame(frame):
    """Process each frame for detection and visualization"""
    global detection_active, vehicle_counts
    
    try:
        # Draw ROIs
        frame = roi_manager.draw_roi(frame)
        
        # Run detection when toggled on, even if no lanes are defined.
        # If no lanes, we still perform detection and visualization; counts/signals will be minimal.
        if detection_active:
            # Perform vehicle detection
            if detector.model == "placeholder":
                detections = detector.simulate_vehicle_detection(frame, roi_manager.get_roi_points())
            elif detector.model == "ultralytics":
                detections = detector.detect_vehicles_ultralytics(frame)
            else:
                detections = detector.detect_vehicles_yolo(frame)
            
            # Draw detections
            frame = detector.draw_detections(frame, detections)
            
            # Process detections and update counts
            vehicle_counts = detector.process_detections(detections, roi_manager.get_roi_points(), vehicle_counts)
            
            # Update signal timing only when lanes exist
            if roi_manager.get_lane_names():
                signal_controller.update_signal_timing(vehicle_counts)
            
            # Detect violations if violation detector is available
            if violation_detector:
                # Convert detections to dict format expected by violation detector
                det_dicts = []
                try:
                    for x, y, w, h, confidence, vehicle_type in detections:
                        det_dicts.append({
                            'bbox': (int(x), int(y), int(w), int(h)),
                            'label': vehicle_type,
                            'confidence': float(confidence)
                        })
                except Exception:
                    det_dicts = []

                violations = violation_detector.detect(frame, det_dicts, roi_manager, signal_controller)
                if violations:
                    handle_violations(violations)
            
            # Draw signal information
            frame = draw_signal_info(frame)
        
        # Draw status information
        frame = draw_status_info(frame)
        
    except Exception as e:
        print(f"Error processing frame: {e}")
        cv2.putText(frame, f"Processing Error: {str(e)}", (10, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    
    return frame

def draw_signal_info(frame):
    """Draw traffic signal information on frame"""
    try:
        current_green = signal_controller.get_current_green_lane()
        if current_green:
            # Highlight current green lane
            roi_manager.draw_roi_filled(frame, current_green, (0, 255, 0), 0.2)
            
            # Draw signal status
            y_offset = 30
            cv2.putText(frame, f"Green Lane: {current_green}", (10, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Draw signal timers
            signals = signal_controller.get_all_signals()
            for i, (lane, signal_info) in enumerate(signals.items()):
                y_pos = y_offset + 30 + (i * 25)
                state = signal_info.get('state', 'red')
                remaining = signal_info.get('remaining_time', 0)
                
                color = (0, 255, 0) if state == 'green' else (0, 0, 255)
                cv2.putText(frame, f"{lane}: {state.upper()} ({remaining:.1f}s)", 
                           (10, y_pos), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    
    except Exception as e:
        print(f"Error drawing signal info: {e}")
    
    return frame

def draw_status_info(frame):
    """Draw system status information on frame"""
    try:
        height, width = frame.shape[:2]
        
        # Draw detection status
        status_text = "DETECTION: ON" if detection_active else "DETECTION: OFF"
        status_color = (0, 255, 0) if detection_active else (0, 0, 255)
        cv2.putText(frame, status_text, (width - 200, 30), 
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, status_color, 2)
        
        # Draw video source info
        source = video_handler.get_current_source()
        if source:
            source_text = f"Source: {os.path.basename(source) if not source.startswith('camera_') else source}"
            cv2.putText(frame, source_text, (width - 300, 60), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        # Draw vehicle counts
        if vehicle_counts:
            y_offset = height - 100
            cv2.putText(frame, "Vehicle Counts:", (width - 200, y_offset), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            
            for i, (lane, count) in enumerate(vehicle_counts.items()):
                y_pos = y_offset + 25 + (i * 20)
                cv2.putText(frame, f"{lane}: {count}", (width - 200, y_pos), 
                           cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    
    except Exception as e:
        print(f"Error drawing status info: {e}")
    
    return frame

# Routes
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detect')
def detect():
    return render_template('detect.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/set_video_source', methods=['POST'])
def set_video_source():
    """Handle video source selection"""
    try:
     
        if request.content_type and 'multipart/form-data' in request.content_type:
            
            source_type = request.form.get('source_type')
            
            if source_type == 'camera':
                camera_id = int(request.form.get('camera_id', 0))
                success, message = video_handler.set_camera_source(camera_id)
                
            elif source_type == 'upload':
                if 'video_file' not in request.files:
                    return jsonify({'success': False, 'message': 'No file uploaded'})
                
                file = request.files['video_file']
                success, message, file_path = video_handler.save_uploaded_file(file)
                
                if success:
                    success, message = video_handler.set_video_file_source(file_path)
            
            else:
                return jsonify({'success': False, 'message': 'Invalid source type'})
        else:
            
            data = request.get_json()
            if not data:
                return jsonify({'success': False, 'message': 'Invalid request format'})
                
            source_type = data.get('source_type')
            
            if source_type == 'camera':
                camera_id = int(data.get('camera_id', 0))
                success, message = video_handler.set_camera_source(camera_id)
                
            elif source_type == 'upload':
                return jsonify({'success': False, 'message': 'File upload requires multipart/form-data'})
            
            elif source_type == 'none':
                video_handler.release_current_source()
                return jsonify({'success': True, 'message': 'Camera turned off successfully'})
            
            else:
                return jsonify({'success': False, 'message': 'Invalid source type'})
        
        return jsonify({'success': success, 'message': message})
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/set_roi', methods=['POST'])
def set_roi():
    """Handle ROI selection"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'message': 'Invalid request format'})
            
        lane_name = data.get('lane_name')
        points = data.get('points', [])
        
        if not lane_name:
            return jsonify({'success': False, 'message': 'Lane name is required'})
        
        if len(points) < 3:
            return jsonify({'success': False, 'message': 'At least 3 points required for ROI'})
        
        # Convert points to tuples
        roi_points = [(int(p['x']), int(p['y'])) for p in points]
        
        # Set ROI points
        roi_manager.set_roi_points(lane_name, roi_points)
        
        # Initialize vehicle count for this lane
        vehicle_counts[lane_name] = 0
        
        return jsonify({'success': True, 'message': f'ROI set for lane: {lane_name}'})
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error setting ROI: {str(e)}'})

@app.route('/get_lanes', methods=['GET'])
def get_lanes():
    """Get list of defined lanes"""
    try:
        lanes = roi_manager.get_lane_names()
        return jsonify({'success': True, 'lanes': lanes})
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/remove_lane', methods=['POST'])
def remove_lane():
    """Remove a lane ROI"""
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'message': 'Invalid request format'})
            
        lane_name = data.get('lane_name')
        
        if not lane_name:
            return jsonify({'success': False, 'message': 'Lane name is required'})
        
        success = roi_manager.remove_roi(lane_name)
        
        if success and lane_name in vehicle_counts:
            del vehicle_counts[lane_name]
        
        return jsonify({'success': success, 'message': f'Lane {lane_name} removed' if success else 'Lane not found'})
        
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/toggle_detection', methods=['POST'])
def toggle_detection():
    """Toggle detection on/off"""
    global detection_active, vehicle_counts
    
    try:
        data = request.get_json()
        if not data:
            return jsonify({'success': False, 'message': 'Invalid request format'})
            
        activate = data.get('activate', False)
        
        if activate:
            # Initialize detection (allow even if no lanes defined)
            detection_active = True
            
            lanes = roi_manager.get_lane_names()
            if lanes:
                # Initialize vehicle counts
                for lane in lanes:
                    vehicle_counts[lane] = 0
                # Initialize signal controller when lanes exist
                signal_controller.initialize_signals(lanes)
                return jsonify({'success': True, 'message': 'Detection started'})
            else:
                # No lanes defined: still start detection, but inform minimal analytics
                vehicle_counts = {}
                return jsonify({'success': True, 'message': 'Detection started (no lanes defined; analytics limited until ROI is set)'})
        else:
            detection_active = False
            return jsonify({'success': True, 'message': 'Detection stopped'})
            
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'})

@app.route('/get_status', methods=['GET'])
def get_status():
    """Get current system status"""
    try:
        status = {
            'detection_active': detection_active,
            'vehicle_counts': vehicle_counts.copy(),
            'current_green_lane': signal_controller.get_current_green_lane(),
            'signal_timers': signal_controller.get_all_signals(),
            'video_source': video_handler.get_current_source(),
            'video_info': video_handler.get_video_info(),
            'lanes': roi_manager.get_lane_names()
        }
        
        return jsonify(status)
        
    except Exception as e:
        return jsonify({'error': f'Error getting status: {str(e)}'})
        
@app.route('/vehicle_detections', methods=['GET'])
def vehicle_detections():
    """Get vehicle detection results and statistics"""
    try:
        # Get current vehicle counts from ROIs
        current_counts = vehicle_counts.copy()
        
        # Get violation statistics from database
        violation_stats = get_violation_stats()
        
        # Get recent violations
        recent_violations = get_violations(limit=10)
        
        # Combine all data
        result = {
            'vehicle_counts': current_counts,
            'violation_stats': violation_stats,
            'recent_violations': recent_violations
        }
        
        return jsonify(result)
        
    except Exception as e:
        return jsonify({'error': f'Error getting vehicle detections: {str(e)}'})

@app.route('/dashboard')
def dashboard():
    """Display the traffic monitoring dashboard"""
    violations = get_violations()
    stats = get_violation_stats()
    
    # Get detections and organize by date
    all_detections = get_detections_by_date()
    detections_by_date = defaultdict(list)
    for detection in all_detections:
        detections_by_date[detection['date']].append(detection)
    
    # Get helmet violations and organize by date
    all_helmet_violations = get_helmet_violations_by_date()
    helmet_violations_by_date = defaultdict(list)
    for violation in all_helmet_violations:
        helmet_violations_by_date[violation['date']].append(violation)

    # Group general violations (with images) by date for Vehicle Detections
    violated_detections_by_date = defaultdict(list)
    for v in violations:
        img = v.get('image_path')
        if not img:
            continue
        ts = v.get('timestamp', '')
        # Derive date string from timestamp (YYYY-MM-DD ...)
        date_key = ts.split(' ')[0] if ts else 'Unknown'
        violated_detections_by_date[date_key].append(v)
    
    return render_template('dashboard.html', violations=violations, stats=stats, 
                         detections=violated_detections_by_date, helmet_violations=helmet_violations_by_date)

@app.route('/clear_detections', methods=['POST'])
def clear_detections():
    """Clear all stored detection data"""
    try:
        # Delete detection images from filesystem
        try:
            all_detections = get_detections_by_date()
            for det in all_detections:
                img = det.get('image_path')
                if img and os.path.exists(img):
                    try:
                        os.remove(img)
                    except Exception as _e:
                        print(f"Failed to remove detection image {img}: {_e}")
        except Exception as e:
            print(f"Error while gathering detections for removal: {e}")

        # Delete helmet violation images from filesystem
        try:
            all_helmet = get_helmet_violations_by_date()
            for hv in all_helmet:
                img = hv.get('image_path')
                if img and os.path.exists(img):
                    try:
                        os.remove(img)
                    except Exception as _e:
                        print(f"Failed to remove helmet violation image {img}: {_e}")
        except Exception as e:
            print(f"Error while gathering helmet violations for removal: {e}")

        # Delete specific violation images (Helmet Absence, Overspeed, Lane Cutting) and clear those rows
        try:
            types_to_clear = ['Helmet Absence', 'Overspeed', 'Lane Cutting', 'Accident Incident']
            vrows = get_violations_by_types(types_to_clear)
            for v in vrows:
                vimg = v.get('image_path')
                if vimg and os.path.exists(vimg):
                    try:
                        os.remove(vimg)
                    except Exception as _e:
                        print(f"Failed to remove violation image {vimg}: {_e}")
            clear_violations_by_types(types_to_clear)
        except Exception as e:
            print(f"Error while clearing specific violations: {e}")

        # Clear records from database
        clear_all_detections()
        return jsonify({'success': True, 'message': 'Detections, helmet violations, and selected violation images cleared successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/reset_analytics', methods=['POST'])
def reset_analytics():
    """Reset traffic analytics data"""
    global vehicle_counts
    try:
        # Reset vehicle counts
        vehicle_counts.clear()
        
        # Reset violation detector data if it exists
        if violation_detector:
            violation_detector.vehicle_tracks.clear()
            violation_detector.recent_violations.clear()
        
        return jsonify({'success': True, 'message': 'Analytics data reset successfully'})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/alerts')
def alerts():
    """Alerts page"""
    return render_template('alerts.html')

@app.route('/admin')
def admin():
    return render_template('admin.html')

@app.route('/api/email-config', methods=['GET','POST'])
def email_config_api():
    try:
        if request.method == 'GET':
            cfg = get_email_config()
            safe = {k: ("***" if k=='SMTP_PASS' and cfg.get(k) else cfg.get(k)) for k in cfg}
            return jsonify({'success': True, 'config': safe})
        payload = request.get_json(force=True) or {}
        ok = set_email_config(payload)
        return jsonify({'success': ok})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

@app.route('/api/test-email', methods=['POST'])
def test_email():
    try:
        payload = request.get_json(force=True) or {}
        test_to = payload.get('to')
        cfg = get_email_config()
        to_list = [test_to] if test_to else [email.strip() for email in str(cfg.get('TO_EMAILS','')).split(',') if email.strip()]
        if not to_list:
            return jsonify({'success': False, 'error': 'No recipients provided'}), 400
        # Temporarily override recipients only for this test call
        os.environ['TO_EMAILS'] = ','.join(to_list)
        ok = send_violation_alert(
            'Test Email',
            None,
            time.strftime('%Y-%m-%d %H:%M:%S'),
            location=cfg.get('FROM_EMAIL')
        )
        return jsonify({'success': ok})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@app.route('/api/violations')
def get_violations_api():
    """Get violations list"""
    try:
        violations = get_violations()
        return jsonify({'violations': violations})
    except Exception as e:
        # Be resilient: return empty list with error message so UI can still render
        return jsonify({'violations': [], 'error': str(e)}), 200

@app.route('/api/stats')
def get_stats():
    """Get violation statistics"""
    try:
        stats = get_violation_stats()
        return jsonify(stats)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/recent-violations')
def get_recent_violations():
    """Get recent violations for real-time display"""
    try:
        if violation_detector:
            violations = violation_detector.get_recent_violations()
            return jsonify({'violations': violations})
        return jsonify({'violations': []})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/send-alerts', methods=['POST'])
def send_alerts():
    """Send email alerts for violations filtered by type(s).
    Body: { "types": ["signal_jumping", "lane_cutting" ] } or { "type": "no_helmet" }
    Returns: { success, attempted, sent }
    """
    try:
        payload = request.get_json(force=True) or {}
        ids = payload.get('ids') or []
        types = payload.get('types')
        if not types:
            single = payload.get('type')
            types = [single] if single else []

        # Decide source: IDs have priority, else Types
        if ids:
            violations = get_violations_by_ids(ids)
        else:
            if not types:
                return jsonify({ 'success': False, 'error': 'No violation selector provided.' }), 400
            violations = get_violations_by_types(types)
        attempted = len(violations)
        sent_ids = []

        for v in violations:
            # Database row keys: violation_type, image_path, timestamp, location
            ok = send_violation_alert(
                v.get('violation_type', ''),
                v.get('image_path'),
                v.get('timestamp', ''),
                v.get('location')
            )
            if ok:
                sent_ids.append(v.get('id'))

        # Update status for successfully sent alerts
        if sent_ids:
            update_violation_status_by_ids(sent_ids, 'sent')

        return jsonify({ 'success': True, 'attempted': attempted, 'sent': len(sent_ids) })
    except Exception as e:
        return jsonify({ 'success': False, 'error': str(e) }), 500

@app.route('/api/vehicle-tracks')
def get_vehicle_tracks():
    """Get current vehicle tracking data"""
    try:
        if violation_detector:
            tracks = violation_detector.get_vehicle_tracks()
            return jsonify({'tracks': tracks})
        return jsonify({'tracks': {}})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/signal-crossings')
def get_signal_crossings():
    """Get recent green/red signal crossing snapshots"""
    try:
        if violation_detector:
            crossings = violation_detector.get_signal_crossings()
            return jsonify({'crossings': crossings})
        return jsonify({'crossings': {'green': [], 'red': []}})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    initialize_system()
    app.run(debug=True, host='0.0.0.0', port=5000)