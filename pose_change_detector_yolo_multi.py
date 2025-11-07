"""
Real-time Pose Change Detection using YOLO - Multi-Person Version (FIXED)
Detects changes in human poses per person compared to base poses.
Uses YOLOv8/YOLOv11 pose estimation models with person tracking.
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from typing import Optional, Dict, Tuple, List
import json
from datetime import datetime
from collections import deque, defaultdict
from ultralytics import YOLO


class PersonPoseTracker:
    """Tracks pose changes for a single person."""
    
    def __init__(self, person_id: int, threshold: float = 0.07, smoothing_window: int = 2):
        """
        Initialize tracker for a single person.
        
        Args:
            person_id: Unique identifier for the person
            threshold: Change detection threshold
            smoothing_window: Window for smoothing
        """
        self.person_id = person_id
        self.threshold = threshold
        self.smoothing_window = smoothing_window
        
        self.base_keypoints: Optional[np.ndarray] = None
        self.current_keypoints: Optional[np.ndarray] = None
        self.pose_history: deque = deque(maxlen=smoothing_window)
        self.is_initialized = False
        
        self.change_magnitude = 0.0
        self.change_detected = False
        self.last_seen_frame = 0
        self.frames_tracked = 0  # Independent frame counter for this person
    
    def initialize_base_pose(self, keypoints: np.ndarray, global_frame: int):
        """Initialize base pose for this person."""
        self.base_keypoints = keypoints.copy()
        self.is_initialized = True
        self.frames_tracked = 0
        self.last_seen_frame = global_frame
    
    def update(self, keypoints: np.ndarray, global_frame: int) -> Dict:
        """
        Update pose for this person and detect changes.
        
        Args:
            keypoints: Current keypoints (N x 3: x, y, confidence)
            global_frame: Global frame number from detector
            
        Returns:
            Detection result dictionary
        """
        self.frames_tracked += 1
        self.last_seen_frame = global_frame
        self.current_keypoints = keypoints.copy()
        
        result = {
            'person_id': self.person_id,
            'frame': global_frame,
            'frames_tracked': self.frames_tracked,
            'change_detected': False,
            'change_magnitude': 0.0,
            'timestamp': datetime.now().isoformat(),
        }
        
        if not self.is_initialized:
            self.initialize_base_pose(keypoints, global_frame)
            result['initialized'] = True
            return result
        
        # Calculate change
        distance = self._calculate_distance(self.base_keypoints, keypoints)
        self.pose_history.append(distance)
        
        # Smooth
        if len(self.pose_history) > 0:
            self.change_magnitude = np.mean(list(self.pose_history))
        else:
            self.change_magnitude = distance
        
        # Detect
        self.change_detected = self.change_magnitude > self.threshold
        result['change_detected'] = self.change_detected
        result['change_magnitude'] = float(self.change_magnitude)
        
        return result
    
    def reset_base_pose(self, keypoints: np.ndarray, global_frame: int):
        """Reset the base pose (useful when person returns or for recalibration)."""
        self.base_keypoints = keypoints.copy()
        self.pose_history.clear()
        self.frames_tracked = 0
        self.last_seen_frame = global_frame
    
    def _calculate_distance(self, kpts1: np.ndarray, kpts2: np.ndarray) -> float:
        """Calculate pose distance between two keypoint arrays as percentage."""
        min_conf = 0.3
        mask1 = kpts1[:, 2] > min_conf
        mask2 = kpts2[:, 2] > min_conf
        mask = mask1 & mask2
        
        if not np.any(mask):
            return 1.0
        
        coords1 = kpts1[mask, :2]
        coords2 = kpts2[mask, :2]
        
        distances = np.linalg.norm(coords1 - coords2, axis=1)
        mean_distance = np.mean(distances)
        
        # Normalize by image size and convert to percentage
        normalized_distance = np.clip(mean_distance / 640.0, 0, 1)
        return normalized_distance


class MultiPersonYOLOPoseChangeDetector:
    """Real-time pose change detector for multiple persons using YOLO."""
    
    def __init__(
        self,
        model_name: str = "yolo11n-pose.pt",
        threshold: float = 0.07,
        smoothing_window: int = 2,
        save_dir: Optional[str] = None,
        conf_threshold: float = 0.5,
        person_timeout: int = 30,
        match_distance_threshold: float = 150.0,
    ):
        """
        Initialize multi-person detector.
        
        Args:
            model_name: YOLO model to use
            threshold: Pose change detection threshold
            smoothing_window: Window size for smoothing
            save_dir: Directory to save outputs
            conf_threshold: Confidence threshold for keypoints
            person_timeout: Frames to wait before removing person (no detection)
            match_distance_threshold: Max distance for person matching (pixels)
        """
        self.model_name = model_name
        self.threshold = threshold
        self.smoothing_window = smoothing_window
        self.save_dir = Path(save_dir) if save_dir else Path('./pose_detection_yolo_multi')
        self.save_dir.mkdir(exist_ok=True)
        self.conf_threshold = conf_threshold
        self.person_timeout = person_timeout
        self.match_distance_threshold = match_distance_threshold
        
        # Load YOLO model
        print(f"Loading YOLO model: {model_name}")
        self.model = YOLO(model_name)
        self.model.to('cuda' if torch_available() else 'cpu')
        # self.model.to('cpu')
        # Person tracking
        self.person_trackers: Dict[int, PersonPoseTracker] = {}
        self.next_person_id = 0
        self.frame_count = 0
        
        # FPS tracking
        self.frame_times = deque(maxlen=30)
        self.last_time = None
        
        # YOLO keypoint names
        self.keypoint_names = [
            'nose', 'left_eye', 'right_eye', 'left_ear', 'right_ear',
            'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
            'left_wrist', 'right_wrist', 'left_hip', 'right_hip',
            'left_knee', 'right_knee', 'left_ankle', 'right_ankle'
        ]
    
    def extract_all_persons_keypoints(self, frame: np.ndarray) -> List[np.ndarray]:
        """
        Extract keypoints for all detected persons.
        
        Args:
            frame: Input video frame
            
        Returns:
            List of keypoint arrays (one per person)
        """
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        
        if len(results) == 0 or results[0].keypoints is None:
            return []
        
        keypoints = results[0].keypoints
        
        if keypoints.xy is None or len(keypoints.xy) == 0:
            return []
        
        all_keypoints = []
        
        # Extract for each detected person
        for person_idx in range(len(keypoints.xy)):
            kpts = keypoints.xy[person_idx]
            conf = keypoints.conf[person_idx] if keypoints.conf is not None else np.ones(len(kpts))
            
            # Move tensors to CPU
            if hasattr(kpts, 'cpu'):
                kpts = kpts.cpu().numpy()
            else:
                kpts = np.array(kpts)
            
            if hasattr(conf, 'cpu'):
                conf = conf.cpu().numpy()
            else:
                conf = np.array(conf)
            
            kpts_array = np.column_stack([kpts, conf])
            all_keypoints.append(kpts_array)
        
        return all_keypoints
    
    def _get_center_of_mass(self, keypoints: np.ndarray) -> np.ndarray:
        """Calculate center of mass from keypoints for better matching."""
        min_conf = 0.3
        mask = keypoints[:, 2] > min_conf
        
        if not np.any(mask):
            # Fallback to nose position
            return keypoints[0, :2]
        
        valid_points = keypoints[mask, :2]
        return np.mean(valid_points, axis=0)
    
    def match_persons(self, current_keypoints: List[np.ndarray]) -> Dict[int, np.ndarray]:
        """
        Match detected persons to tracked persons using Hungarian algorithm approach.
        
        Args:
            current_keypoints: List of detected keypoints
            
        Returns:
            Mapping of person_id to keypoints
        """
        if not current_keypoints:
            return {}
        
        if not self.person_trackers:
            # No existing trackers, create new ones for all detections
            matched = {}
            for kpts in current_keypoints:
                new_id = self.next_person_id
                self.next_person_id += 1
                self.person_trackers[new_id] = PersonPoseTracker(
                    new_id, self.threshold, self.smoothing_window
                )
                matched[new_id] = kpts
            return matched
        
        # Build cost matrix based on center of mass distances
        tracker_ids = list(self.person_trackers.keys())
        n_trackers = len(tracker_ids)
        n_detections = len(current_keypoints)
        
        cost_matrix = np.full((n_trackers, n_detections), 1e6)
        
        for i, person_id in enumerate(tracker_ids):
            tracker = self.person_trackers[person_id]
            if tracker.current_keypoints is None:
                continue
            
            tracker_center = self._get_center_of_mass(tracker.current_keypoints)
            
            for j, kpts in enumerate(current_keypoints):
                detection_center = self._get_center_of_mass(kpts)
                distance = np.linalg.norm(tracker_center - detection_center)
                cost_matrix[i, j] = distance
        
        # Simple greedy matching (can be replaced with Hungarian algorithm for better results)
        matched = {}
        used_detections = set()
        used_trackers = set()
        
        # Match in order of smallest distance
        while True:
            min_cost = np.min(cost_matrix)
            
            if min_cost > self.match_distance_threshold:
                break
            
            i, j = np.unravel_index(np.argmin(cost_matrix), cost_matrix.shape)
            
            if i in used_trackers or j in used_detections:
                cost_matrix[i, j] = 1e6
                continue
            
            person_id = tracker_ids[i]
            matched[person_id] = current_keypoints[j]
            used_trackers.add(i)
            used_detections.add(j)
            cost_matrix[i, :] = 1e6
            cost_matrix[:, j] = 1e6
        
        # Create new trackers for unmatched detections
        for j, kpts in enumerate(current_keypoints):
            if j not in used_detections:
                new_id = self.next_person_id
                self.next_person_id += 1
                self.person_trackers[new_id] = PersonPoseTracker(
                    new_id, self.threshold, self.smoothing_window
                )
                matched[new_id] = kpts
        
        return matched
    
    def detect_pose_changes(self, frame: np.ndarray) -> Dict:
        """
        Detect pose changes for all persons in frame.
        
        Args:
            frame: Input video frame
            
        Returns:
            Detection results for all persons
        """
        self.frame_count += 1
        
        # Extract keypoints for all persons
        all_keypoints = self.extract_all_persons_keypoints(frame)
        
        # Match persons
        matched = self.match_persons(all_keypoints)
        
        # Update trackers and collect results
        detections = {
            'frame': self.frame_count,
            'timestamp': datetime.now().isoformat(),
            'persons': {},
            'total_persons': len(matched),
            'persons_with_change': 0,
        }
        
        for person_id, keypoints in matched.items():
            result = self.person_trackers[person_id].update(keypoints, self.frame_count)
            detections['persons'][person_id] = result
            
            if result.get('change_detected'):
                detections['persons_with_change'] += 1
        
        # Remove persons not seen for a while
        to_remove = [
            pid for pid, tracker in self.person_trackers.items()
            if self.frame_count - tracker.last_seen_frame > self.person_timeout
        ]
        
        for pid in to_remove:
            del self.person_trackers[pid]
        
        return detections
    
    def visualize_poses(self, frame: np.ndarray) -> np.ndarray:
        """
        Draw poses with person IDs and change status.
        
        Args:
            frame: Input frame
            
        Returns:
            Annotated frame
        """
        # Run YOLO detection
        results = self.model(frame, verbose=False, conf=self.conf_threshold)
        
        # Start with original frame
        annotated = frame.copy()
        h, w = annotated.shape[:2]
        
        if len(results) == 0:
            return annotated
        
        result = results[0]
        
        # Build mapping from detection to tracker
        detection_to_tracker = {}
        
        if result.boxes is not None and result.keypoints is not None:
            xyxy = result.boxes.xyxy.cpu().numpy()
            
            for det_idx, box in enumerate(xyxy):
                if det_idx >= len(result.keypoints.xy):
                    continue
                
                kpts = result.keypoints.xy[det_idx].cpu().numpy()
                conf = result.keypoints.conf[det_idx].cpu().numpy() if result.keypoints.conf is not None else np.ones(len(kpts))
                
                # Find best matching tracker
                detection_center = self._get_center_of_mass(np.column_stack([kpts, conf]))
                
                best_tracker = None
                min_dist = float('inf')
                
                for pid, tracker in self.person_trackers.items():
                    if tracker.current_keypoints is None:
                        continue
                    
                    tracker_center = self._get_center_of_mass(tracker.current_keypoints)
                    dist = np.linalg.norm(tracker_center - detection_center)
                    
                    if dist < min_dist and dist < self.match_distance_threshold:
                        min_dist = dist
                        best_tracker = tracker
                
                if best_tracker is not None:
                    x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
                    detection_to_tracker[det_idx] = (best_tracker, kpts, conf, (x1, y1, x2, y2))
        
        # Draw skeleton with color-coded lines and landmarks
        for det_idx, (tracker, kpts, conf, box_coords) in detection_to_tracker.items():
            # Determine color based on change status
            color = (0, 0, 255) if tracker.change_detected else (0, 255, 0)  # Red or Green
            
            # Define COCO keypoint connections
            connections = [
                (0, 1), (0, 2), (1, 3), (2, 4),  # head
                (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),  # arms
                (5, 11), (6, 12), (11, 12),  # torso
                (11, 13), (13, 15), (12, 14), (14, 16)  # legs
            ]
            
            # Draw connections
            for pt1, pt2 in connections:
                if conf[pt1] > 0.3 and conf[pt2] > 0.3:
                    x1_line, y1_line = int(kpts[pt1, 0]), int(kpts[pt1, 1])
                    x2_line, y2_line = int(kpts[pt2, 0]), int(kpts[pt2, 1])
                    cv2.line(annotated, (x1_line, y1_line), (x2_line, y2_line), color, 2)
            
            # Draw keypoints
            for i, (x, y) in enumerate(kpts):
                if conf[i] > 0.3:
                    cv2.circle(annotated, (int(x), int(y)), 4, color, -1)
        
        # Draw bounding boxes with labels
        for det_idx, (tracker, kpts, conf, box_coords) in detection_to_tracker.items():
            x1, y1, x2, y2 = box_coords
            color = (0, 0, 255) if tracker.change_detected else (0, 255, 0)
            
            # Draw bounding box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            
            # Convert change magnitude to percentage
            change_percentage = tracker.change_magnitude * 100
            
            # Prepare text labels
            person_label = f"Person {tracker.person_id}"
            change_label = f"Change: {change_percentage:.1f}%"
            status_label = "CHANGE!" if tracker.change_detected else "Normal"
            frames_label = f"Tracked: {tracker.frames_tracked} frames"
            
            # Draw semi-transparent background for text
            label_h = 90
            overlay = annotated.copy()
            cv2.rectangle(
                overlay,
                (x1, y1 - label_h),
                (x1 + 250, y1),
                color,
                -1
            )
            cv2.addWeighted(overlay, 0.6, annotated, 0.4, 0, annotated)
            
            # Draw text
            cv2.putText(annotated, person_label, (x1 + 5, y1 - 65),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
            cv2.putText(annotated, change_label, (x1 + 5, y1 - 42),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            cv2.putText(annotated, status_label, (x1 + 5, y1 - 22),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            cv2.putText(annotated, frames_label, (x1 + 5, y1 - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        return annotated
    
    def get_fps(self) -> float:
        """Calculate current FPS from frame times."""
        if len(self.frame_times) < 2:
            return 0.0
        time_diffs = np.diff(list(self.frame_times))
        if np.sum(time_diffs) == 0:
            return 0.0
        return len(self.frame_times) / np.sum(time_diffs)
    
    def run_realtime(
        self,
        camera_id: int = 0,
        max_frames: Optional[int] = None,
        display: bool = True,
    ) -> Dict:
        """
        Run real-time detection on camera feed.
        
        Args:
            camera_id: Camera device ID
            max_frames: Maximum frames to process
            display: Whether to display output
            
        Returns:
            Summary statistics
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")
        
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        
        print(f"Camera opened: {width}x{height} @ {fps} FPS")
        
        # Video writer
        output_video_path = self.save_dir / 'pose_detection_multi.mp4'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        out = cv2.VideoWriter(str(output_video_path), fourcc, fps, (width, height))
        
        stats = {
            'total_frames': 0,
            'frames_with_detections': 0,
            'unique_persons': set(),
            'max_persons_in_frame': 0,
            'change_events': 0,
            'detections': [],
        }
        
        import time
        self.last_time = time.time()
        base_reset_frame = None  # Track when base was last reset
        
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                
                # Track frame time for FPS calculation
                current_time = time.time()
                self.frame_times.append(current_time)
                current_fps = self.get_fps()
                
                # Detect changes
                detection = self.detect_pose_changes(frame)
                stats['total_frames'] += 1
                
                if detection['total_persons'] > 0:
                    stats['frames_with_detections'] += 1
                    stats['max_persons_in_frame'] = max(
                        stats['max_persons_in_frame'],
                        detection['total_persons']
                    )
                
                stats['unique_persons'].update(detection['persons'].keys())
                stats['change_events'] += detection['persons_with_change']
                stats['detections'].append(detection)
                
                # Visualize
                vis_frame = self.visualize_poses(frame)
                
                # Add FPS and Persons info
                cv2.putText(
                    vis_frame,
                    f"FPS: {current_fps:.1f}",
                    (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
                cv2.putText(
                    vis_frame,
                    f"Persons: {detection['total_persons']}",
                    (10, 70),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (0, 255, 0),
                    2
                )
                
                # Add reset status info if recently reset
                if base_reset_frame is not None and (self.frame_count - base_reset_frame) < 30:
                    cv2.putText(
                        vis_frame,
                        "BASE IMAGE SET!",
                        (10, 110),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (0, 255, 255),
                        2
                    )
                
                # Write
                out.write(vis_frame)
                
                # Display
                if display:
                    cv2.imshow('Multi-Person Pose Detection', vis_frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                    elif key == ord('r'):
                        # Reset all base poses to current frame
                        reset_count = 0
                        for tracker in self.person_trackers.values():
                            if tracker.current_keypoints is not None:
                                tracker.reset_base_pose(tracker.current_keypoints, self.frame_count)
                                reset_count += 1
                        base_reset_frame = self.frame_count
                        print(f"✓ Base image set! Reset {reset_count} person(s)")
                
                if max_frames and stats['total_frames'] >= max_frames:
                    break
                
                # Print
                print(f"Frame {self.frame_count}: "
                      f"Persons={detection['total_persons']}, "
                      f"Changes={detection['persons_with_change']}, "
                      f"FPS={current_fps:.1f}")
        
        finally:
            cap.release()
            out.release()
            if display:
                cv2.destroyAllWindows()
        
        # Save results
        self._save_results(stats)
        
        stats['unique_persons'] = len(stats['unique_persons'])
        return stats
    
    def _save_results(self, stats: Dict):
        """Save results to JSON."""
        results_path = self.save_dir / 'detection_results_multi.json'
        
        results = {
            'model': self.model_name,
            'total_frames': stats['total_frames'],
            'frames_with_detections': stats['frames_with_detections'],
            'unique_persons': len(stats['unique_persons']),
            'max_persons_in_frame': stats['max_persons_in_frame'],
            'total_change_events': stats['change_events'],
            'summary': f"Tracked {len(stats['unique_persons'])} unique persons "
                      f"with {stats['change_events']} pose change events"
        }
        
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\n✓ Results saved to {results_path}")


def torch_available() -> bool:
    """Check if CUDA is available."""
    try:
        import torch
        return torch.cuda.is_available()
    except:
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Multi-Person Real-Time Pose Change Detection using YOLO'
    )
    parser.add_argument(
        '--model',
        type=str,
        default='yolo11l-pose.pt',
        help='YOLO model to use',
    )
    parser.add_argument(
        '--camera-id',
        type=int,
        default=0,
        help='Camera device ID (default: 0)'
    )
    parser.add_argument(
        '--max-frames',
        type=int,
        default=None,
        help='Maximum frames to process'
    )
    parser.add_argument(
        '--threshold',
        type=float,
        default=0.07,
        help='Pose change detection threshold (default: 0.07)'
    )
    parser.add_argument(
        '--save-dir',
        type=str,
        default='./pose_detection_yolo_multi',
        help='Directory to save outputs'
    )
    parser.add_argument(
        '--no-display',
        action='store_true',
        help='Do not display video'
    )
    parser.add_argument(
        '--conf',
        type=float,
        default=0.5,
        help='Confidence threshold for keypoints'
    )
    parser.add_argument(
        '--match-distance',
        type=float,
        default=150.0,
        help='Maximum distance for person matching (pixels)'
    )
    
    args = parser.parse_args()
    
    # Create detector
    detector = MultiPersonYOLOPoseChangeDetector(
        model_name=args.model,
        threshold=args.threshold,
        save_dir=args.save_dir,
        conf_threshold=args.conf,
        match_distance_threshold=args.match_distance,
    )
    
    # Run
    try:
        stats = detector.run_realtime(
            camera_id=args.camera_id,
            max_frames=args.max_frames,
            display=not args.no_display,
        )
        
        print("\n" + "="*60)
        print("MULTI-PERSON POSE DETECTION SUMMARY")
        print("="*60)
        print(f"Model: {args.model}")
        print(f"Total frames: {stats['total_frames']}")
        print(f"Frames with people: {stats['frames_with_detections']}")
        print(f"Unique persons tracked: {stats['unique_persons']}")
        print(f"Max persons in frame: {stats['max_persons_in_frame']}")
        print(f"Total pose change events: {stats['change_events']}")
        print("="*60)
        print("\nControls (during playback):")
        print("  'q' - Quit")
        print("  'r' - Set current frame as new base image")
        print("        (All detected persons' poses will be reset)")
        print("        (Can be pressed multiple times)")
        print("="*60)
        
    except KeyboardInterrupt:
        print("\n✓ Detection stopped")
    except Exception as e:
        print(f"\n✗ Error: {e}")
        raise


if __name__ == '__main__':
    main()