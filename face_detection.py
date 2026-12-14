"""
Face Detection Module
=====================
Handles face detection and landmark extraction using MediaPipe Face Mesh.
Provides 468 facial landmarks for precise face manipulation.
"""

import cv2
import numpy as np
import mediapipe as mp
from typing import Optional, List, Tuple, NamedTuple
from dataclasses import dataclass


@dataclass
class FaceLandmarks:
    """
    Container for facial landmark data.
    
    Attributes:
        landmarks: List of (x, y, z) coordinates for 468 landmarks
        bbox: Bounding box (x, y, width, height) of the face
        confidence: Detection confidence score
    """
    landmarks: np.ndarray  # Shape: (468, 3) - x, y, z coordinates
    bbox: Tuple[int, int, int, int]  # x, y, width, height
    confidence: float
    
    @property
    def landmarks_2d(self) -> np.ndarray:
        """Get only x, y coordinates."""
        return self.landmarks[:, :2]


class FaceDetector:
    """
    Face detection and landmark extraction using MediaPipe Face Mesh.
    
    Features:
    - 468 facial landmark detection
    - High accuracy and real-time performance
    - Face region extraction
    - Landmark visualization
    """
    
    # Key landmark indices for various face regions
    # These indices are based on MediaPipe Face Mesh topology
    
    # Face oval/contour
    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    
    # Jawline (subset of face oval for jaw manipulation)
    JAWLINE = [
        234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
        377, 400, 378, 379, 365, 397, 288, 361, 323, 454
    ]
    
    # Left cheek region
    LEFT_CHEEK = [36, 47, 50, 101, 118, 117, 116, 123, 147, 213, 192, 214]
    
    # Right cheek region  
    RIGHT_CHEEK = [266, 280, 329, 348, 347, 346, 352, 376, 433, 416, 434]
    
    # Chin
    CHIN = [152, 175, 199, 200, 18, 17, 16, 15, 14, 13, 321, 405, 314]
    
    # Forehead (upper face)
    FOREHEAD = [10, 67, 109, 108, 69, 104, 68, 71, 70, 46, 225, 224, 223, 222, 221, 
                189, 193, 168, 417, 441, 442, 443, 444, 445, 276, 301, 298, 333, 338]
    
    # Eyes
    LEFT_EYE = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
    RIGHT_EYE = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
    
    # Eyebrows
    LEFT_EYEBROW = [70, 63, 105, 66, 107, 55, 65, 52, 53, 46]
    RIGHT_EYEBROW = [300, 293, 334, 296, 336, 285, 295, 282, 283, 276]
    
    # Nose
    NOSE = [1, 2, 98, 327, 168, 6, 197, 195, 5, 4, 19, 94, 2]
    NOSE_TIP = 1
    NOSE_BRIDGE = [168, 6, 197, 195, 5]
    
    # Lips
    LIPS_OUTER = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
    LIPS_INNER = [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191]
    
    def __init__(
        self,
        max_faces: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        refine_landmarks: bool = True
    ):
        """
        Initialize face detector.
        
        Args:
            max_faces: Maximum number of faces to detect
            min_detection_confidence: Minimum confidence for face detection
            min_tracking_confidence: Minimum confidence for landmark tracking
            refine_landmarks: Whether to refine landmarks around eyes and lips
        """
        self.max_faces = max_faces
        
        # Initialize MediaPipe Face Mesh
        self.mp_face_mesh = mp.solutions.face_mesh
        self.mp_drawing = mp.solutions.drawing_utils
        self.mp_drawing_styles = mp.solutions.drawing_styles
        
        self.face_mesh = self.mp_face_mesh.FaceMesh(
            max_num_faces=max_faces,
            refine_landmarks=refine_landmarks,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence
        )
        
        # Drawing specs for visualization
        self.landmark_drawing_spec = self.mp_drawing.DrawingSpec(
            color=(0, 255, 0), thickness=1, circle_radius=1
        )
        self.connection_drawing_spec = self.mp_drawing.DrawingSpec(
            color=(0, 200, 0), thickness=1
        )
        
        # Adaptive temporal landmark smoothing state
        self._smoothed_landmarks: Optional[np.ndarray] = None
    
    def detect(self, frame: np.ndarray) -> List[FaceLandmarks]:
        """
        Detect faces and extract landmarks from a frame.
        
        Args:
            frame: BGR image from camera
            
        Returns:
            List of FaceLandmarks objects for each detected face
        """
        if frame is None or frame.size == 0:
            return []

        h, w = frame.shape[:2]
        # Downscale large frames for ~3x faster MediaPipe inference
        if w > 640:
            scale = 640.0 / w
            small = cv2.resize(frame, (640, max(1, int(h * scale))), interpolation=cv2.INTER_LINEAR)
        else:
            small = frame

        rgb_frame = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        rgb_frame.flags.writeable = False

        try:
            results = self.face_mesh.process(rgb_frame)
        except Exception:
            return []
        
        faces = []
        
        if results.multi_face_landmarks:
            
            for idx, face_landmarks in enumerate(results.multi_face_landmarks):
                # Extract landmark coordinates
                landmarks = np.array([
                    [lm.x * w, lm.y * h, lm.z * w]
                    for lm in face_landmarks.landmark
                ])
                
                # Apply adaptive velocity-aware smoothing to primary face
                if idx == 0:
                    landmarks = self._smooth_landmarks(landmarks)
                
                # Calculate bounding box from landmarks
                x_coords = landmarks[:, 0]
                y_coords = landmarks[:, 1]
                
                x_min = int(np.min(x_coords))
                y_min = int(np.min(y_coords))
                x_max = int(np.max(x_coords))
                y_max = int(np.max(y_coords))
                
                # Add padding
                padding = 20
                x_min = max(0, x_min - padding)
                y_min = max(0, y_min - padding)
                x_max = min(w, x_max + padding)
                y_max = min(h, y_max + padding)
                
                bbox = (x_min, y_min, x_max - x_min, y_max - y_min)
                
                faces.append(FaceLandmarks(
                    landmarks=landmarks,
                    bbox=bbox,
                    confidence=1.0  # MediaPipe doesn't provide per-face confidence
                ))
        
        else:
            self._smoothed_landmarks = None
        
        return faces
    
    def _smooth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """Apply adaptive velocity-aware smoothing to reduce jitter without lag."""
        if (
            self._smoothed_landmarks is None
            or self._smoothed_landmarks.shape != landmarks.shape
        ):
            self._smoothed_landmarks = landmarks.copy()
            return landmarks

        face_w = max(1.0, float(np.linalg.norm(landmarks[454, :2] - landmarks[234, :2])))
        mean_delta = float(np.mean(np.linalg.norm(landmarks[:, :2] - self._smoothed_landmarks[:, :2], axis=1)))
        # Normalize motion by face width: 0.002 = still, 0.03+ = fast movement
        norm_motion = mean_delta / face_w
        alpha = float(np.clip(0.30 + (norm_motion - 0.002) * 20.0, 0.30, 0.90))

        self._smoothed_landmarks = alpha * landmarks + (1.0 - alpha) * self._smoothed_landmarks
        return self._smoothed_landmarks.copy()
    
    def get_landmark_points(
        self, 
        face: FaceLandmarks, 
        indices: List[int]
    ) -> np.ndarray:
        """
        Get specific landmark points by indices.
        
        Args:
            face: FaceLandmarks object
            indices: List of landmark indices to extract
            
        Returns:
            Array of (x, y) coordinates for specified landmarks
        """
        return face.landmarks_2d[indices]
    
    def get_face_center(self, face: FaceLandmarks) -> Tuple[float, float]:
        """
        Get the center point of the face.
        
        Args:
            face: FaceLandmarks object
            
        Returns:
            (x, y) coordinates of face center
        """
        nose_tip = face.landmarks_2d[self.NOSE_TIP]
        return (nose_tip[0], nose_tip[1])
    
    def get_face_width(self, face: FaceLandmarks) -> float:
        """
        Calculate the width of the face.
        
        Args:
            face: FaceLandmarks object
            
        Returns:
            Face width in pixels
        """
        # Use temples (sides of face) for width calculation
        left_temple = face.landmarks_2d[234]
        right_temple = face.landmarks_2d[454]
        return np.linalg.norm(right_temple - left_temple)
    
    def get_face_height(self, face: FaceLandmarks) -> float:
        """
        Calculate the height of the face.
        
        Args:
            face: FaceLandmarks object
            
        Returns:
            Face height in pixels
        """
        forehead = face.landmarks_2d[10]
        chin = face.landmarks_2d[152]
        return np.linalg.norm(chin - forehead)
    
    def get_face_rotation(self, face: FaceLandmarks) -> Tuple[float, float, float]:
        """
        Estimate face rotation (roll, pitch, yaw).
        
        Args:
            face: FaceLandmarks object
            
        Returns:
            Tuple of (roll, pitch, yaw) angles in degrees
        """
        # Use key landmarks for rotation estimation
        nose = face.landmarks[self.NOSE_TIP]
        left_eye = face.landmarks[33]  # Left eye inner corner
        right_eye = face.landmarks[263]  # Right eye inner corner
        
        # Roll (head tilt) - based on eye positions
        dx = right_eye[0] - left_eye[0]
        dy = right_eye[1] - left_eye[1]
        roll = np.degrees(np.arctan2(dy, dx))
        
        # Yaw (head turn) - based on nose position relative to eyes
        eye_center_x = (left_eye[0] + right_eye[0]) / 2
        yaw = (nose[0] - eye_center_x) / self.get_face_width(face) * 90
        
        # Pitch (head nod) - estimated from z-coordinate
        pitch = nose[2] * 50  # Simplified estimation
        
        return (roll, pitch, yaw)
    
    def draw_landmarks(
        self, 
        frame: np.ndarray, 
        face: FaceLandmarks,
        draw_mesh: bool = True,
        draw_contours: bool = True,
        draw_points: bool = False
    ) -> np.ndarray:
        """
        Draw facial landmarks on the frame.
        
        Args:
            frame: Input frame to draw on
            face: FaceLandmarks object
            draw_mesh: Whether to draw the full face mesh
            draw_contours: Whether to draw face contours
            draw_points: Whether to draw individual landmark points
            
        Returns:
            Frame with landmarks drawn
        """
        output = frame.copy()
        h, w = frame.shape[:2]
        
        if draw_points:
            # Draw individual landmark points
            for i, (x, y, z) in enumerate(face.landmarks):
                cv2.circle(output, (int(x), int(y)), 1, (0, 255, 0), -1)
        
        if draw_contours:
            # Draw face oval
            points = face.landmarks_2d[self.FACE_OVAL].astype(np.int32)
            cv2.polylines(output, [points], True, (0, 255, 255), 1)
            
            # Draw eyes
            for eye_indices in [self.LEFT_EYE, self.RIGHT_EYE]:
                points = face.landmarks_2d[eye_indices].astype(np.int32)
                cv2.polylines(output, [points], True, (255, 0, 0), 1)
            
            # Draw lips
            points = face.landmarks_2d[self.LIPS_OUTER].astype(np.int32)
            cv2.polylines(output, [points], True, (0, 0, 255), 1)
            
            # Draw nose
            points = face.landmarks_2d[self.NOSE].astype(np.int32)
            cv2.polylines(output, [points], False, (255, 255, 0), 1)
        
        return output
    
    def draw_debug_info(
        self, 
        frame: np.ndarray, 
        face: FaceLandmarks
    ) -> np.ndarray:
        """
        Draw debug information on the frame.
        
        Args:
            frame: Input frame
            face: FaceLandmarks object
            
        Returns:
            Frame with debug info
        """
        output = frame.copy()
        
        # Draw bounding box
        x, y, w, h = face.bbox
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Draw face center
        center = self.get_face_center(face)
        cv2.circle(output, (int(center[0]), int(center[1])), 5, (0, 0, 255), -1)
        
        # Display face metrics
        face_width = self.get_face_width(face)
        face_height = self.get_face_height(face)
        roll, pitch, yaw = self.get_face_rotation(face)
        
        info_texts = [
            f"Width: {face_width:.0f}px",
            f"Height: {face_height:.0f}px",
            f"Roll: {roll:.1f}°",
            f"Yaw: {yaw:.1f}°"
        ]
        
        for i, text in enumerate(info_texts):
            cv2.putText(
                output, text, (x, y - 10 - i * 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
            )
        
        return output
    
    def close(self):
        """Release MediaPipe resources."""
        self.face_mesh.close()
    
    def __enter__(self):
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()


# Additional landmark groups for advanced manipulation
class LandmarkGroups:
    """
    Predefined groups of landmarks for various face manipulations.
    """
    
    # Face regions for warping
    WARP_REGIONS = {
        'left_cheek': [36, 47, 50, 101, 118, 117, 116, 123, 147, 187, 207, 206, 205, 36],
        'right_cheek': [266, 280, 329, 348, 347, 346, 352, 376, 411, 427, 426, 425, 266],
        'left_jaw': [172, 136, 150, 149, 176, 148, 152],
        'right_jaw': [397, 365, 379, 378, 400, 377, 152],
        'chin': [152, 377, 400, 378, 379, 365, 397, 288, 361, 323, 454, 356, 389, 
                 251, 284, 332, 297, 338, 10, 109, 67, 103, 54, 21, 162, 127, 234, 
                 93, 132, 58, 172, 136, 150, 149, 176, 148],
    }
    
    # Key points for face slimming/widening
    SLIM_WIDEN_POINTS = {
        'left_jaw_outer': [234, 93, 132, 58, 172, 136, 150, 149],
        'right_jaw_outer': [454, 323, 361, 288, 397, 365, 379, 378],
        'left_cheek_outer': [234, 127, 162, 21, 54, 103, 67, 109],
        'right_cheek_outer': [454, 356, 389, 251, 284, 332, 297, 338],
    }
    
    # Points for chin adjustment
    CHIN_POINTS = [152, 175, 199, 200, 18, 17, 16, 15, 14, 13, 312, 311, 310, 
                   415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95, 78, 191, 
                   80, 81, 82, 13]


if __name__ == "__main__":
    # Test face detection module
    print("Testing face detection module...")
    
    import cv2
    
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        faces = detector.detect(frame)
        
        for face in faces:
            # Draw landmarks and debug info
            frame = detector.draw_landmarks(frame, face, draw_mesh=False, draw_contours=True)
            frame = detector.draw_debug_info(frame, face)
        
        # Display number of faces detected
        cv2.putText(
            frame, f"Faces: {len(faces)}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
        )
        
        cv2.imshow("Face Detection Test", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Face detection test complete")
