"""
Face Warp Module
================
Advanced face shape manipulation using Delaunay triangulation and affine warping.
Implements face slimming, widening, jawline reshaping, and chin adjustment.
"""

import cv2
import numpy as np
from typing import List, Tuple, Optional
from scipy.spatial import Delaunay
from dataclasses import dataclass
from enum import Enum


class WarpMode(Enum):
    """Face warp manipulation modes."""
    NONE = "none"
    SLIM = "slim"
    WIDE = "wide"
    JAWLINE = "jawline"
    CHIN_LONG = "chin_long"
    CHIN_SHORT = "chin_short"
    CHEEKS_IN = "cheeks_in"
    CHEEKS_OUT = "cheeks_out"


@dataclass
class WarpSettings:
    """Settings for face warp manipulation."""
    mode: WarpMode = WarpMode.NONE
    intensity: float = 0.5  # 0.0 to 1.0
    smooth_factor: float = 0.85  # Increased for more stable warping
    blend_factor: float = 0.95  # For seamless blending
    

class FaceWarper:
    """
    Face shape manipulation using geometric warping.
    
    Features:
    - Delaunay triangulation for smooth warping
    - Multiple manipulation modes (slim, wide, jawline, chin)
    - Adjustable intensity
    - Smooth transitions between frames
    - Preserves natural face proportions
    """
    
    # Key landmark indices for manipulation
    # Based on MediaPipe Face Mesh topology
    
    # Face contour landmarks (for overall shape)
    FACE_OVAL = [
        10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
        397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
        172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109
    ]
    
    # Left side landmarks for slimming/widening
    LEFT_SIDE = [234, 93, 132, 58, 172, 136, 150, 149, 176, 148]
    
    # Right side landmarks for slimming/widening
    RIGHT_SIDE = [454, 323, 361, 288, 397, 365, 379, 378, 400, 377]
    
    # Jawline landmarks
    LEFT_JAW = [234, 93, 132, 58, 172, 136]
    RIGHT_JAW = [454, 323, 361, 288, 397, 365]
    
    # Chin landmarks
    CHIN = [152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234,
            377, 400, 378, 379, 365, 397, 288, 361, 323, 454]
    
    # Lower chin only (for extension/compression)
    LOWER_CHIN = [152, 377, 400, 378, 379, 365, 397,
                   148, 176, 149, 150, 136, 172]
    
    # Cheek landmarks
    LEFT_CHEEK = [50, 101, 36, 47, 117, 118, 119, 120, 121, 128, 245]
    RIGHT_CHEEK = [280, 330, 266, 280, 346, 347, 348, 349, 350, 357, 465]
    
    # Nose center (fixed point for reference)
    NOSE_TIP = 1
    
    # Forehead center
    FOREHEAD = 10
    
    def __init__(self):
        """Initialize the face warper."""
        self.settings = WarpSettings()
        
        # For smooth animation
        self.prev_landmarks = None
        self.smoothed_landmarks = None
        
        # Cache for triangulation
        self._cached_triangles = None
        self._cached_points = None
        
    def set_mode(self, mode: WarpMode):
        """Set the warp mode."""
        self.settings.mode = mode
        
    def set_intensity(self, intensity: float):
        """Set warp intensity (0.0 to 1.0)."""
        self.settings.intensity = max(0.0, min(1.0, intensity))
        
    def adjust_intensity(self, delta: float):
        """Adjust intensity by a delta value."""
        self.set_intensity(self.settings.intensity + delta)
        
    def _smooth_landmarks(self, landmarks: np.ndarray) -> np.ndarray:
        """
        Apply temporal smoothing to landmarks for stable manipulation.
        
        Args:
            landmarks: Current frame landmarks
            
        Returns:
            Smoothed landmarks
        """
        if self.smoothed_landmarks is None:
            self.smoothed_landmarks = landmarks.copy()
        else:
            # Exponential moving average for smooth transitions
            alpha = 1.0 - self.settings.smooth_factor
            self.smoothed_landmarks = (
                alpha * landmarks + 
                (1 - alpha) * self.smoothed_landmarks
            )
        return self.smoothed_landmarks
    
    def _get_warped_landmarks(
        self, 
        landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Calculate warped landmark positions based on current mode.
        
        Args:
            landmarks: Original landmarks (468, 2)
            
        Returns:
            Warped landmarks
        """
        warped = landmarks.copy()
        intensity = self.settings.intensity
        mode = self.settings.mode
        
        if mode == WarpMode.NONE:
            return warped
        
        # Get face center (nose tip)
        center = landmarks[self.NOSE_TIP]
        
        # Get face dimensions
        face_width = np.linalg.norm(
            landmarks[234] - landmarks[454]
        )
        face_height = np.linalg.norm(
            landmarks[self.FOREHEAD] - landmarks[152]
        )
        
        if mode == WarpMode.SLIM:
            # Move cheeks and jaw inward toward center with improved precision
            warp_amount = intensity * 0.12 * face_width  # Reduced for more subtle effect
            
            # Primary landmarks for slimming
            for idx in self.LEFT_SIDE:
                direction = center - landmarks[idx]
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                # Gradual effect based on vertical position
                y_factor = 1.0 - abs(landmarks[idx][1] - center[1]) / (face_height * 0.5)
                y_factor = max(0.3, min(1.0, y_factor))
                warped[idx] = landmarks[idx] + direction * warp_amount * y_factor
            
            for idx in self.RIGHT_SIDE:
                direction = center - landmarks[idx]
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                y_factor = 1.0 - abs(landmarks[idx][1] - center[1]) / (face_height * 0.5)
                y_factor = max(0.3, min(1.0, y_factor))
                warped[idx] = landmarks[idx] + direction * warp_amount * y_factor
                
            # Cheek landmarks with reduced effect
            for idx in self.LEFT_CHEEK:
                if idx < len(landmarks):
                    direction = center - landmarks[idx]
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount * 0.4
                    
            for idx in self.RIGHT_CHEEK:
                if idx < len(landmarks):
                    direction = center - landmarks[idx]
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount * 0.4
                    
        elif mode == WarpMode.WIDE:
            # Move cheeks and jaw outward from center with improved proportions
            warp_amount = intensity * 0.12 * face_width
            
            for idx in self.LEFT_SIDE:
                direction = landmarks[idx] - center
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                y_factor = 1.0 - abs(landmarks[idx][1] - center[1]) / (face_height * 0.5)
                y_factor = max(0.3, min(1.0, y_factor))
                warped[idx] = landmarks[idx] + direction * warp_amount * y_factor
            
            for idx in self.RIGHT_SIDE:
                direction = landmarks[idx] - center
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                y_factor = 1.0 - abs(landmarks[idx][1] - center[1]) / (face_height * 0.5)
                y_factor = max(0.3, min(1.0, y_factor))
                warped[idx] = landmarks[idx] + direction * warp_amount * y_factor
                
            # Expand cheek landmarks proportionally
            for idx in self.LEFT_CHEEK:
                if idx < len(landmarks):
                    direction = landmarks[idx] - center
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount * 0.4
                    
            for idx in self.RIGHT_CHEEK:
                if idx < len(landmarks):
                    direction = landmarks[idx] - center
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount * 0.4
                    
        elif mode == WarpMode.JAWLINE:
            # Sharpen jawline with improved definition
            warp_amount = intensity * 0.08 * face_width  # Reduced for subtlety
            
            for idx in self.LEFT_JAW:
                # Calculate position along jawline
                jaw_pos = (idx - self.LEFT_JAW[0]) / len(self.LEFT_JAW)
                # Stronger effect in middle of jaw
                jaw_factor = 1.0 - abs(jaw_pos - 0.5) * 0.6
                
                direction = center - landmarks[idx]
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                # Add upward and inward component for definition
                direction[1] -= 0.4
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                warped[idx] = landmarks[idx] + direction * warp_amount * jaw_factor
            
            for idx in self.RIGHT_JAW:
                jaw_pos = (idx - self.RIGHT_JAW[0]) / len(self.RIGHT_JAW)
                jaw_factor = 1.0 - abs(jaw_pos - 0.5) * 0.6
                
                direction = center - landmarks[idx]
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                direction[1] -= 0.4
                direction = direction / (np.linalg.norm(direction) + 1e-6)
                warped[idx] = landmarks[idx] + direction * warp_amount * jaw_factor
                
        elif mode == WarpMode.CHIN_LONG:
            # Extend chin downward
            warp_amount = intensity * 0.1 * face_height
            
            for idx in self.LOWER_CHIN:
                # Move downward
                warped[idx][1] = landmarks[idx][1] + warp_amount
                
        elif mode == WarpMode.CHIN_SHORT:
            # Compress chin upward
            warp_amount = intensity * 0.08 * face_height
            
            for idx in self.LOWER_CHIN:
                # Move upward
                warped[idx][1] = landmarks[idx][1] - warp_amount
                
        elif mode == WarpMode.CHEEKS_IN:
            # Compress cheeks inward
            warp_amount = intensity * 0.12 * face_width
            
            for idx in self.LEFT_CHEEK:
                if idx < len(landmarks):
                    direction = center - landmarks[idx]
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount
                    
            for idx in self.RIGHT_CHEEK:
                if idx < len(landmarks):
                    direction = center - landmarks[idx]
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount
                    
        elif mode == WarpMode.CHEEKS_OUT:
            # Expand cheeks outward
            warp_amount = intensity * 0.12 * face_width
            
            for idx in self.LEFT_CHEEK:
                if idx < len(landmarks):
                    direction = landmarks[idx] - center
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount
                    
            for idx in self.RIGHT_CHEEK:
                if idx < len(landmarks):
                    direction = landmarks[idx] - center
                    direction = direction / (np.linalg.norm(direction) + 1e-6)
                    warped[idx] = landmarks[idx] + direction * warp_amount
        
        return warped
    
    def _get_triangulation_points(
        self, 
        landmarks: np.ndarray,
        img_shape: Tuple[int, int]
    ) -> np.ndarray:
        """
        Get points for Delaunay triangulation including boundary points.
        
        Args:
            landmarks: Facial landmarks
            img_shape: (height, width) of the image
            
        Returns:
            Array of points for triangulation
        """
        h, w = img_shape
        
        # Use face oval landmarks plus corners and edges
        face_points = landmarks[self.FACE_OVAL]
        
        # Add image boundary points for complete coverage
        boundary_points = np.array([
            [0, 0], [w//2, 0], [w-1, 0],
            [0, h//2], [w-1, h//2],
            [0, h-1], [w//2, h-1], [w-1, h-1]
        ], dtype=np.float32)
        
        # Combine face and boundary points
        all_points = np.vstack([face_points, boundary_points])
        
        return all_points
    
    def _get_delaunay_triangles(
        self, 
        points: np.ndarray
    ) -> np.ndarray:
        """
        Compute Delaunay triangulation.
        
        Args:
            points: Array of 2D points
            
        Returns:
            Array of triangle vertex indices
        """
        try:
            tri = Delaunay(points)
            return tri.simplices
        except Exception:
            return np.array([])
    
    def _warp_triangle(
        self,
        src_img: np.ndarray,
        dst_img: np.ndarray,
        src_tri: np.ndarray,
        dst_tri: np.ndarray
    ):
        """
        Warp a single triangle from source to destination.
        
        Args:
            src_img: Source image
            dst_img: Destination image (modified in-place)
            src_tri: Source triangle vertices (3, 2)
            dst_tri: Destination triangle vertices (3, 2)
        """
        # Bounding rectangles
        src_rect = cv2.boundingRect(np.float32([src_tri]))
        dst_rect = cv2.boundingRect(np.float32([dst_tri]))
        
        # Offset triangles by the top-left corner of their bounding rects
        src_tri_offset = src_tri - src_rect[:2]
        dst_tri_offset = dst_tri - dst_rect[:2]
        
        # Clip rectangles to image bounds
        src_x, src_y, src_w, src_h = src_rect
        dst_x, dst_y, dst_w, dst_h = dst_rect
        
        h, w = src_img.shape[:2]
        
        src_x = max(0, src_x)
        src_y = max(0, src_y)
        src_w = min(src_w, w - src_x)
        src_h = min(src_h, h - src_y)
        
        dst_x = max(0, dst_x)
        dst_y = max(0, dst_y)
        dst_w = min(dst_w, w - dst_x)
        dst_h = min(dst_h, h - dst_y)
        
        if src_w <= 0 or src_h <= 0 or dst_w <= 0 or dst_h <= 0:
            return
        
        # Extract regions
        try:
            src_crop = src_img[src_y:src_y+src_h, src_x:src_x+src_w]
            
            if src_crop.size == 0:
                return
            
            # Compute affine transform
            warp_mat = cv2.getAffineTransform(
                np.float32(src_tri_offset),
                np.float32(dst_tri_offset)
            )
            
            # Apply transform
            dst_crop = cv2.warpAffine(
                src_crop, warp_mat, (dst_w, dst_h),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_REFLECT_101
            )
            
            # Create mask for the triangle
            mask = np.zeros((dst_h, dst_w), dtype=np.uint8)
            cv2.fillConvexPoly(mask, np.int32(dst_tri_offset), 255)
            
            # Blend into destination
            mask_3ch = cv2.merge([mask, mask, mask])
            
            # Get destination region
            dst_region = dst_img[dst_y:dst_y+dst_h, dst_x:dst_x+dst_w]
            
            if dst_region.shape == dst_crop.shape == mask_3ch.shape:
                # Blend using mask
                dst_img[dst_y:dst_y+dst_h, dst_x:dst_x+dst_w] = np.where(
                    mask_3ch > 0, dst_crop, dst_region
                )
        except Exception:
            pass  # Skip problematic triangles
    
    def warp_face(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        use_seamless: bool = True
    ) -> np.ndarray:
        """
        Apply face warp manipulation to the frame.
        
        Args:
            frame: Input BGR frame
            landmarks: Facial landmarks (468, 2 or 468, 3)
            use_seamless: Whether to use seamless cloning for blending
            
        Returns:
            Warped frame
        """
        if self.settings.mode == WarpMode.NONE:
            return frame
        
        # Use only 2D coordinates
        if landmarks.shape[1] >= 3:
            landmarks_2d = landmarks[:, :2].copy()
        else:
            landmarks_2d = landmarks.copy()
        
        # Apply temporal smoothing
        landmarks_2d = self._smooth_landmarks(landmarks_2d)
        
        # Calculate warped landmarks
        warped_landmarks = self._get_warped_landmarks(landmarks_2d)
        
        h, w = frame.shape[:2]
        output = frame.copy()
        
        # Get triangulation points
        src_points = self._get_triangulation_points(landmarks_2d, (h, w))
        dst_points = self._get_triangulation_points(warped_landmarks, (h, w))
        
        # Compute triangulation
        triangles = self._get_delaunay_triangles(src_points)
        
        if len(triangles) == 0:
            return frame
        
        # Warp each triangle
        for tri_indices in triangles:
            src_tri = src_points[tri_indices]
            dst_tri = dst_points[tri_indices]
            
            self._warp_triangle(frame, output, src_tri, dst_tri)
        
        # Optional seamless blending for smoother results
        if use_seamless:
            try:
                # Create mask for face region
                mask = np.zeros((h, w), dtype=np.uint8)
                hull = cv2.convexHull(np.int32(landmarks_2d[self.FACE_OVAL]))
                cv2.fillConvexPoly(mask, hull, 255)
                
                # Erode mask slightly
                kernel = np.ones((5, 5), np.uint8)
                mask = cv2.erode(mask, kernel)
                
                # Find center for seamless clone
                center = tuple(np.mean(landmarks_2d[self.FACE_OVAL], axis=0).astype(int))
                
                # Apply seamless cloning
                output = cv2.seamlessClone(
                    output, frame, mask, center,
                    cv2.NORMAL_CLONE
                )
            except Exception:
                pass  # Fall back to non-seamless output
        
        return output
    
    def reset(self):
        """Reset warper state."""
        self.smoothed_landmarks = None
        self.prev_landmarks = None
        self._cached_triangles = None
        self._cached_points = None


class FaceWarpController:
    """
    High-level controller for face warp manipulation.
    Manages multiple warp modes and provides easy-to-use interface.
    """
    
    def __init__(self):
        """Initialize the warp controller."""
        self.warper = FaceWarper()
        self.modes = list(WarpMode)
        self.current_mode_index = 0
        
    def next_mode(self):
        """Cycle to next warp mode."""
        self.current_mode_index = (self.current_mode_index + 1) % len(self.modes)
        self.warper.set_mode(self.modes[self.current_mode_index])
        self.warper.reset()
        return self.get_current_mode_name()
    
    def prev_mode(self):
        """Cycle to previous warp mode."""
        self.current_mode_index = (self.current_mode_index - 1) % len(self.modes)
        self.warper.set_mode(self.modes[self.current_mode_index])
        self.warper.reset()
        return self.get_current_mode_name()
    
    def set_mode_by_name(self, name: str):
        """Set mode by name."""
        try:
            mode = WarpMode(name.lower())
            self.warper.set_mode(mode)
            self.current_mode_index = self.modes.index(mode)
            self.warper.reset()
        except ValueError:
            pass
    
    def get_current_mode_name(self) -> str:
        """Get current mode name."""
        return self.modes[self.current_mode_index].value.replace('_', ' ').title()
    
    def increase_intensity(self, delta: float = 0.1):
        """Increase warp intensity."""
        self.warper.adjust_intensity(delta)
        return self.warper.settings.intensity
    
    def decrease_intensity(self, delta: float = 0.1):
        """Decrease warp intensity."""
        self.warper.adjust_intensity(-delta)
        return self.warper.settings.intensity
    
    def get_intensity(self) -> float:
        """Get current intensity."""
        return self.warper.settings.intensity
    
    def apply(
        self, 
        frame: np.ndarray, 
        landmarks: np.ndarray
    ) -> np.ndarray:
        """Apply current warp to frame."""
        return self.warper.warp_face(frame, landmarks)
    
    def reset(self):
        """Reset controller state."""
        self.warper.reset()


if __name__ == "__main__":
    # Test face warp module
    print("Testing face warp module...")
    
    import cv2
    from face_detection import FaceDetector
    
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    warp_controller = FaceWarpController()
    
    print("\nControls:")
    print("  M - Next warp mode")
    print("  N - Previous warp mode")
    print("  + - Increase intensity")
    print("  - - Decrease intensity")
    print("  R - Reset")
    print("  Q - Quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        faces = detector.detect(frame)
        
        # Apply warp to first detected face
        if faces:
            frame = warp_controller.apply(frame, faces[0].landmarks)
        
        # Display info
        mode_text = f"Mode: {warp_controller.get_current_mode_name()}"
        intensity_text = f"Intensity: {warp_controller.get_intensity():.0%}"
        
        cv2.putText(frame, mode_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(frame, intensity_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Face Warp Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('m'):
            print(f"Mode: {warp_controller.next_mode()}")
        elif key == ord('n'):
            print(f"Mode: {warp_controller.prev_mode()}")
        elif key == ord('+') or key == ord('='):
            print(f"Intensity: {warp_controller.increase_intensity():.0%}")
        elif key == ord('-'):
            print(f"Intensity: {warp_controller.decrease_intensity():.0%}")
        elif key == ord('r'):
            warp_controller.reset()
            print("Reset")
    
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Face warp test complete")
