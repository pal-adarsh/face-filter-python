"""
Face Overlays Module
====================
Handles face overlays like masks, sunglasses, and virtual accessories.
Uses facial landmarks for precise positioning, scaling, and rotation.
"""

import cv2
import numpy as np
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from enum import Enum
from dataclasses import dataclass


class OverlayType(Enum):
    """Available overlay types."""
    NONE = "none"
    SUNGLASSES = "sunglasses"
    MASK = "mask"
    HAT = "hat"
    MUSTACHE = "mustache"
    BEARD = "beard"
    CROWN = "crown"
    HEARTS = "hearts"
    STARS = "stars"
    DOG_EARS = "dog_ears"
    CAT_EARS = "cat_ears"
    GLASSES = "glasses"


@dataclass
class OverlayConfig:
    """Configuration for overlay positioning."""
    # Anchor landmarks (which facial landmarks to use)
    anchor_landmarks: List[int]
    # Offset from anchor point (x, y) relative to face size
    offset: Tuple[float, float] = (0.0, 0.0)
    # Scale relative to reference distance
    scale: float = 1.0
    # Rotation offset in degrees
    rotation_offset: float = 0.0
    # Reference landmarks for scaling (distance between these)
    scale_reference: Tuple[int, int] = (33, 263)  # Left-right eye corners


# Predefined overlay configurations for different accessory types
OVERLAY_CONFIGS = {
    OverlayType.SUNGLASSES: OverlayConfig(
        anchor_landmarks=[33, 133, 362, 263],  # Both eye corners for better stability
        offset=(0.0, -0.02),
        scale=1.4,
        scale_reference=(33, 263)  # Inter-eye distance
    ),
    OverlayType.GLASSES: OverlayConfig(
        anchor_landmarks=[33, 133, 362, 263],
        offset=(0.0, -0.02),
        scale=1.3,
        scale_reference=(33, 263)
    ),
    OverlayType.MASK: OverlayConfig(
        anchor_landmarks=[1, 4, 5, 6],  # Nose region for better tracking
        offset=(0.0, 0.25),
        scale=1.05,
        scale_reference=(234, 454)  # Face width
    ),
    OverlayType.MUSTACHE: OverlayConfig(
        anchor_landmarks=[0, 11, 12, 13],  # Upper lip region
        offset=(0.0, -0.18),
        scale=1.15,
        scale_reference=(61, 291)  # Mouth width
    ),
    OverlayType.BEARD: OverlayConfig(
        anchor_landmarks=[152, 175, 199],  # Chin region
        offset=(0.0, -0.15),
        scale=1.1,
        scale_reference=(234, 454)
    ),
    OverlayType.HAT: OverlayConfig(
        anchor_landmarks=[10, 67, 297],  # Forehead region
        offset=(0.0, -0.55),
        scale=1.5,
        scale_reference=(234, 454)
    ),
    OverlayType.CROWN: OverlayConfig(
        anchor_landmarks=[10, 67, 297],
        offset=(0.0, -0.45),
        scale=1.15,
        scale_reference=(234, 454)
    ),
    OverlayType.DOG_EARS: OverlayConfig(
        anchor_landmarks=[10, 109, 338],
        offset=(0.0, -0.40),
        scale=1.45,
        scale_reference=(234, 454)
    ),
    OverlayType.CAT_EARS: OverlayConfig(
        anchor_landmarks=[10, 109, 338],
        offset=(0.0, -0.42),
        scale=1.35,
        scale_reference=(234, 454)
    ),
    OverlayType.HEARTS: OverlayConfig(
        anchor_landmarks=[33, 133, 362, 263],
        offset=(0.0, -0.55),
        scale=1.4,
        scale_reference=(33, 263)
    ),
    OverlayType.STARS: OverlayConfig(
        anchor_landmarks=[33, 133, 362, 263],
        offset=(0.0, -0.55),
        scale=1.4,
        scale_reference=(33, 263)
    ),
}


class OverlayImage:
    """
    Wrapper for overlay images with alpha channel support.
    """
    
    def __init__(self, image: np.ndarray, config: OverlayConfig):
        """
        Initialize overlay image.
        
        Args:
            image: BGRA image (4 channels with alpha)
            config: Configuration for positioning
        """
        self.original = image
        self.config = config
        
        # Pre-process alpha channel
        if image.shape[2] == 4:
            self.has_alpha = True
            self.alpha = image[:, :, 3] / 255.0
            self.rgb = image[:, :, :3]
        else:
            self.has_alpha = False
            self.alpha = np.ones(image.shape[:2])
            self.rgb = image
    
    def get_transformed(
        self,
        size: Tuple[int, int],
        angle: float = 0.0
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Get transformed (scaled and rotated) overlay with high-quality interpolation.
        
        Args:
            size: Target size (width, height)
            angle: Rotation angle in degrees
            
        Returns:
            Tuple of (rgb, alpha) arrays
        """
        w, h = size
        
        # Resize with high-quality interpolation
        # Use INTER_CUBIC for upscaling, INTER_AREA for downscaling
        orig_w, orig_h = self.rgb.shape[1], self.rgb.shape[0]
        interp = cv2.INTER_CUBIC if w > orig_w else cv2.INTER_AREA
        
        rgb = cv2.resize(self.rgb, (w, h), interpolation=interp)
        alpha = cv2.resize(self.alpha, (w, h), interpolation=interp)
        
        if abs(angle) > 0.5:
            # Rotate
            center = (w // 2, h // 2)
            M = cv2.getRotationMatrix2D(center, angle, 1.0)
            
            # Calculate new bounding box size
            cos = abs(M[0, 0])
            sin = abs(M[0, 1])
            new_w = int(h * sin + w * cos)
            new_h = int(h * cos + w * sin)
            
            # Adjust rotation matrix
            M[0, 2] += (new_w - w) / 2
            M[1, 2] += (new_h - h) / 2
            
            rgb = cv2.warpAffine(rgb, M, (new_w, new_h))
            alpha = cv2.warpAffine(alpha, M, (new_w, new_h))
        
        return rgb, alpha


class FaceOverlay:
    """
    Face overlay manager for applying masks and accessories.
    
    Features:
    - Multiple overlay types
    - Automatic positioning based on landmarks
    - Scale and rotation based on face orientation
    - Alpha blending for transparency
    - Programmatic overlay generation (no external images required)
    - Temporal smoothing for stable positioning
    """
    
    def __init__(self, assets_dir: Optional[str] = None):
        """
        Initialize overlay manager.
        
        Args:
            assets_dir: Directory containing overlay images (optional)
        """
        self.assets_dir = Path(assets_dir) if assets_dir else None
        self.overlays: Dict[OverlayType, Optional[OverlayImage]] = {}
        self.current_type = OverlayType.NONE
        
        # Temporal smoothing for stable overlays
        self.prev_position = None
        self.prev_size = None
        self.prev_angle = None
        self.smooth_factor = 0.45  # Balanced with FaceDetector adaptive smoothing
        
        # Generate built-in overlays
        self._generate_builtin_overlays()
        
        # Load custom overlays if directory provided
        if self.assets_dir and self.assets_dir.exists():
            self._load_overlays()
    
    def _generate_builtin_overlays(self):
        """Generate programmatic overlays (no external files needed)."""
        
        # Sunglasses
        self.overlays[OverlayType.SUNGLASSES] = self._create_sunglasses()
        
        # Regular glasses
        self.overlays[OverlayType.GLASSES] = self._create_glasses()
        
        # Mustache
        self.overlays[OverlayType.MUSTACHE] = self._create_mustache()
        
        # Hearts (decorative)
        self.overlays[OverlayType.HEARTS] = self._create_hearts()
        
        # Stars (decorative)
        self.overlays[OverlayType.STARS] = self._create_stars()
        
        # Crown
        self.overlays[OverlayType.CROWN] = self._create_crown()
        
        # Cat ears
        self.overlays[OverlayType.CAT_EARS] = self._create_cat_ears()
        
        # Dog ears
        self.overlays[OverlayType.DOG_EARS] = self._create_dog_ears()
        
        # Mask
        self.overlays[OverlayType.MASK] = self._create_mask()
    
    def _create_sunglasses(self) -> OverlayImage:
        """Create sleek sunglasses overlay with anti-aliased frames and lens glare."""
        w, h = 400, 120
        img = np.zeros((h, w, 4), dtype=np.uint8)

        for cx in (105, 295):
            # Semi-tinted dark lens
            cv2.ellipse(img, (cx, 62), (72, 44), 0, 0, 360, (18, 18, 24, 235), -1, cv2.LINE_AA)
            # Subtle diagonal specular highlight
            cv2.line(img, (cx - 42, 42), (cx - 12, 72), (255, 255, 255, 55), 8, cv2.LINE_AA)
            cv2.line(img, (cx - 24, 34), (cx - 4, 54), (255, 255, 255, 35), 4, cv2.LINE_AA)
            # Metallic frame rim
            cv2.ellipse(img, (cx, 62), (74, 46), 0, 0, 360, (45, 48, 58, 255), 5, cv2.LINE_AA)

        # Bridge & brow bar
        cv2.line(img, (177, 56), (223, 56), (45, 48, 58, 255), 6, cv2.LINE_AA)
        cv2.line(img, (165, 34), (235, 34), (55, 58, 70, 255), 3, cv2.LINE_AA)
        # Temple tips
        cv2.line(img, (18, 54), (32, 56), (45, 48, 58, 255), 5, cv2.LINE_AA)
        cv2.line(img, (368, 56), (382, 54), (45, 48, 58, 255), 5, cv2.LINE_AA)

        config = OVERLAY_CONFIGS[OverlayType.SUNGLASSES]
        return OverlayImage(img, config)

    def _create_glasses(self) -> OverlayImage:
        """Create sleek transparent glasses overlay with anti-aliased frames."""
        w, h = 400, 120
        img = np.zeros((h, w, 4), dtype=np.uint8)

        for cx in (105, 295):
            # Very subtle glass tint
            cv2.ellipse(img, (cx, 62), (66, 40), 0, 0, 360, (235, 245, 255, 28), -1, cv2.LINE_AA)
            # Subtle reflection
            cv2.line(img, (cx - 38, 44), (cx - 18, 64), (255, 255, 255, 45), 5, cv2.LINE_AA)
            # Frame
            cv2.ellipse(img, (cx, 62), (68, 42), 0, 0, 360, (55, 85, 145, 255), 5, cv2.LINE_AA)

        # Bridge & temple tips
        cv2.line(img, (173, 58), (227, 58), (55, 85, 145, 255), 4, cv2.LINE_AA)
        cv2.line(img, (22, 56), (37, 58), (55, 85, 145, 255), 4, cv2.LINE_AA)
        cv2.line(img, (363, 58), (378, 56), (55, 85, 145, 255), 4, cv2.LINE_AA)

        config = OVERLAY_CONFIGS[OverlayType.GLASSES]
        return OverlayImage(img, config)
    
    def _create_mustache(self) -> OverlayImage:
        """Create mustache overlay."""
        w, h = 200, 60
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Draw mustache shape
        pts = np.array([
            [20, 35], [50, 20], [80, 15], [100, 20],
            [120, 15], [150, 20], [180, 35],
            [160, 45], [120, 40], [100, 45],
            [80, 40], [40, 45]
        ], np.int32)
        
        cv2.fillPoly(img, [pts], (30, 30, 30, 255))
        
        # Add some texture
        for i in range(30, 170, 5):
            y_var = int(5 * np.sin(i * 0.1))
            cv2.line(img, (i, 25 + y_var), (i, 40 + y_var), (50, 50, 50, 255), 1)
        
        config = OVERLAY_CONFIGS[OverlayType.MUSTACHE]
        return OverlayImage(img, config)
    
    def _create_hearts(self) -> OverlayImage:
        """Create floating hearts overlay."""
        w, h = 300, 100
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        def draw_heart(img, center, size, color):
            x, y = center
            pts = []
            for t in np.linspace(0, 2 * np.pi, 100):
                hx = size * (16 * np.sin(t) ** 3)
                hy = size * (13 * np.cos(t) - 5 * np.cos(2*t) - 
                            2 * np.cos(3*t) - np.cos(4*t))
                pts.append([int(x + hx), int(y - hy)])
            pts = np.array(pts, np.int32)
            cv2.fillPoly(img, [pts], color)
        
        # Draw multiple hearts
        draw_heart(img, (50, 50), 2, (0, 0, 255, 255))
        draw_heart(img, (150, 30), 2.5, (0, 100, 255, 255))
        draw_heart(img, (250, 50), 2, (0, 0, 255, 255))
        
        config = OVERLAY_CONFIGS[OverlayType.HEARTS]
        return OverlayImage(img, config)
    
    def _create_stars(self) -> OverlayImage:
        """Create floating stars overlay."""
        w, h = 300, 100
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        def draw_star(img, center, size, color):
            x, y = center
            pts = []
            for i in range(10):
                angle = i * np.pi / 5 - np.pi / 2
                r = size if i % 2 == 0 else size * 0.4
                pts.append([
                    int(x + r * np.cos(angle)),
                    int(y + r * np.sin(angle))
                ])
            pts = np.array(pts, np.int32)
            cv2.fillPoly(img, [pts], color)
        
        # Draw multiple stars
        draw_star(img, (50, 50), 20, (0, 255, 255, 255))
        draw_star(img, (150, 30), 25, (255, 255, 0, 255))
        draw_star(img, (250, 50), 20, (0, 255, 255, 255))
        
        config = OVERLAY_CONFIGS[OverlayType.STARS]
        return OverlayImage(img, config)
    
    def _create_crown(self) -> OverlayImage:
        """Create crown overlay."""
        w, h = 300, 120
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Crown base
        pts = np.array([
            [30, 100], [30, 60], [60, 30], [90, 60],
            [120, 20], [150, 60], [180, 20], [210, 60],
            [240, 30], [270, 60], [270, 100]
        ], np.int32)
        
        cv2.fillPoly(img, [pts], (0, 215, 255, 255))  # Gold color
        cv2.polylines(img, [pts], True, (0, 165, 255, 255), 3)
        
        # Jewels
        cv2.circle(img, (60, 50), 8, (0, 0, 255, 255), -1)
        cv2.circle(img, (120, 35), 10, (255, 0, 0, 255), -1)
        cv2.circle(img, (180, 35), 10, (0, 255, 0, 255), -1)
        cv2.circle(img, (240, 50), 8, (0, 0, 255, 255), -1)
        
        config = OVERLAY_CONFIGS[OverlayType.CROWN]
        return OverlayImage(img, config)
    
    def _create_cat_ears(self) -> OverlayImage:
        """Create cat ears overlay."""
        w, h = 300, 150
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Left ear
        pts_left = np.array([[30, 140], [60, 20], [100, 140]], np.int32)
        cv2.fillPoly(img, [pts_left], (140, 140, 140, 255))
        
        # Left inner ear
        pts_left_inner = np.array([[45, 120], [60, 50], [85, 120]], np.int32)
        cv2.fillPoly(img, [pts_left_inner], (180, 150, 180, 255))
        
        # Right ear
        pts_right = np.array([[200, 140], [240, 20], [270, 140]], np.int32)
        cv2.fillPoly(img, [pts_right], (140, 140, 140, 255))
        
        # Right inner ear
        pts_right_inner = np.array([[215, 120], [240, 50], [255, 120]], np.int32)
        cv2.fillPoly(img, [pts_right_inner], (180, 150, 180, 255))
        
        config = OVERLAY_CONFIGS[OverlayType.CAT_EARS]
        return OverlayImage(img, config)
    
    def _create_dog_ears(self) -> OverlayImage:
        """Create dog ears overlay."""
        w, h = 350, 180
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Left floppy ear
        cv2.ellipse(img, (50, 90), (40, 80), 20, 0, 360, (101, 67, 33, 255), -1)
        cv2.ellipse(img, (50, 90), (40, 80), 20, 0, 360, (80, 50, 25, 255), 3)
        
        # Right floppy ear
        cv2.ellipse(img, (300, 90), (40, 80), -20, 0, 360, (101, 67, 33, 255), -1)
        cv2.ellipse(img, (300, 90), (40, 80), -20, 0, 360, (80, 50, 25, 255), 3)
        
        config = OVERLAY_CONFIGS[OverlayType.DOG_EARS]
        return OverlayImage(img, config)
    
    def _create_mask(self) -> OverlayImage:
        """Create face mask overlay."""
        w, h = 250, 150
        img = np.zeros((h, w, 4), dtype=np.uint8)
        
        # Main mask shape
        pts = np.array([
            [20, 20], [125, 10], [230, 20],
            [240, 80], [200, 140], [125, 145], [50, 140], [10, 80]
        ], np.int32)
        
        cv2.fillPoly(img, [pts], (240, 240, 240, 255))
        cv2.polylines(img, [pts], True, (200, 200, 200, 255), 2)
        
        # Mask folds/lines
        for y in range(40, 130, 20):
            cv2.line(img, (30, y), (220, y), (220, 220, 220, 255), 1)
        
        config = OVERLAY_CONFIGS[OverlayType.MASK]
        return OverlayImage(img, config)
    
    def _load_overlays(self):
        """Load overlay images from assets directory."""
        if not self.assets_dir:
            return
        
        for overlay_type in OverlayType:
            if overlay_type == OverlayType.NONE:
                continue
            
            # Try to find image file
            for ext in ['.png', '.PNG']:
                path = self.assets_dir / f"{overlay_type.value}{ext}"
                if path.exists():
                    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
                    if img is not None:
                        config = OVERLAY_CONFIGS.get(
                            overlay_type,
                            OverlayConfig(anchor_landmarks=[1])
                        )
                        self.overlays[overlay_type] = OverlayImage(img, config)
                        print(f"Loaded overlay: {overlay_type.value}")
                    break
    
    def _reset_smoothing(self):
        """Reset temporal smoothing state when switching overlays."""
        self.prev_position = None
        self.prev_size = None
        self.prev_angle = None

    def set_overlay(self, overlay_type: OverlayType):
        """Set current overlay type."""
        if overlay_type != self.current_type:
            self._reset_smoothing()
        self.current_type = overlay_type

    def next_overlay(self) -> str:
        """Cycle to next overlay."""
        types = list(OverlayType)
        current_idx = types.index(self.current_type)
        self.current_type = types[(current_idx + 1) % len(types)]
        self._reset_smoothing()
        return self.current_type.value.replace('_', ' ').title()
    
    def prev_overlay(self) -> str:
        """Cycle to previous overlay."""
        types = list(OverlayType)
        current_idx = types.index(self.current_type)
        self.current_type = types[(current_idx - 1) % len(types)]
        self._reset_smoothing()
        return self.current_type.value.replace('_', ' ').title()
    
    def get_current_overlay_name(self) -> str:
        """Get current overlay name."""
        return self.current_type.value.replace('_', ' ').title()
    
    def apply(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray
    ) -> np.ndarray:
        """
        Apply current overlay to frame.
        
        Args:
            frame: Input BGR frame
            landmarks: Facial landmarks (468, 2 or 468, 3)
            
        Returns:
            Frame with overlay applied
        """
        if self.current_type == OverlayType.NONE:
            return frame
        
        overlay = self.overlays.get(self.current_type)
        if overlay is None:
            return frame
        
        # Use 2D coordinates
        if landmarks.shape[1] >= 3:
            landmarks_2d = landmarks[:, :2]
        else:
            landmarks_2d = landmarks
        
        return self._apply_overlay(frame, landmarks_2d, overlay)
    
    def _apply_overlay(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray,
        overlay: OverlayImage
    ) -> np.ndarray:
        """
        Apply a specific overlay to frame with temporal smoothing.
        
        Args:
            frame: Input frame
            landmarks: 2D landmarks
            overlay: Overlay to apply
            
        Returns:
            Frame with overlay
        """
        config = overlay.config
        
        # Calculate anchor position (using multiple landmarks for stability)
        anchor_points = landmarks[config.anchor_landmarks]
        anchor = np.mean(anchor_points, axis=0)
        
        # Calculate reference distance for scaling
        ref1, ref2 = config.scale_reference
        ref_dist = np.linalg.norm(landmarks[ref1] - landmarks[ref2])
        
        # Calculate rotation angle from face orientation with better accuracy
        left_eye = landmarks[33]
        right_eye = landmarks[263]
        angle = np.degrees(np.arctan2(
            right_eye[1] - left_eye[1],
            right_eye[0] - left_eye[0]
        ))
        
        # Calculate size with accurate width-based scaling and aspect ratio
        base_width = ref_dist * config.scale
        aspect_ratio = overlay.original.shape[1] / max(1, overlay.original.shape[0])
        w = int(base_width)
        h = int(base_width / aspect_ratio)
        
        # Apply temporal smoothing for stable positioning
        if self.prev_size is not None:
            w = int(self.smooth_factor * self.prev_size[0] + (1 - self.smooth_factor) * w)
            h = int(self.smooth_factor * self.prev_size[1] + (1 - self.smooth_factor) * h)
        self.prev_size = (w, h)
        
        if self.prev_angle is not None:
            angle = self.smooth_factor * self.prev_angle + (1 - self.smooth_factor) * angle
        self.prev_angle = angle
        
        if w <= 0 or h <= 0:
            return frame
        
        # Get transformed overlay (negate angle because OpenCV rotates CCW for +angle)
        rgb, alpha = overlay.get_transformed((w, h), -angle + config.rotation_offset)
        
        # Rotate offset vector with head tilt so hat/mustache stay aligned to face axis
        rad = np.radians(angle)
        cos_a, sin_a = np.cos(rad), np.sin(rad)
        raw_ox = config.offset[0] * ref_dist
        raw_oy = config.offset[1] * ref_dist
        offset_x = raw_ox * cos_a - raw_oy * sin_a
        offset_y = raw_ox * sin_a + raw_oy * cos_a
        
        x = int(anchor[0] - rgb.shape[1] // 2 + offset_x)
        y = int(anchor[1] - rgb.shape[0] // 2 + offset_y)
        
        # Apply temporal smoothing to position
        if self.prev_position is not None:
            x = int(self.smooth_factor * self.prev_position[0] + (1 - self.smooth_factor) * x)
            y = int(self.smooth_factor * self.prev_position[1] + (1 - self.smooth_factor) * y)
        self.prev_position = (x, y)
        
        # Apply overlay with enhanced alpha blending
        return self._blend_overlay(frame, rgb, alpha, x, y)
    
    def _blend_overlay(
        self,
        frame: np.ndarray,
        overlay_rgb: np.ndarray,
        overlay_alpha: np.ndarray,
        x: int,
        y: int
    ) -> np.ndarray:
        """
        Blend overlay onto frame using alpha channel.
        
        Args:
            frame: Background frame
            overlay_rgb: Overlay RGB data
            overlay_alpha: Overlay alpha channel
            x, y: Position to place overlay
            
        Returns:
            Blended frame
        """
        h, w = overlay_rgb.shape[:2]
        fh, fw = frame.shape[:2]
        
        # Calculate visible region
        x1, y1 = max(0, x), max(0, y)
        x2, y2 = min(fw, x + w), min(fh, y + h)
        
        if x1 >= x2 or y1 >= y2:
            return frame
        
        # Overlay region
        ox1, oy1 = x1 - x, y1 - y
        ox2, oy2 = ox1 + (x2 - x1), oy1 + (y2 - y1)
        
        # Extract regions
        overlay_region = overlay_rgb[oy1:oy2, ox1:ox2]
        alpha_region = overlay_alpha[oy1:oy2, ox1:ox2]
        frame_region = frame[y1:y2, x1:x2]
        
        # Blend
        alpha_3ch = np.stack([alpha_region] * 3, axis=-1)
        blended = (alpha_3ch * overlay_region + 
                  (1 - alpha_3ch) * frame_region).astype(np.uint8)
        
        # Apply to frame
        result = frame.copy()
        result[y1:y2, x1:x2] = blended
        
        return result


class OverlayController:
    """High-level controller for face overlays."""
    
    def __init__(self, assets_dir: Optional[str] = None):
        """Initialize controller."""
        self.overlay_manager = FaceOverlay(assets_dir)
        self.overlay_types = list(OverlayType)
        self.current_index = 0
    
    def set_overlay(self, overlay_type: OverlayType):
        """Set overlay directly."""
        self.overlay_manager.set_overlay(overlay_type)

    def set_overlay(self, overlay_type: OverlayType):
        """Set overlay directly."""
        self.overlay_manager.set_overlay(overlay_type)

    def next_overlay(self) -> str:
        """Switch to next overlay."""
        return self.overlay_manager.next_overlay()
    
    def prev_overlay(self) -> str:
        """Switch to previous overlay."""
        return self.overlay_manager.prev_overlay()
    
    def get_current_name(self) -> str:
        """Get current overlay name."""
        return self.overlay_manager.get_current_overlay_name()
    
    def apply(
        self,
        frame: np.ndarray,
        landmarks: np.ndarray
    ) -> np.ndarray:
        """Apply current overlay to frame."""
        return self.overlay_manager.apply(frame, landmarks)


if __name__ == "__main__":
    # Test overlay module
    print("Testing face overlay module...")
    
    import cv2
    from face_detection import FaceDetector
    
    cap = cv2.VideoCapture(0)
    detector = FaceDetector()
    overlay_controller = OverlayController()
    
    print("\nControls:")
    print("  O - Next overlay")
    print("  I - Previous overlay")
    print("  Q - Quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        faces = detector.detect(frame)
        
        # Apply overlay to first face
        if faces:
            frame = overlay_controller.apply(frame, faces[0].landmarks)
        
        # Display info
        overlay_text = f"Overlay: {overlay_controller.get_current_name()}"
        cv2.putText(frame, overlay_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Overlay Test", frame)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('o'):
            print(f"Overlay: {overlay_controller.next_overlay()}")
        elif key == ord('i'):
            print(f"Overlay: {overlay_controller.prev_overlay()}")
    
    cap.release()
    detector.close()
    cv2.destroyAllWindows()
    print("Overlay test complete")
