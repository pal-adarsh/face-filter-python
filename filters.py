"""
Filters Module
==============
Image processing filters for real-time video effects.
Includes grayscale, sepia, cartoon, blur, edge detection, and vintage filters.
"""

import cv2
import numpy as np
from typing import Callable, Dict, Optional
from enum import Enum
from dataclasses import dataclass


class FilterType(Enum):
    """Available filter types."""
    NONE = "none"
    GRAYSCALE = "grayscale"
    SEPIA = "sepia"
    BLUR = "blur"
    CARTOON = "cartoon"
    EDGE = "edge"
    VINTAGE = "vintage"
    WARM = "warm"
    COOL = "cool"
    INVERT = "invert"
    SKETCH = "sketch"
    EMBOSS = "emboss"
    SHARPEN = "sharpen"
    HDR = "hdr"
    VIGNETTE = "vignette"
    PIXELATE = "pixelate"


@dataclass
class FilterSettings:
    """Settings for filter adjustments."""
    intensity: float = 1.0  # 0.0 to 1.0
    blur_strength: int = 15
    cartoon_colors: int = 9
    pixelate_size: int = 10


class ImageFilter:
    """
    Base class for image filters.
    All filters inherit from this class.
    """
    
    def __init__(self, name: str):
        self.name = name
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        """Apply the filter to a frame."""
        raise NotImplementedError
        
    def blend(
        self, 
        original: np.ndarray, 
        filtered: np.ndarray, 
        intensity: float
    ) -> np.ndarray:
        """Blend original and filtered frames based on intensity."""
        return cv2.addWeighted(original, 1 - intensity, filtered, intensity, 0)


class GrayscaleFilter(ImageFilter):
    """Convert image to grayscale."""
    
    def __init__(self):
        super().__init__("Grayscale")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        gray_bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        
        if intensity < 1.0:
            return self.blend(frame, gray_bgr, intensity)
        return gray_bgr


class SepiaFilter(ImageFilter):
    """Apply sepia tone effect with enhanced color accuracy."""
    
    def __init__(self):
        super().__init__("Sepia")
        # Enhanced sepia transformation matrix for more authentic tone
        self.kernel = np.array([
            [0.393, 0.769, 0.189],
            [0.349, 0.686, 0.168],
            [0.272, 0.534, 0.131]
        ])
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Apply sepia transformation
        sepia = cv2.transform(frame, self.kernel.T)
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        
        if intensity < 1.0:
            return self.blend(frame, sepia, intensity)
        return sepia


class BlurFilter(ImageFilter):
    """Apply Gaussian blur effect."""
    
    def __init__(self, strength: int = 15):
        super().__init__("Blur")
        self.strength = strength
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Ensure kernel size is odd
        k_size = max(1, int(self.strength * intensity))
        if k_size % 2 == 0:
            k_size += 1
            
        blurred = cv2.GaussianBlur(frame, (k_size, k_size), 0)
        
        if intensity < 1.0:
            return self.blend(frame, blurred, intensity)
        return blurred


class CartoonFilter(ImageFilter):
    """Apply cartoon effect with enhanced edge detection and color quantization."""
    
    def __init__(self, num_colors: int = 9):
        super().__init__("Cartoon")
        self.num_colors = num_colors
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Step 1: Reduce noise with bilateral filter (preserves edges)
        smooth = cv2.bilateralFilter(frame, 9, 75, 75)
        
        # Step 2: Convert to grayscale for edge detection
        gray = cv2.cvtColor(smooth, cv2.COLOR_BGR2GRAY)
        gray = cv2.medianBlur(gray, 5)
        
        # Step 3: Detect edges with adaptive threshold for better accuracy
        edges = cv2.adaptiveThreshold(
            gray, 255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY, 9, 8
        )
        
        # Step 4: Color quantization for cartoon effect
        # Using bilateral filter multiple times for better color reduction
        color = cv2.bilateralFilter(smooth, 9, 250, 250)
        color = cv2.bilateralFilter(color, 9, 250, 250)
        
        # Step 5: Combine edges with quantized color
        edges_colored = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        cartoon = cv2.bitwise_and(color, edges_colored)
        
        if intensity < 1.0:
            return self.blend(frame, cartoon, intensity)
        return cartoon


class EdgeFilter(ImageFilter):
    """Apply edge detection effect."""
    
    def __init__(self):
        super().__init__("Edge")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 100, 200)
        
        # Convert back to BGR
        edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
        
        if intensity < 1.0:
            return self.blend(frame, edges_bgr, intensity)
        return edges_bgr


class VintageFilter(ImageFilter):
    """Apply vintage/retro effect."""
    
    def __init__(self):
        super().__init__("Vintage")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Reduce saturation
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] *= 0.6  # Reduce saturation
        hsv[:, :, 2] *= 0.9  # Slightly reduce brightness
        hsv = np.clip(hsv, 0, 255).astype(np.uint8)
        result = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
        
        # Add warm tint
        result = result.astype(np.float32)
        result[:, :, 2] = np.clip(result[:, :, 2] * 1.1 + 10, 0, 255)  # Red
        result[:, :, 1] = np.clip(result[:, :, 1] * 1.05, 0, 255)  # Green
        result[:, :, 0] = np.clip(result[:, :, 0] * 0.9, 0, 255)  # Blue
        result = result.astype(np.uint8)
        
        # Add slight vignette
        h, w = frame.shape[:2]
        X = cv2.getGaussianKernel(w, w * 0.5)
        Y = cv2.getGaussianKernel(h, h * 0.5)
        kernel = Y * X.T
        mask = kernel / kernel.max()
        
        for i in range(3):
            result[:, :, i] = (result[:, :, i] * mask).astype(np.uint8)
        
        if intensity < 1.0:
            return self.blend(frame, result, intensity)
        return result


class WarmFilter(ImageFilter):
    """Apply warm color tone."""
    
    def __init__(self):
        super().__init__("Warm")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        result = frame.astype(np.float32)
        
        # Increase red and yellow, decrease blue
        result[:, :, 2] = np.clip(result[:, :, 2] * 1.2 + 10, 0, 255)  # Red
        result[:, :, 1] = np.clip(result[:, :, 1] * 1.1, 0, 255)  # Green
        result[:, :, 0] = np.clip(result[:, :, 0] * 0.85, 0, 255)  # Blue
        
        result = result.astype(np.uint8)
        
        if intensity < 1.0:
            return self.blend(frame, result, intensity)
        return result


class CoolFilter(ImageFilter):
    """Apply cool color tone."""
    
    def __init__(self):
        super().__init__("Cool")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        result = frame.astype(np.float32)
        
        # Increase blue, decrease red/yellow
        result[:, :, 2] = np.clip(result[:, :, 2] * 0.85, 0, 255)  # Red
        result[:, :, 1] = np.clip(result[:, :, 1] * 0.95, 0, 255)  # Green
        result[:, :, 0] = np.clip(result[:, :, 0] * 1.2 + 10, 0, 255)  # Blue
        
        result = result.astype(np.uint8)
        
        if intensity < 1.0:
            return self.blend(frame, result, intensity)
        return result


class InvertFilter(ImageFilter):
    """Invert image colors."""
    
    def __init__(self):
        super().__init__("Invert")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        inverted = cv2.bitwise_not(frame)
        
        if intensity < 1.0:
            return self.blend(frame, inverted, intensity)
        return inverted


class SketchFilter(ImageFilter):
    """Apply pencil sketch effect."""
    
    def __init__(self):
        super().__init__("Sketch")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Convert to grayscale
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        # Invert
        inverted = cv2.bitwise_not(gray)
        
        # Apply blur
        blurred = cv2.GaussianBlur(inverted, (21, 21), 0)
        
        # Blend using divide
        sketch = cv2.divide(gray, 255 - blurred, scale=256)
        
        # Convert back to BGR
        sketch_bgr = cv2.cvtColor(sketch, cv2.COLOR_GRAY2BGR)
        
        if intensity < 1.0:
            return self.blend(frame, sketch_bgr, intensity)
        return sketch_bgr


class EmbossFilter(ImageFilter):
    """Apply emboss effect."""
    
    def __init__(self):
        super().__init__("Emboss")
        self.kernel = np.array([
            [-2, -1, 0],
            [-1,  1, 1],
            [ 0,  1, 2]
        ])
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        embossed = cv2.filter2D(frame, -1, self.kernel) + 128
        embossed = np.clip(embossed, 0, 255).astype(np.uint8)
        
        if intensity < 1.0:
            return self.blend(frame, embossed, intensity)
        return embossed


class SharpenFilter(ImageFilter):
    """Apply sharpening effect."""
    
    def __init__(self):
        super().__init__("Sharpen")
        self.kernel = np.array([
            [ 0, -1,  0],
            [-1,  5, -1],
            [ 0, -1,  0]
        ])
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        sharpened = cv2.filter2D(frame, -1, self.kernel)
        
        if intensity < 1.0:
            return self.blend(frame, sharpened, intensity)
        return sharpened


class HDRFilter(ImageFilter):
    """Apply enhanced HDR-like effect with better tone mapping."""
    
    def __init__(self):
        super().__init__("HDR")
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        # Step 1: Denoise while preserving edges
        smooth = cv2.bilateralFilter(frame, 9, 75, 75)
        
        # Step 2: Convert to LAB color space for better processing
        lab = cv2.cvtColor(smooth, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)
        
        # Step 3: Apply CLAHE to L channel with optimal settings
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        l_enhanced = clahe.apply(l)
        
        # Step 4: Enhance color channels moderately
        a_enhanced = cv2.add(a, 10)
        b_enhanced = cv2.add(b, 10)
        
        # Step 5: Merge channels
        lab_enhanced = cv2.merge([l_enhanced, a_enhanced, b_enhanced])
        
        # Step 6: Convert back to BGR
        result = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)
        
        # Step 7: Slight saturation boost
        hsv = cv2.cvtColor(result, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * 1.15, 0, 255)
        result = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
        
        if intensity < 1.0:
            return self.blend(frame, result, intensity)
        return result


class VignetteFilter(ImageFilter):
    """Apply vignette effect."""
    
    def __init__(self):
        super().__init__("Vignette")
        self._cached_mask = None
        self._cached_shape = None
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        h, w = frame.shape[:2]
        
        # Cache vignette mask
        if self._cached_shape != (h, w):
            X = cv2.getGaussianKernel(w, int(w * 0.5))
            Y = cv2.getGaussianKernel(h, int(h * 0.5))
            kernel = Y * X.T
            self._cached_mask = kernel / kernel.max()
            self._cached_shape = (h, w)
        
        # Apply vignette
        result = frame.astype(np.float32)
        for i in range(3):
            result[:, :, i] = result[:, :, i] * (
                1 - intensity * 0.5 + intensity * 0.5 * self._cached_mask
            )
        
        return np.clip(result, 0, 255).astype(np.uint8)


class PixelateFilter(ImageFilter):
    """Apply pixelation effect."""
    
    def __init__(self, pixel_size: int = 10):
        super().__init__("Pixelate")
        self.pixel_size = pixel_size
        
    def apply(self, frame: np.ndarray, intensity: float = 1.0) -> np.ndarray:
        h, w = frame.shape[:2]
        
        # Calculate actual pixel size based on intensity
        size = max(1, int(self.pixel_size * intensity))
        
        if size <= 1:
            return frame
        
        # Shrink and expand to create pixelation
        small = cv2.resize(frame, (w // size, h // size), interpolation=cv2.INTER_LINEAR)
        pixelated = cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)
        
        if intensity < 1.0:
            return self.blend(frame, pixelated, intensity)
        return pixelated


class FilterManager:
    """
    Manages all available filters and provides easy switching.
    """
    
    def __init__(self):
        """Initialize filter manager with all available filters."""
        self.filters: Dict[FilterType, ImageFilter] = {
            FilterType.NONE: None,
            FilterType.GRAYSCALE: GrayscaleFilter(),
            FilterType.SEPIA: SepiaFilter(),
            FilterType.BLUR: BlurFilter(),
            FilterType.CARTOON: CartoonFilter(),
            FilterType.EDGE: EdgeFilter(),
            FilterType.VINTAGE: VintageFilter(),
            FilterType.WARM: WarmFilter(),
            FilterType.COOL: CoolFilter(),
            FilterType.INVERT: InvertFilter(),
            FilterType.SKETCH: SketchFilter(),
            FilterType.EMBOSS: EmbossFilter(),
            FilterType.SHARPEN: SharpenFilter(),
            FilterType.HDR: HDRFilter(),
            FilterType.VIGNETTE: VignetteFilter(),
            FilterType.PIXELATE: PixelateFilter(),
        }
        
        self.filter_types = list(FilterType)
        self.current_index = 0
        self.settings = FilterSettings()
        
    def get_current_filter(self) -> Optional[ImageFilter]:
        """Get the current filter."""
        return self.filters[self.filter_types[self.current_index]]
    
    def get_current_filter_name(self) -> str:
        """Get the current filter name."""
        return self.filter_types[self.current_index].value.title()
    
    def next_filter(self) -> str:
        """Switch to next filter."""
        self.current_index = (self.current_index + 1) % len(self.filter_types)
        return self.get_current_filter_name()
    
    def prev_filter(self) -> str:
        """Switch to previous filter."""
        self.current_index = (self.current_index - 1) % len(self.filter_types)
        return self.get_current_filter_name()
    
    def set_filter(self, filter_type: FilterType):
        """Set a specific filter."""
        try:
            self.current_index = self.filter_types.index(filter_type)
        except ValueError:
            pass
    
    def set_intensity(self, intensity: float):
        """Set filter intensity."""
        self.settings.intensity = max(0.0, min(1.0, intensity))
    
    def adjust_intensity(self, delta: float):
        """Adjust intensity by delta."""
        self.set_intensity(self.settings.intensity + delta)
        return self.settings.intensity
    
    def apply(self, frame: np.ndarray) -> np.ndarray:
        """Apply current filter to frame."""
        current_filter = self.get_current_filter()
        
        if current_filter is None:
            return frame
        
        return current_filter.apply(frame, self.settings.intensity)
    
    def get_filter_list(self) -> list:
        """Get list of all filter names."""
        return [ft.value.title() for ft in self.filter_types]


if __name__ == "__main__":
    # Test filters module
    print("Testing filters module...")
    
    import cv2
    
    cap = cv2.VideoCapture(0)
    filter_manager = FilterManager()
    
    print("\nControls:")
    print("  F - Next filter")
    print("  D - Previous filter")
    print("  + - Increase intensity")
    print("  - - Decrease intensity")
    print("  Q - Quit")
    print("\nAvailable filters:", filter_manager.get_filter_list())
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Apply current filter
        filtered = filter_manager.apply(frame)
        
        # Display info
        filter_text = f"Filter: {filter_manager.get_current_filter_name()}"
        intensity_text = f"Intensity: {filter_manager.settings.intensity:.0%}"
        
        cv2.putText(filtered, filter_text, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(filtered, intensity_text, (10, 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        
        cv2.imshow("Filter Test", filtered)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('f'):
            print(f"Filter: {filter_manager.next_filter()}")
        elif key == ord('d'):
            print(f"Filter: {filter_manager.prev_filter()}")
        elif key == ord('+') or key == ord('='):
            print(f"Intensity: {filter_manager.adjust_intensity(0.1):.0%}")
        elif key == ord('-'):
            print(f"Intensity: {filter_manager.adjust_intensity(-0.1):.0%}")
    
    cap.release()
    cv2.destroyAllWindows()
    print("Filter test complete")
