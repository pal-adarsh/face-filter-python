"""
Face Filter Application - Main Entry Point
===========================================
A production-quality, real-time Face Filter & Face Shape Manipulation application.

Features:
- Real-time webcam processing
- Multiple image filters (grayscale, sepia, cartoon, etc.)
- Face shape manipulation (slim, wide, jawline, chin adjustment)
- Face overlays (sunglasses, masks, accessories)
- Smooth animations and transitions
- Before/after comparison
- Screenshot saving

Controls:
---------
General:
    Q       - Quit application
    H       - Toggle help panel
    L       - Toggle landmark visualization
    S       - Save screenshot
    SPACE   - Toggle before/after view

Filters:
    F       - Next filter
    D       - Previous filter
    1-9     - Select filter directly

Face Warp:
    W       - Next warp mode
    E       - Previous warp mode
    +/-     - Adjust warp intensity
    R       - Reset warp

Overlays:
    O       - Next overlay
    I       - Previous overlay

Author: Computer Vision Engineer
Version: 1.0.0
"""

import cv2
import numpy as np
import time
import os
from datetime import datetime
from pathlib import Path
from typing import Optional

# Import project modules
from camera import Camera
from face_detection import FaceDetector
from face_warp import FaceWarpController, WarpMode
from filters import FilterManager, FilterType
from overlays import OverlayController, OverlayType
from ui import UIManager, UIColor, StatusInfo


class FaceFilterApp:
    """
    Main application class for Face Filter & Shape Manipulation.
    
    This class orchestrates all components:
    - Camera capture
    - Face detection
    - Image filters
    - Face warping
    - Overlays
    - User interface
    """
    
    # Application settings
    WINDOW_NAME = "Face Filter Studio"
    DEFAULT_WIDTH = 1280
    DEFAULT_HEIGHT = 720
    TARGET_FPS = 30
    SCREENSHOT_DIR = "screenshots"
    
    def __init__(
        self,
        camera_id: int = 0,
        width: int = DEFAULT_WIDTH,
        height: int = DEFAULT_HEIGHT,
        assets_dir: Optional[str] = None
    ):
        """
        Initialize the Face Filter application.
        
        Args:
            camera_id: Camera device index
            width: Frame width
            height: Frame height
            assets_dir: Directory for custom overlay assets
        """
        print("=" * 60)
        print("  FACE FILTER STUDIO")
        print("  Real-time Face Filter & Shape Manipulation")
        print("=" * 60)
        print("\nInitializing components...")
        
        # Initialize camera
        print("  [1/5] Setting up camera...")
        self.camera = Camera(
            camera_id=camera_id,
            width=width,
            height=height,
            fps=self.TARGET_FPS
        )
        
        # Initialize face detector
        print("  [2/5] Loading face detection model...")
        self.face_detector = FaceDetector(
            max_faces=1,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5
        )
        
        # Initialize filter manager
        print("  [3/5] Loading image filters...")
        self.filter_manager = FilterManager()
        
        # Initialize warp controller
        print("  [4/5] Setting up face warp engine...")
        self.warp_controller = FaceWarpController()
        
        # Initialize overlay controller
        print("  [5/5] Loading face overlays...")
        self.overlay_controller = OverlayController(assets_dir)
        
        # Initialize UI
        self.ui_manager = UIManager()
        
        # Application state
        self.is_running = False
        self.show_landmarks = False
        self.original_frame = None
        
        # Create screenshots directory
        Path(self.SCREENSHOT_DIR).mkdir(exist_ok=True)
        
        print("\n✓ All components initialized successfully!")
        print("\nPress H for help, Q to quit")
        print("-" * 60)
    
    def _handle_key(self, key: int) -> bool:
        """
        Handle keyboard input.
        
        Args:
            key: Key code from cv2.waitKey()
            
        Returns:
            False if application should quit, True otherwise
        """
        if key == -1:
            return True
        
        key = key & 0xFF
        
        # Quit
        if key == ord('q') or key == ord('Q'):
            return False
        
        # Help toggle
        elif key == ord('h') or key == ord('H'):
            self.ui_manager.toggle_help()
            
        # Landmark toggle
        elif key == ord('l') or key == ord('L'):
            self.show_landmarks = not self.show_landmarks
            status = "ON" if self.show_landmarks else "OFF"
            self.ui_manager.notify(f"Landmarks: {status}", UIColor.YELLOW)
            
        # Screenshot
        elif key == ord('s') or key == ord('S'):
            self._save_screenshot()
            
        # Before/After toggle
        elif key == 32:  # SPACE
            self.ui_manager.toggle_before_after()
            
        # Next filter
        elif key == ord('f') or key == ord('F'):
            name = self.filter_manager.next_filter()
            self.ui_manager.notify(f"Filter: {name}", UIColor.CYAN)
            
        # Previous filter
        elif key == ord('d') or key == ord('D'):
            name = self.filter_manager.prev_filter()
            self.ui_manager.notify(f"Filter: {name}", UIColor.CYAN)
            
        # Number keys for direct filter selection
        elif ord('1') <= key <= ord('9'):
            index = key - ord('1')
            filter_types = list(FilterType)
            if index < len(filter_types):
                self.filter_manager.set_filter(filter_types[index])
                name = self.filter_manager.get_current_filter_name()
                self.ui_manager.notify(f"Filter: {name}", UIColor.CYAN)
                
        # Next warp mode
        elif key == ord('w') or key == ord('W'):
            name = self.warp_controller.next_mode()
            self.ui_manager.notify(f"Warp: {name}", UIColor.GREEN)
            
        # Previous warp mode
        elif key == ord('e') or key == ord('E'):
            name = self.warp_controller.prev_mode()
            self.ui_manager.notify(f"Warp: {name}", UIColor.GREEN)
            
        # Increase intensity
        elif key == ord('+') or key == ord('='):
            intensity = self.warp_controller.increase_intensity()
            self.ui_manager.notify(f"Intensity: {intensity:.0%}", UIColor.GREEN)
            
        # Decrease intensity
        elif key == ord('-') or key == ord('_'):
            intensity = self.warp_controller.decrease_intensity()
            self.ui_manager.notify(f"Intensity: {intensity:.0%}", UIColor.GREEN)
            
        # Reset warp
        elif key == ord('r') or key == ord('R'):
            self.warp_controller.reset()
            self.ui_manager.notify("Warp Reset", UIColor.YELLOW)
            
        # Next overlay
        elif key == ord('o') or key == ord('O'):
            name = self.overlay_controller.next_overlay()
            self.ui_manager.notify(f"Overlay: {name}", UIColor.MAGENTA)
            
        # Previous overlay
        elif key == ord('i') or key == ord('I'):
            name = self.overlay_controller.prev_overlay()
            self.ui_manager.notify(f"Overlay: {name}", UIColor.MAGENTA)
        
        return True
    
    def _save_screenshot(self):
        """Save current frame as screenshot."""
        if self.processed_frame is not None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.SCREENSHOT_DIR}/screenshot_{timestamp}.png"
            cv2.imwrite(filename, self.processed_frame)
            self.ui_manager.notify(f"Saved: {filename}", UIColor.GREEN)
            print(f"Screenshot saved: {filename}")
    
    def _process_frame(self, frame: np.ndarray) -> np.ndarray:
        """
        Process a single frame through the pipeline.
        
        Pipeline:
        1. Face detection
        2. Face warping (if enabled)
        3. Image filters
        4. Face overlays
        5. Landmark visualization (if enabled)
        
        Args:
            frame: Input BGR frame
            
        Returns:
            Processed frame
        """
        # Store original for comparison
        self.original_frame = frame.copy()
        self.ui_manager.set_original_frame(frame)
        
        # Detect faces
        faces = self.face_detector.detect(frame)
        face_detected = len(faces) > 0
        
        # Process the frame
        processed = frame.copy()
        
        if face_detected:
            face = faces[0]  # Use first face
            
            # Apply face warp
            processed = self.warp_controller.apply(processed, face.landmarks)
            
            # Re-detect face after warping for accurate overlay placement
            warped_faces = self.face_detector.detect(processed)
            if warped_faces:
                face = warped_faces[0]
            
            # Apply overlays
            processed = self.overlay_controller.apply(processed, face.landmarks)
            
            # Draw landmarks if enabled
            if self.show_landmarks:
                processed = self.face_detector.draw_landmarks(
                    processed, face,
                    draw_mesh=False,
                    draw_contours=True
                )
        
        # Apply image filter (to entire frame)
        processed = self.filter_manager.apply(processed)
        
        # Update UI status
        self.ui_manager.update_status(
            fps=self.camera.get_fps(),
            filter_name=self.filter_manager.get_current_filter_name(),
            warp_mode=self.warp_controller.get_current_mode_name(),
            warp_intensity=self.warp_controller.get_intensity(),
            overlay_name=self.overlay_controller.get_current_name(),
            face_detected=face_detected,
            show_landmarks=self.show_landmarks
        )
        
        return processed
    
    def run(self):
        """
        Main application loop.
        
        Runs the real-time processing loop until user quits.
        """
        print("\nStarting camera...")
        
        if not self.camera.start():
            print("ERROR: Failed to start camera!")
            return
        
        print("Camera started successfully!")
        print("\n" + "=" * 60)
        print("  APPLICATION RUNNING - Press Q to quit, H for help")
        print("=" * 60 + "\n")
        
        # Create window
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT)
        
        self.is_running = True
        self.processed_frame = None
        
        try:
            while self.is_running:
                # Read frame
                ret, frame = self.camera.read()
                
                if not ret:
                    print("Warning: Failed to read frame")
                    continue
                
                # Process frame
                self.processed_frame = self._process_frame(frame)
                
                # Draw UI
                display_frame = self.ui_manager.draw(self.processed_frame)
                
                # Show frame
                cv2.imshow(self.WINDOW_NAME, display_frame)
                
                # Handle keyboard input
                key = cv2.waitKey(1)
                if not self._handle_key(key):
                    break
                
                # Check if window was closed
                if cv2.getWindowProperty(self.WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                    break
                    
        except KeyboardInterrupt:
            print("\nInterrupted by user")
        except Exception as e:
            print(f"\nError: {e}")
            raise
        finally:
            self._cleanup()
    
    def _cleanup(self):
        """Clean up resources."""
        print("\n" + "-" * 60)
        print("Shutting down...")
        
        self.is_running = False
        self.camera.stop()
        self.face_detector.close()
        cv2.destroyAllWindows()
        
        print("Cleanup complete. Goodbye!")
        print("=" * 60)


def main():
    """
    Application entry point.
    
    Parses command-line arguments and starts the application.
    """
    import argparse
    
    parser = argparse.ArgumentParser(
        description="Face Filter Studio - Real-time Face Filter & Shape Manipulation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                    # Start with default settings
  python main.py --camera 1         # Use camera index 1
  python main.py --width 1920 --height 1080  # Full HD resolution
  python main.py --assets ./my_overlays      # Use custom overlay images
        """
    )
    
    parser.add_argument(
        '--camera', '-c',
        type=int,
        default=0,
        help='Camera device index (default: 0)'
    )
    
    parser.add_argument(
        '--width', '-W',
        type=int,
        default=1280,
        help='Frame width (default: 1280)'
    )
    
    parser.add_argument(
        '--height', '-H',
        type=int,
        default=720,
        help='Frame height (default: 720)'
    )
    
    parser.add_argument(
        '--assets', '-a',
        type=str,
        default=None,
        help='Directory containing custom overlay images'
    )
    
    args = parser.parse_args()
    
    # Create and run application
    app = FaceFilterApp(
        camera_id=args.camera,
        width=args.width,
        height=args.height,
        assets_dir=args.assets
    )
    
    app.run()


if __name__ == "__main__":
    main()
