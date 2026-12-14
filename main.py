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
import logging
from datetime import datetime
from pathlib import Path
from typing import Optional

logging.basicConfig(level=logging.INFO, format="[%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger("FaceFilterStudio")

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
        self.ui_manager.preset_tray.set_items(
            "filter", [(ft.value.replace('_', ' ').title(), ft) for ft in FilterType]
        )
        self.ui_manager.preset_tray.set_items(
            "warp", [(wm.value.replace('_', ' ').title(), wm) for wm in WarpMode]
        )
        self.ui_manager.preset_tray.set_items(
            "overlay", [(ot.value.replace('_', ' ').title(), ot) for ot in OverlayType]
        )
        
        # Application state
        self.is_running = False
        self.show_landmarks = False
        self.original_frame = None
        self._dragging_slider = False
        self._dragging_split = False
        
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
        
        # Quit (Q or ESC)
        if key == ord('q') or key == ord('Q') or key == 27:
            if key == 27 and self.ui_manager.help_panel.visible:
                self.ui_manager.toggle_help()
                return True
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

        # Clear / Reset all effects
        elif key == ord('c') or key == ord('C'):
            self._handle_ui_action("reset_all")

        # Hide / Show HUD
        elif key == 9:  # TAB
            self.ui_manager.toggle_hud()
        
        return True
    
    def _handle_ui_action(self, action):
        """Handle click actions from the interactive UI dock, tray, or slider."""
        if isinstance(action, tuple):
            kind, val = action
            if kind == "set_intensity":
                self.warp_controller.warper.set_intensity(val)
            elif kind == "set_filter":
                self.filter_manager.set_filter(val)
                self.ui_manager.notify(f"Filter: {self.filter_manager.get_current_filter_name()}", UIColor.CYAN)
            elif kind == "set_warp":
                self.warp_controller.warper.set_mode(val)
                self.ui_manager.notify(f"Warp: {self.warp_controller.get_current_mode_name()}", UIColor.GREEN)
            elif kind == "set_overlay":
                self.overlay_controller.set_overlay(val)
                self.ui_manager.notify(f"Overlay: {self.overlay_controller.get_current_name()}", UIColor.MAGENTA)
            return

        if action == "tray_filter":
            self.ui_manager.preset_tray.toggle_category("filter")
        elif action == "tray_warp":
            self.ui_manager.preset_tray.toggle_category("warp")
        elif action == "tray_overlay":
            self.ui_manager.preset_tray.toggle_category("overlay")
        elif action == "filter_next":
            self.ui_manager.notify(f"Filter: {self.filter_manager.next_filter()}", UIColor.CYAN)
        elif action == "filter_prev":
            self.ui_manager.notify(f"Filter: {self.filter_manager.prev_filter()}", UIColor.CYAN)
        elif action == "warp_next":
            self.ui_manager.notify(f"Warp: {self.warp_controller.next_mode()}", UIColor.GREEN)
        elif action == "warp_prev":
            self.ui_manager.notify(f"Warp: {self.warp_controller.prev_mode()}", UIColor.GREEN)
        elif action == "overlay_next":
            self.ui_manager.notify(f"Overlay: {self.overlay_controller.next_overlay()}", UIColor.MAGENTA)
        elif action == "overlay_prev":
            self.ui_manager.notify(f"Overlay: {self.overlay_controller.prev_overlay()}", UIColor.MAGENTA)
        elif action == "toggle_landmarks":
            self.show_landmarks = not self.show_landmarks
            status = "ON" if self.show_landmarks else "OFF"
            self.ui_manager.notify(f"Landmarks: {status}", UIColor.YELLOW)
        elif action == "toggle_before_after":
            self.ui_manager.toggle_before_after()
        elif action == "reset_all":
            self.filter_manager.set_filter(FilterType.NONE)
            self.warp_controller.reset()
            self.overlay_controller.set_overlay(OverlayType.NONE)
            self.ui_manager.preset_tray.close()
            self.ui_manager.notify("All Effects Cleared", UIColor.YELLOW)
        elif action == "screenshot":
            self._save_screenshot()
        elif action == "toggle_help":
            self.ui_manager.toggle_help()
        elif action == "toggle_hud":
            self.ui_manager.toggle_hud()

    def _on_mouse(self, event: int, x: int, y: int, flags: int, param):
        """Mouse callback for interactive dock, slider, and split divider."""
        self.ui_manager.set_mouse_pos(x, y)
        frame_w = self.original_frame.shape[1] if self.original_frame is not None else self.DEFAULT_WIDTH

        if event == cv2.EVENT_LBUTTONDOWN:
            if self.ui_manager.before_after.is_near_divider(x, frame_w):
                self._dragging_split = True
                return
            action = self.ui_manager.hit_test(x, y)
            if isinstance(action, tuple) and action[0] == "set_intensity":
                self._dragging_slider = True
                self._handle_ui_action(action)
            elif action is not None:
                self._handle_ui_action(action)
        elif event == cv2.EVENT_MOUSEMOVE:
            if self._dragging_split:
                self.ui_manager.before_after.set_split_from_x(x, frame_w)
            elif self._dragging_slider:
                intensity = self.ui_manager.intensity_slider.hit_test(x, y)
                if intensity is not None:
                    self.warp_controller.warper.set_intensity(intensity)
        elif event == cv2.EVENT_LBUTTONUP:
            self._dragging_slider = False
            self._dragging_split = False

    def _save_screenshot(self):
        """Save current frame as screenshot with error handling."""
        if self.processed_frame is None:
            return
        try:
            Path(self.SCREENSHOT_DIR).mkdir(parents=True, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{self.SCREENSHOT_DIR}/screenshot_{timestamp}.png"
            if not cv2.imwrite(filename, self.processed_frame):
                raise IOError(f"cv2.imwrite failed for {filename}")
            self.ui_manager.trigger_flash()
            self.ui_manager.notify(f"Saved: {filename}", UIColor.GREEN)
            logger.info("Screenshot saved: %s", filename)
        except Exception as e:
            logger.exception("Failed to save screenshot: %s", e)
            self.ui_manager.notify("Screenshot failed!", UIColor.RED)
    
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
        # Store original only when needed for before/after comparison
        self.original_frame = frame
        if self.ui_manager.before_after.enabled:
            self.ui_manager.set_original_frame(frame)

        # Detect faces
        faces = self.face_detector.detect(frame)
        face_detected = len(faces) > 0

        # Process the frame
        processed = frame.copy()

        if face_detected:
            face = faces[0]

            # Apply face warp if active
            warp_active = self.warp_controller.get_current_mode_name().lower() != "none"
            if warp_active:
                try:
                    processed = self.warp_controller.apply(processed, face.landmarks)
                    warped_faces = self.face_detector.detect(processed)
                    if warped_faces:
                        face = warped_faces[0]
                except Exception as e:
                    logger.warning("Face warp error: %s", e)

            # Apply overlays
            try:
                processed = self.overlay_controller.apply(processed, face.landmarks)
            except Exception as e:
                logger.warning("Overlay error: %s", e)

        # Apply image filter before landmarks so landmark lines stay crisp
        try:
            processed = self.filter_manager.apply(processed)
        except Exception as e:
            logger.warning("Filter error: %s", e)

        if face_detected and self.show_landmarks:
            try:
                processed = self.face_detector.draw_landmarks(
                    processed, face,
                    draw_mesh=False,
                    draw_contours=True
                )
            except Exception as e:
                logger.warning("Landmark draw error: %s", e)
        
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
        
        # Create window and register mouse callback
        cv2.namedWindow(self.WINDOW_NAME, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(self.WINDOW_NAME, self.DEFAULT_WIDTH, self.DEFAULT_HEIGHT)
        cv2.setMouseCallback(self.WINDOW_NAME, self._on_mouse)
        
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
