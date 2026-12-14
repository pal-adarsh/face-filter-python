"""
Camera Module
=============
Handles webcam access, video capture, and frame management.
Provides a clean interface for real-time video processing.
"""

import cv2
import time
import threading
import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)


class Camera:
    """
    Webcam handler with optimized settings for real-time face processing.
    
    Features:
    - Configurable resolution and FPS
    - Frame rate monitoring
    - Automatic resource cleanup
    - Mirror mode support
    """
    
    def __init__(
        self,
        camera_id: int = 0,
        width: int = 1280,
        height: int = 720,
        fps: int = 30
    ):
        """
        Initialize camera with specified settings.
        
        Args:
            camera_id: Camera device index (default: 0 for primary webcam)
            width: Frame width in pixels
            height: Frame height in pixels
            fps: Target frames per second
        """
        self.camera_id = camera_id
        self.width = width
        self.height = height
        self.target_fps = fps
        
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_running = False
        
        # Threaded capture state
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._latest_frame: Optional[np.ndarray] = None
        self._latest_ret: bool = False
        self._frame_seq: int = 0
        self._last_read_seq: int = -1
        
        # FPS tracking
        self.fps_start_time = time.time()
        self.fps_frame_count = 0
        self.current_fps = 0.0
        
        # Mirror mode (flip horizontally for natural interaction)
        self.mirror_mode = True
        
    def start(self) -> bool:
        """
        Start the camera capture.
        
        Returns:
            True if camera started successfully, False otherwise
        """
        try:
            # Use DirectShow backend on Windows for better performance
            self.cap = cv2.VideoCapture(self.camera_id, cv2.CAP_DSHOW)
            
            if not self.cap.isOpened():
                # Fallback to default backend
                self.cap = cv2.VideoCapture(self.camera_id)
                
            if not self.cap.isOpened():
                print(f"Error: Could not open camera {self.camera_id}")
                return False
            
            # Prefer MJPG for higher FPS at 720p/1080p on USB webcams
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*'MJPG'))
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            self.cap.set(cv2.CAP_PROP_FPS, self.target_fps)
            
            # Reduce buffer size for lower latency
            self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            
            # Get actual resolution (may differ from requested)
            actual_width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            print(f"Camera started: {actual_width}x{actual_height}")
            
            self.is_running = True
            self.fps_start_time = time.time()
            self.fps_frame_count = 0
            
            # Grab initial frame synchronously so first read() is ready
            ret, frame = self.cap.read()
            if ret and frame is not None:
                with self._lock:
                    self._latest_ret = True
                    self._latest_frame = frame
                    self._frame_seq = 1
            
            # Start background capture thread
            self._thread = threading.Thread(target=self._capture_loop, daemon=True)
            self._thread.start()
            
            return True
            
        except Exception as e:
            logger.exception("Error starting camera: %s", e)
            print(f"Error starting camera: {e}")
            return False

    def _capture_loop(self):
        """Continuously grab latest frames in a background thread."""
        while self.is_running and self.cap is not None:
            try:
                ret, frame = self.cap.read()
                if ret and frame is not None:
                    with self._lock:
                        self._latest_ret = True
                        self._latest_frame = frame
                        self._frame_seq += 1
                else:
                    time.sleep(0.005)
            except Exception as e:
                logger.warning("Camera capture error: %s", e)
                time.sleep(0.01)

    def read(self) -> Tuple[bool, Optional[np.ndarray]]:
        """
        Read the latest frame from the camera without blocking on hardware I/O.
        
        Returns:
            Tuple of (success, frame) where frame is BGR numpy array
        """
        if self.cap is None or not self.is_running:
            return False, None

        with self._lock:
            if not self._latest_ret or self._latest_frame is None:
                return False, None
            frame = self._latest_frame.copy()
            is_new = self._frame_seq != self._last_read_seq
            self._last_read_seq = self._frame_seq

        if self.mirror_mode:
            frame = cv2.flip(frame, 1)

        if is_new:
            self._update_fps()

        return True, frame

    def _update_fps(self):
        """Update the FPS counter."""
        self.fps_frame_count += 1
        elapsed = time.time() - self.fps_start_time
        
        if elapsed >= 0.5:
            instant_fps = self.fps_frame_count / elapsed
            self.current_fps = (
                instant_fps if self.current_fps == 0.0
                else 0.4 * instant_fps + 0.6 * self.current_fps
            )
            self.fps_frame_count = 0
            self.fps_start_time = time.time()
    
    def get_fps(self) -> float:
        """Get current frames per second."""
        return self.current_fps
    
    def get_resolution(self) -> Tuple[int, int]:
        """Get current camera resolution."""
        if self.cap is None:
            return 0, 0
        return (
            int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        )
    
    def toggle_mirror(self):
        """Toggle mirror mode on/off."""
        self.mirror_mode = not self.mirror_mode
        print(f"Mirror mode: {'ON' if self.mirror_mode else 'OFF'}")
    
    def stop(self):
        """Stop the camera and release resources."""
        self.is_running = False
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
            self._thread = None
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        print("Camera stopped")
    
    def __enter__(self):
        """Context manager entry."""
        self.start()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit - ensures cleanup."""
        self.stop()


class FrameBuffer:
    """
    Frame buffer for smooth frame processing.
    Helps maintain consistent frame rate during heavy processing.
    """
    
    def __init__(self, max_size: int = 3):
        """
        Initialize frame buffer.
        
        Args:
            max_size: Maximum number of frames to buffer
        """
        self.max_size = max_size
        self.frames = []
    
    def add(self, frame: np.ndarray):
        """Add a frame to the buffer."""
        if len(self.frames) >= self.max_size:
            self.frames.pop(0)
        self.frames.append(frame.copy())
    
    def get_latest(self) -> Optional[np.ndarray]:
        """Get the most recent frame."""
        if self.frames:
            return self.frames[-1]
        return None
    
    def clear(self):
        """Clear all buffered frames."""
        self.frames.clear()


if __name__ == "__main__":
    # Test camera module
    print("Testing camera module...")
    
    with Camera() as cam:
        while True:
            ret, frame = cam.read()
            
            if not ret:
                print("Failed to read frame")
                break
            
            # Display FPS on frame
            fps_text = f"FPS: {cam.get_fps():.1f}"
            cv2.putText(
                frame, fps_text, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2
            )
            
            cv2.imshow("Camera Test", frame)
            
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('m'):
                cam.toggle_mirror()
    
    cv2.destroyAllWindows()
    print("Camera test complete")
