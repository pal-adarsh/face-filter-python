"""
UI Module
=========
User interface components for the face filter application.
Handles on-screen display, keyboard controls, and status overlays.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass, field
from enum import Enum
import time


class UIColor:
    """Predefined colors for UI elements (BGR format)."""
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GREEN = (0, 255, 0)
    RED = (0, 0, 255)
    BLUE = (255, 0, 0)
    YELLOW = (0, 255, 255)
    CYAN = (255, 255, 0)
    MAGENTA = (255, 0, 255)
    ORANGE = (0, 165, 255)
    GRAY = (128, 128, 128)
    DARK_GRAY = (64, 64, 64)
    LIGHT_GRAY = (192, 192, 192)
    
    # Semi-transparent overlay colors
    OVERLAY_BG = (0, 0, 0)
    OVERLAY_TEXT = (255, 255, 255)


@dataclass
class UIConfig:
    """Configuration for UI elements."""
    font: int = cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.6
    font_thickness: int = 1
    line_spacing: int = 25
    padding: int = 10
    
    # Colors
    text_color: Tuple[int, int, int] = UIColor.WHITE
    bg_color: Tuple[int, int, int] = UIColor.DARK_GRAY
    accent_color: Tuple[int, int, int] = UIColor.GREEN
    warning_color: Tuple[int, int, int] = UIColor.ORANGE
    error_color: Tuple[int, int, int] = UIColor.RED
    
    # Overlay transparency
    overlay_alpha: float = 0.6


@dataclass
class StatusInfo:
    """Status information to display."""
    fps: float = 0.0
    filter_name: str = "None"
    warp_mode: str = "None"
    warp_intensity: float = 0.0
    overlay_name: str = "None"
    face_detected: bool = False
    show_landmarks: bool = False
    show_help: bool = False


@dataclass 
class Notification:
    """Notification message with timeout."""
    message: str
    color: Tuple[int, int, int]
    start_time: float
    duration: float = 2.0


class HelpPanel:
    """
    Help panel showing keyboard controls.
    """
    
    CONTROLS = [
        ("General", [
            ("Q", "Quit application"),
            ("H", "Toggle help panel"),
            ("L", "Toggle landmarks"),
            ("S", "Save screenshot"),
            ("SPACE", "Toggle before/after"),
        ]),
        ("Filters", [
            ("F", "Next filter"),
            ("D", "Previous filter"),
            ("1-9", "Select filter directly"),
        ]),
        ("Face Warp", [
            ("W", "Next warp mode"),
            ("E", "Previous warp mode"),
            ("+/-", "Adjust intensity"),
            ("R", "Reset warp"),
        ]),
        ("Overlays", [
            ("O", "Next overlay"),
            ("I", "Previous overlay"),
        ]),
    ]
    
    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.visible = False
        
    def toggle(self):
        """Toggle help panel visibility."""
        self.visible = not self.visible
        
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw help panel on frame."""
        if not self.visible:
            return frame
        
        h, w = frame.shape[:2]
        output = frame.copy()
        
        # Calculate panel dimensions
        panel_width = 350
        panel_height = 450
        x = (w - panel_width) // 2
        y = (h - panel_height) // 2
        
        # Draw semi-transparent background
        overlay = output.copy()
        cv2.rectangle(
            overlay, 
            (x, y), (x + panel_width, y + panel_height),
            self.config.bg_color, -1
        )
        cv2.addWeighted(
            overlay, self.config.overlay_alpha,
            output, 1 - self.config.overlay_alpha,
            0, output
        )
        
        # Draw border
        cv2.rectangle(
            output,
            (x, y), (x + panel_width, y + panel_height),
            self.config.accent_color, 2
        )
        
        # Draw title
        title = "KEYBOARD CONTROLS"
        cv2.putText(
            output, title,
            (x + 20, y + 35),
            self.config.font, 0.8,
            self.config.accent_color, 2
        )
        
        # Draw controls
        current_y = y + 70
        
        for section_name, controls in self.CONTROLS:
            # Section header
            cv2.putText(
                output, section_name,
                (x + 15, current_y),
                self.config.font, 0.6,
                self.config.accent_color, 1
            )
            current_y += 25
            
            # Control items
            for key, description in controls:
                # Key
                cv2.putText(
                    output, f"[{key}]",
                    (x + 25, current_y),
                    self.config.font, 0.5,
                    UIColor.YELLOW, 1
                )
                # Description
                cv2.putText(
                    output, description,
                    (x + 100, current_y),
                    self.config.font, 0.5,
                    self.config.text_color, 1
                )
                current_y += 22
            
            current_y += 10
        
        # Press H to close
        cv2.putText(
            output, "Press H to close",
            (x + panel_width // 2 - 60, y + panel_height - 15),
            self.config.font, 0.5,
            self.config.text_color, 1
        )
        
        return output


class StatusBar:
    """
    Status bar showing current settings and FPS.
    """
    
    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        
    def draw(
        self, 
        frame: np.ndarray, 
        status: StatusInfo
    ) -> np.ndarray:
        """Draw enhanced status bar with better visual feedback."""
        output = frame.copy()
        h, w = frame.shape[:2]
        
        # Top status bar with gradient effect
        bar_height = 90
        
        # Create gradient background
        overlay = output.copy()
        for i in range(bar_height):
            alpha = 0.9 - (i / bar_height) * 0.3
            cv2.rectangle(overlay, (0, i), (w, i+1), self.config.bg_color, -1)
        cv2.addWeighted(
            overlay, self.config.overlay_alpha * 0.75,
            output, 1 - self.config.overlay_alpha * 0.75,
            0, output
        )
        
        # Accent line at bottom
        cv2.line(output, (0, bar_height-1), (w, bar_height-1), self.config.accent_color, 2)
        
        # FPS counter with dynamic color and indicator
        fps_color = (
            self.config.accent_color if status.fps >= 25 
            else self.config.warning_color if status.fps >= 15 
            else self.config.error_color
        )
        fps_text = f"FPS: {status.fps:.1f}"
        cv2.putText(
            output, fps_text,
            (15, 28),
            self.config.font, 0.7,
            fps_color, 2
        )
        
        # FPS indicator dot
        fps_indicator_color = fps_color if status.fps >= 20 else self.config.error_color
        cv2.circle(output, (145, 22), 6, fps_indicator_color, -1)
        cv2.circle(output, (145, 22), 6, UIColor.WHITE, 1)
        
        # Face detection status with icon
        face_status = "● FACE DETECTED" if status.face_detected else "○ SEARCHING..."
        face_color = self.config.accent_color if status.face_detected else self.config.warning_color
        cv2.putText(
            output, face_status,
            (180, 28),
            self.config.font, 0.6,
            face_color, 2
        )
        
        # Active effects section
        effects_y = 52
        cv2.putText(
            output, "ACTIVE EFFECTS",
            (15, effects_y),
            self.config.font, 0.45,
            self.config.accent_color, 1
        )
        
        # Filter with icon
        filter_active = status.filter_name.lower() != "none"
        filter_color = UIColor.YELLOW if filter_active else self.config.text_color
        cv2.putText(
            output, f"[F] {status.filter_name}",
            (15, effects_y + 22),
            self.config.font, 0.5,
            filter_color, 1
        )
        
        # Warp with intensity bar
        warp_text = f"[W] {status.warp_mode}"
        warp_active = status.warp_mode.lower() != "none"
        warp_color = UIColor.GREEN if warp_active else self.config.text_color
        cv2.putText(
            output, warp_text,
            (200, effects_y + 22),
            self.config.font, 0.5,
            warp_color, 1
        )
        
        # Intensity mini-bar
        if warp_active:
            bar_x = 200
            bar_y = effects_y + 28
            bar_width = 80
            bar_height = 4
            cv2.rectangle(output, (bar_x, bar_y), (bar_x + bar_width, bar_y + bar_height),
                        UIColor.DARK_GRAY, -1)
            fill_w = int(bar_width * status.warp_intensity)
            cv2.rectangle(output, (bar_x, bar_y), (bar_x + fill_w, bar_y + bar_height),
                        UIColor.GREEN, -1)
        
        # Overlay
        overlay_text = f"[O] {status.overlay_name}"
        overlay_active = status.overlay_name.lower() != "none"
        overlay_color = UIColor.MAGENTA if overlay_active else self.config.text_color
        cv2.putText(
            output, overlay_text,
            (420, effects_y + 22),
            self.config.font, 0.5,
            overlay_color, 1
        )
        
        # Special indicators
        indicator_x = w - 200
        
        if status.show_landmarks:
            cv2.putText(
                output, "[L] LANDMARKS",
                (indicator_x, 28),
                self.config.font, 0.5,
                UIColor.YELLOW, 1
            )
        
        # Help hint with icon
        cv2.putText(
            output, "[H] HELP",
            (w - 100, 28),
            self.config.font, 0.55,
            self.config.accent_color, 2
        )
        
        return output


class IntensitySlider:
    """
    Visual slider for warp intensity.
    """
    
    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        
    def draw(
        self, 
        frame: np.ndarray, 
        intensity: float,
        x: int = 10,
        y: int = None,
        width: int = 220,
        height: int = 25
    ) -> np.ndarray:
        """Draw enhanced intensity slider with gradient effect."""
        output = frame.copy()
        h, w = frame.shape[:2]
        
        if y is None:
            y = h - 55
        
        # Background with border
        cv2.rectangle(
            output, 
            (x, y), (x + width, y + height),
            UIColor.DARK_GRAY, -1
        )
        cv2.rectangle(
            output,
            (x, y), (x + width, y + height),
            UIColor.LIGHT_GRAY, 2
        )
        
        # Fill with gradient based on intensity
        fill_width = int(width * intensity)
        if fill_width > 0:
            for i in range(fill_width):
                # Gradient from green to yellow to red
                ratio = i / width
                if ratio < 0.5:
                    color = (
                        0,
                        int(255 * (1 - ratio * 2)),
                        int(255 * ratio * 2)
                    )
                else:
                    color = (
                        0,
                        int(255 * (1 - (ratio - 0.5) * 2)),
                        255
                    )
                cv2.rectangle(
                    output,
                    (x + i, y + 2), (x + i + 1, y + height - 2),
                    color, -1
                )
        
        # Add tick marks
        for tick in range(0, 101, 25):
            tick_x = x + int(width * tick / 100)
            cv2.line(
                output,
                (tick_x, y + height), (tick_x, y + height + 5),
                UIColor.LIGHT_GRAY, 1
            )
        
        # Label with better styling
        label_text = f"INTENSITY: {intensity:.0%}"
        cv2.putText(
            output, label_text,
            (x, y - 8),
            self.config.font, 0.55,
            UIColor.YELLOW, 2
        )
        
        # Current value marker
        marker_x = x + fill_width
        cv2.circle(output, (marker_x, y + height // 2), 8, UIColor.YELLOW, -1)
        cv2.circle(output, (marker_x, y + height // 2), 8, UIColor.WHITE, 2)
        
        return output


class NotificationManager:
    """
    Manages on-screen notifications.
    """
    
    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.notifications: List[Notification] = []
        
    def add(
        self, 
        message: str, 
        color: Tuple[int, int, int] = None,
        duration: float = 2.0
    ):
        """Add a notification."""
        self.notifications.append(Notification(
            message=message,
            color=color or self.config.text_color,
            start_time=time.time(),
            duration=duration
        ))
    
    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw active notifications with smooth animations."""
        output = frame.copy()
        h, w = frame.shape[:2]
        current_time = time.time()
        
        # Remove expired notifications
        self.notifications = [
            n for n in self.notifications
            if current_time - n.start_time < n.duration
        ]
        
        # Draw notifications
        y_offset = h - 120
        
        for notif in reversed(self.notifications):
            elapsed = current_time - notif.start_time
            
            # Smooth fade in/out with slide animation
            alpha = 1.0
            slide_offset = 0
            
            if elapsed < 0.3:
                # Fade in + slide up
                alpha = elapsed / 0.3
                slide_offset = int(20 * (1 - alpha))
            elif elapsed > notif.duration - 0.5:
                # Fade out + slide down
                alpha = (notif.duration - elapsed) / 0.5
                slide_offset = int(10 * (1 - alpha))
            
            # Calculate position (center)
            text_size = cv2.getTextSize(
                notif.message, 
                self.config.font, 
                0.75, 2
            )[0]
            x = (w - text_size[0]) // 2
            current_y = y_offset + slide_offset
            
            # Draw rounded background with shadow
            padding = 15
            shadow_offset = 3
            
            # Shadow
            cv2.rectangle(
                output,
                (x - padding + shadow_offset, current_y - text_size[1] - padding + shadow_offset),
                (x + text_size[0] + padding + shadow_offset, current_y + padding + shadow_offset),
                (0, 0, 0), -1
            )
            
            # Background
            overlay = output.copy()
            cv2.rectangle(
                overlay,
                (x - padding, current_y - text_size[1] - padding),
                (x + text_size[0] + padding, current_y + padding),
                self.config.bg_color, -1
            )
            cv2.addWeighted(
                overlay, alpha * 0.85,
                output, 1 - alpha * 0.85,
                0, output
            )
            
            # Border with accent color
            cv2.rectangle(
                output,
                (x - padding, current_y - text_size[1] - padding),
                (x + text_size[0] + padding, current_y + padding),
                notif.color, 2
            )
            
            # Text with glow effect
            color = tuple(int(c * alpha) for c in notif.color)
            # Glow
            for offset in [(0, 1), (1, 0), (0, -1), (-1, 0)]:
                glow_color = tuple(int(c * alpha * 0.3) for c in notif.color)
                cv2.putText(
                    output, notif.message,
                    (x + offset[0], current_y + offset[1]),
                    self.config.font, 0.75,
                    glow_color, 2
                )
            # Main text
            cv2.putText(
                output, notif.message,
                (x, current_y),
                self.config.font, 0.75,
                color, 2
            )
            
            y_offset -= 60
        
        return output


class BeforeAfterView:
    """
    Shows before/after comparison view.
    """
    
    def __init__(self):
        self.enabled = False
        self.original_frame = None
        
    def toggle(self):
        """Toggle before/after view."""
        self.enabled = not self.enabled
        
    def set_original(self, frame: np.ndarray):
        """Store original frame for comparison."""
        self.original_frame = frame.copy()
        
    def draw(
        self, 
        processed_frame: np.ndarray,
        mode: str = 'split'  # 'split' or 'side_by_side'
    ) -> np.ndarray:
        """Draw comparison view."""
        if not self.enabled or self.original_frame is None:
            return processed_frame
        
        h, w = processed_frame.shape[:2]
        
        if mode == 'split':
            # Split view (left: original, right: processed)
            output = processed_frame.copy()
            output[:, :w//2] = self.original_frame[:, :w//2]
            
            # Draw dividing line
            cv2.line(output, (w//2, 0), (w//2, h), UIColor.WHITE, 2)
            
            # Labels
            cv2.putText(
                output, "ORIGINAL",
                (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                UIColor.WHITE, 2
            )
            cv2.putText(
                output, "PROCESSED",
                (w//2 + 10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                UIColor.WHITE, 2
            )
            
            return output
        else:
            # Side by side
            output = np.hstack([self.original_frame, processed_frame])
            return cv2.resize(output, (w, h))


class UIManager:
    """
    Main UI manager that coordinates all UI components.
    """
    
    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        
        # UI Components
        self.status_bar = StatusBar(self.config)
        self.help_panel = HelpPanel(self.config)
        self.intensity_slider = IntensitySlider(self.config)
        self.notifications = NotificationManager(self.config)
        self.before_after = BeforeAfterView()
        
        # Current status
        self.status = StatusInfo()
        
    def update_status(self, **kwargs):
        """Update status information."""
        for key, value in kwargs.items():
            if hasattr(self.status, key):
                setattr(self.status, key, value)
    
    def toggle_help(self):
        """Toggle help panel."""
        self.help_panel.toggle()
        
    def toggle_before_after(self):
        """Toggle before/after comparison."""
        self.before_after.toggle()
        
    def notify(self, message: str, color: Tuple[int, int, int] = None):
        """Show notification."""
        self.notifications.add(message, color)
    
    def draw(
        self, 
        frame: np.ndarray,
        show_slider: bool = True
    ) -> np.ndarray:
        """Draw all UI elements."""
        output = frame.copy()
        
        # Before/after comparison
        if self.before_after.enabled:
            output = self.before_after.draw(output)
        
        # Status bar
        output = self.status_bar.draw(output, self.status)
        
        # Intensity slider (if warp active)
        if show_slider and self.status.warp_mode.lower() != "none":
            output = self.intensity_slider.draw(
                output, 
                self.status.warp_intensity
            )
        
        # Notifications
        output = self.notifications.draw(output)
        
        # Help panel (drawn last, on top)
        output = self.help_panel.draw(output)
        
        return output
    
    def set_original_frame(self, frame: np.ndarray):
        """Store original frame for comparison."""
        self.before_after.set_original(frame)


class KeyboardHandler:
    """
    Handles keyboard input and maps keys to actions.
    """
    
    def __init__(self):
        self.key_handlers: Dict[int, Callable] = {}
        
    def register(self, key: str, handler: Callable):
        """Register a key handler."""
        if len(key) == 1:
            self.key_handlers[ord(key.lower())] = handler
            self.key_handlers[ord(key.upper())] = handler
        else:
            # Special keys
            special_keys = {
                'SPACE': 32,
                'ENTER': 13,
                'ESC': 27,
                'TAB': 9,
                'UP': 82,
                'DOWN': 84,
                'LEFT': 81,
                'RIGHT': 83,
            }
            if key.upper() in special_keys:
                self.key_handlers[special_keys[key.upper()]] = handler
    
    def handle(self, key: int) -> bool:
        """
        Handle a key press.
        
        Returns:
            True if key was handled, False otherwise
        """
        if key in self.key_handlers:
            self.key_handlers[key]()
            return True
        return False


if __name__ == "__main__":
    # Test UI module
    print("Testing UI module...")
    
    import cv2
    
    cap = cv2.VideoCapture(0)
    ui_manager = UIManager()
    
    # Simulate some status
    ui_manager.update_status(
        fps=30.0,
        filter_name="Sepia",
        warp_mode="Slim",
        warp_intensity=0.5,
        overlay_name="Sunglasses",
        face_detected=True
    )
    
    print("\nControls:")
    print("  H - Toggle help")
    print("  N - Show notification")
    print("  SPACE - Toggle before/after")
    print("  Q - Quit")
    
    frame_count = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame = cv2.flip(frame, 1)
        
        # Store original for comparison
        if frame_count % 30 == 0:
            ui_manager.set_original_frame(frame)
        
        # Simulate FPS variation
        ui_manager.update_status(fps=25 + np.random.randn() * 3)
        
        # Draw UI
        output = ui_manager.draw(frame)
        
        cv2.imshow("UI Test", output)
        
        key = cv2.waitKey(1) & 0xFF
        
        if key == ord('q'):
            break
        elif key == ord('h'):
            ui_manager.toggle_help()
        elif key == ord('n'):
            ui_manager.notify("Test notification!", UIColor.GREEN)
        elif key == 32:  # SPACE
            ui_manager.toggle_before_after()
        
        frame_count += 1
    
    cap.release()
    cv2.destroyAllWindows()
    print("UI test complete")
