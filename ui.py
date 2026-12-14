"""
UI Module
=========
User interface components for the face filter application.
Handles on-screen display, interactive mouse controls, keyboard controls,
and status overlays with a modern glassmorphic HUD.
"""

import cv2
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable, Any
from dataclasses import dataclass
import time


class UIColor:
    """Predefined colors for UI elements (BGR format)."""
    WHITE = (255, 255, 255)
    BLACK = (0, 0, 0)
    GREEN = (80, 230, 120)
    RED = (80, 80, 255)
    BLUE = (255, 160, 60)
    YELLOW = (80, 225, 255)
    CYAN = (255, 215, 70)
    MAGENTA = (235, 110, 255)
    ORANGE = (60, 175, 255)
    GRAY = (140, 140, 150)
    DARK_GRAY = (32, 34, 42)
    PANEL_BG = (22, 24, 30)
    BORDER = (75, 80, 95)
    LIGHT_GRAY = (200, 205, 215)

    # Semi-transparent overlay colors
    OVERLAY_BG = (0, 0, 0)
    OVERLAY_TEXT = (255, 255, 255)


def draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 10,
    thickness: int = -1,
) -> None:
    """Draw a rounded rectangle with anti-aliased edges."""
    x1, y1 = pt1
    x2, y2 = pt2
    if x2 <= x1 or y2 <= y1:
        return

    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        cv2.circle(img, (x1 + r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y1 + r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x1 + r, y2 - r), r, color, -1, cv2.LINE_AA)
        cv2.circle(img, (x2 - r, y2 - r), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def blend_roi_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    alpha: float,
    radius: int = 10,
) -> None:
    """Alpha-blend a rounded rectangle using only the local ROI (avoids full-frame copy)."""
    fh, fw = img.shape[:2]
    x1 = max(0, pt1[0])
    y1 = max(0, pt1[1])
    x2 = min(fw, pt2[0])
    y2 = min(fh, pt2[1])
    if x2 <= x1 or y2 <= y1:
        return

    roi = img[y1:y2, x1:x2]
    overlay = roi.copy()
    draw_rounded_rect(overlay, (0, 0), (x2 - x1, y2 - y1), color, radius=radius, thickness=-1)
    cv2.addWeighted(overlay, alpha, roi, 1.0 - alpha, 0, roi)


@dataclass
class UIConfig:
    """Configuration for UI elements."""
    font: int = cv2.FONT_HERSHEY_SIMPLEX
    font_scale: float = 0.55
    font_thickness: int = 1
    line_spacing: int = 24
    padding: int = 10

    # Colors
    text_color: Tuple[int, int, int] = UIColor.WHITE
    bg_color: Tuple[int, int, int] = UIColor.PANEL_BG
    accent_color: Tuple[int, int, int] = UIColor.CYAN
    warning_color: Tuple[int, int, int] = UIColor.ORANGE
    error_color: Tuple[int, int, int] = UIColor.RED

    # Overlay transparency
    overlay_alpha: float = 0.72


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
    duration: float = 1.8


class HelpPanel:
    """Help panel showing keyboard & mouse controls."""

    CONTROLS = [
        ("General", [
            ("Q / ESC", "Quit application"),
            ("H", "Toggle help panel"),
            ("L", "Toggle face landmarks"),
            ("S", "Save screenshot"),
            ("SPACE", "Toggle before / after split"),
        ]),
        ("Filters", [
            ("F / D", "Next / previous filter"),
            ("1 - 9", "Select filter directly"),
        ]),
        ("Face Warp", [
            ("W / E", "Next / previous warp mode"),
            ("+ / -", "Adjust warp intensity"),
            ("R", "Reset warp"),
        ]),
        ("Overlays & Mouse", [
            ("O / I", "Next / previous overlay"),
            ("C", "Clear / reset all effects"),
            ("TAB", "Hide / show HUD"),
            ("CLICK", "Click dock or preset chips"),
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

        panel_w = min(410, w - 40)
        panel_h = min(470, h - 80)
        x = (w - panel_w) // 2
        y = (h - panel_h) // 2

        # Glassmorphic card background (ROI blend)
        blend_roi_rounded_rect(output, (x, y), (x + panel_w, y + panel_h), self.config.bg_color, 0.88, radius=14)
        draw_rounded_rect(output, (x, y), (x + panel_w, y + panel_h), self.config.accent_color, radius=14, thickness=2)

        cv2.putText(
            output, "CONTROLS & SHORTCUTS",
            (x + 22, y + 36),
            self.config.font, 0.7,
            self.config.accent_color, 2, cv2.LINE_AA
        )
        cv2.line(output, (x + 20, y + 48), (x + panel_w - 20, y + 48), UIColor.BORDER, 1)

        current_y = y + 74
        for section_name, controls in self.CONTROLS:
            cv2.putText(
                output, section_name.upper(),
                (x + 22, current_y),
                self.config.font, 0.45,
                UIColor.GRAY, 1, cv2.LINE_AA
            )
            current_y += 22

            for key, description in controls:
                cv2.putText(
                    output, key,
                    (x + 28, current_y),
                    self.config.font, 0.48,
                    UIColor.YELLOW, 1, cv2.LINE_AA
                )
                cv2.putText(
                    output, description,
                    (x + 125, current_y),
                    self.config.font, 0.48,
                    self.config.text_color, 1, cv2.LINE_AA
                )
                current_y += 21
            current_y += 8

        hint = "Press [H] or click Help to close"
        hint_w = cv2.getTextSize(hint, self.config.font, 0.46, 1)[0][0]
        cv2.putText(
            output, hint,
            (x + (panel_w - hint_w) // 2, y + panel_h - 16),
            self.config.font, 0.46,
            UIColor.LIGHT_GRAY, 1, cv2.LINE_AA
        )

        return output


class StatusBar:
    """Compact glassmorphic top status bar."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()

    def _draw_pill(
        self,
        frame: np.ndarray,
        x: int,
        y: int,
        text: str,
        border_color: Tuple[int, int, int],
        text_color: Tuple[int, int, int],
        dot_color: Optional[Tuple[int, int, int]] = None,
    ) -> int:
        """Draw a status pill and return its right edge x."""
        font = self.config.font
        scale = 0.46
        tw, th = cv2.getTextSize(text, font, scale, 1)[0]
        pad_x = 12
        dot_w = 14 if dot_color is not None else 0
        pill_w = tw + pad_x * 2 + dot_w
        pill_h = 28

        draw_rounded_rect(frame, (x, y), (x + pill_w, y + pill_h), UIColor.DARK_GRAY, radius=14, thickness=-1)
        draw_rounded_rect(frame, (x, y), (x + pill_w, y + pill_h), border_color, radius=14, thickness=1)

        tx = x + pad_x
        if dot_color is not None:
            cv2.circle(frame, (tx + 3, y + pill_h // 2), 4, dot_color, -1, cv2.LINE_AA)
            tx += dot_w

        cv2.putText(frame, text, (tx, y + 19), font, scale, text_color, 1, cv2.LINE_AA)
        return x + pill_w

    def draw(self, frame: np.ndarray, status: StatusInfo) -> np.ndarray:
        """Draw sleek top status bar."""
        output = frame.copy()
        h, w = frame.shape[:2]
        bar_h = 48

        roi = output[0:bar_h, 0:w]
        bar_bg = np.full_like(roi, self.config.bg_color)
        cv2.addWeighted(bar_bg, 0.72, roi, 0.28, 0, roi)
        cv2.line(output, (0, bar_h - 1), (w, bar_h - 1), UIColor.BORDER, 1)

        fps_color = (
            UIColor.GREEN if status.fps >= 24
            else UIColor.ORANGE if status.fps >= 14
            else UIColor.RED
        )
        cur_x = 14
        cur_x = self._draw_pill(
            output, cur_x, 10,
            f"{status.fps:.0f} FPS",
            UIColor.BORDER, UIColor.WHITE, dot_color=fps_color
        ) + 10

        face_text = "FACE LOCKED" if status.face_detected else "NO FACE"
        face_col = UIColor.GREEN if status.face_detected else UIColor.ORANGE
        cur_x = self._draw_pill(
            output, cur_x, 10,
            face_text,
            face_col if status.face_detected else UIColor.BORDER,
            face_col, dot_color=face_col
        ) + 14

        # Active status badges on right side
        right_x = w - 14
        badges = []
        if status.show_landmarks:
            badges.append(("MESH ON", UIColor.YELLOW))
        if status.overlay_name.lower() != "none":
            badges.append((f"Overlay: {status.overlay_name}", UIColor.MAGENTA))
        if status.warp_mode.lower() != "none":
            badges.append((f"Warp: {status.warp_mode} {status.warp_intensity:.0%}", UIColor.GREEN))
        if status.filter_name.lower() != "none":
            badges.append((f"Filter: {status.filter_name}", UIColor.CYAN))

        for label, col in badges:
            tw = cv2.getTextSize(label, self.config.font, 0.46, 1)[0][0]
            pw = tw + 24
            if right_x - pw > cur_x + 10:
                right_x -= pw
                self._draw_pill(output, right_x, 10, label, col, col)
                right_x -= 8

        return output


class IntensitySlider:
    """Interactive visual slider for warp intensity."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.bounds: Optional[Tuple[int, int, int, int]] = None  # (x, y, w, h)

    def hit_test(self, mx: int, my: int) -> Optional[float]:
        """Return new intensity [0.0, 1.0] if (mx, my) is on the slider."""
        if self.bounds is None:
            return None
        x, y, w, h = self.bounds
        # Generous vertical hit area
        if x - 8 <= mx <= x + w + 8 and y - 16 <= my <= y + h + 16:
            return float(np.clip((mx - x) / max(1, w), 0.0, 1.0))
        return None

    def draw(
        self,
        frame: np.ndarray,
        intensity: float,
        x: int = 18,
        y: int = None,
        width: int = 210,
        height: int = 14,
    ) -> np.ndarray:
        """Draw sleek rounded intensity slider."""
        output = frame.copy()
        h, w = frame.shape[:2]
        if y is None:
            y = h - 98

        self.bounds = (x, y, width, height)

        # Card backing (ROI blend)
        blend_roi_rounded_rect(output, (x - 10, y - 28), (x + width + 10, y + height + 12), UIColor.PANEL_BG, 0.78, radius=10)
        draw_rounded_rect(output, (x - 10, y - 28), (x + width + 10, y + height + 12), UIColor.BORDER, radius=10, thickness=1)

        label_text = f"WARP INTENSITY  {intensity:.0%}"
        cv2.putText(output, label_text, (x, y - 9), self.config.font, 0.44, UIColor.GREEN, 1, cv2.LINE_AA)

        # Track
        draw_rounded_rect(output, (x, y), (x + width, y + height), UIColor.DARK_GRAY, radius=7, thickness=-1)
        fill_w = max(0, int(width * intensity))
        if fill_w > 6:
            draw_rounded_rect(output, (x, y), (x + fill_w, y + height), UIColor.GREEN, radius=7, thickness=-1)

        # Thumb
        kx = x + fill_w
        ky = y + height // 2
        cv2.circle(output, (kx, ky), 9, UIColor.WHITE, -1, cv2.LINE_AA)
        cv2.circle(output, (kx, ky), 9, UIColor.GREEN, 2, cv2.LINE_AA)

        return output


class ControlDock:
    """Interactive bottom control dock with clickable pill buttons."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.buttons: List[Tuple[Tuple[int, int, int, int], str]] = []

    def hit_test(self, mx: int, my: int) -> Optional[str]:
        """Return action string if (mx, my) clicks a dock button."""
        for (x1, y1, x2, y2), action in self.buttons:
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return action
        return None

    def draw(
        self,
        frame: np.ndarray,
        status: StatusInfo,
        mouse_pos: Tuple[int, int],
        before_after_on: bool,
    ) -> np.ndarray:
        """Draw centered interactive dock at bottom of frame."""
        output = frame.copy()
        h, w = frame.shape[:2]
        self.buttons = []

        # Build dock groups: (label, prev_action, center_action, next_action, active, accent)
        groups = [
            (f"Filter: {status.filter_name}", "filter_prev", "tray_filter", "filter_next", status.filter_name.lower() != "none", UIColor.CYAN),
            (f"Warp: {status.warp_mode}", "warp_prev", "tray_warp", "warp_next", status.warp_mode.lower() != "none", UIColor.GREEN),
            (f"Overlay: {status.overlay_name}", "overlay_prev", "tray_overlay", "overlay_next", status.overlay_name.lower() != "none", UIColor.MAGENTA),
        ]
        toggles = [
            ("Mesh", "toggle_landmarks", status.show_landmarks, UIColor.YELLOW),
            ("Split", "toggle_before_after", before_after_on, UIColor.CYAN),
            ("Reset", "reset_all", False, UIColor.RED),
            ("Snap", "screenshot", False, UIColor.GREEN),
            ("Help", "toggle_help", status.show_help, UIColor.ORANGE),
        ]

        font = self.config.font
        scale = 0.44
        btn_h = 32
        arrow_w = 24
        gap = 8

        # Compute total width
        group_widths = []
        for label, *_ in groups:
            tw = cv2.getTextSize(label, font, scale, 1)[0][0]
            group_widths.append(arrow_w + tw + 18 + arrow_w)

        toggle_widths = []
        for label, *_ in toggles:
            tw = cv2.getTextSize(label, font, scale, 1)[0][0]
            toggle_widths.append(tw + 20)

        total_w = sum(group_widths) + sum(toggle_widths) + gap * (len(groups) + len(toggles) - 1) + 24
        dock_x = max(10, (w - total_w) // 2)
        dock_y = h - 54
        dock_h = 44

        blend_roi_rounded_rect(output, (dock_x, dock_y), (dock_x + total_w, dock_y + dock_h), self.config.bg_color, 0.80, radius=14)
        draw_rounded_rect(output, (dock_x, dock_y), (dock_x + total_w, dock_y + dock_h), UIColor.BORDER, radius=14, thickness=1)

        cx = dock_x + 12
        by = dock_y + 6
        mx, my = mouse_pos

        for (label, prev_act, center_act, next_act, active, accent), gw in zip(groups, group_widths):
            border = accent if active else UIColor.BORDER
            draw_rounded_rect(output, (cx, by), (cx + gw, by + btn_h), UIColor.DARK_GRAY, radius=10, thickness=-1)
            draw_rounded_rect(output, (cx, by), (cx + gw, by + btn_h), border, radius=10, thickness=1)

            # Prev arrow zone
            p_rect = (cx, by, cx + arrow_w, by + btn_h)
            n_rect = (cx + gw - arrow_w, by, cx + gw, by + btn_h)
            self.buttons.append((p_rect, prev_act))
            self.buttons.append((n_rect, next_act))

            p_col = accent if (p_rect[0] <= mx <= p_rect[2] and p_rect[1] <= my <= p_rect[3]) else UIColor.LIGHT_GRAY
            n_col = accent if (n_rect[0] <= mx <= n_rect[2] and n_rect[1] <= my <= n_rect[3]) else UIColor.LIGHT_GRAY

            cv2.putText(output, "<", (cx + 7, by + 21), font, 0.48, p_col, 1, cv2.LINE_AA)
            cv2.putText(output, ">", (cx + gw - arrow_w + 7, by + 21), font, 0.48, n_col, 1, cv2.LINE_AA)

            # Center label (clicking opens/closes preset chip tray)
            c_rect = (cx + arrow_w, by, cx + gw - arrow_w, by + btn_h)
            self.buttons.append((c_rect, center_act))
            lbl_col = accent if active else UIColor.WHITE
            cv2.putText(output, label, (cx + arrow_w + 8, by + 21), font, scale, lbl_col, 1, cv2.LINE_AA)

            cx += gw + gap

        for (label, action, active, accent), tw in zip(toggles, toggle_widths):
            rect = (cx, by, cx + tw, by + btn_h)
            hovered = rect[0] <= mx <= rect[2] and rect[1] <= my <= rect[3]
            self.buttons.append((rect, action))

            bg = accent if active else (UIColor.BORDER if hovered else UIColor.DARK_GRAY)
            fg = UIColor.BLACK if active else UIColor.WHITE
            border = accent if (active or hovered) else UIColor.BORDER

            draw_rounded_rect(output, (cx, by), (cx + tw, by + btn_h), bg, radius=10, thickness=-1)
            draw_rounded_rect(output, (cx, by), (cx + tw, by + btn_h), border, radius=10, thickness=1)
            cv2.putText(output, label, (cx + 10, by + 21), font, scale, fg, 1, cv2.LINE_AA)
            cx += tw + gap

        return output


class NotificationManager:
    """Manages on-screen toast notifications."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.notifications: List[Notification] = []

    def add(
        self,
        message: str,
        color: Tuple[int, int, int] = None,
        duration: float = 1.8,
    ):
        """Add a notification (replaces oldest if > 2 active)."""
        self.notifications.append(Notification(
            message=message,
            color=color or self.config.text_color,
            start_time=time.time(),
            duration=duration,
        ))
        if len(self.notifications) > 2:
            self.notifications.pop(0)

    def draw(self, frame: np.ndarray) -> np.ndarray:
        """Draw active toast notifications near top-center."""
        output = frame.copy()
        h, w = frame.shape[:2]
        current_time = time.time()

        self.notifications = [
            n for n in self.notifications
            if current_time - n.start_time < n.duration
        ]

        y_offset = 88
        for notif in reversed(self.notifications):
            elapsed = current_time - notif.start_time
            alpha = 1.0
            slide_offset = 0

            if elapsed < 0.2:
                alpha = elapsed / 0.2
                slide_offset = int(-12 * (1 - alpha))
            elif elapsed > notif.duration - 0.4:
                alpha = (notif.duration - elapsed) / 0.4
                slide_offset = int(-8 * (1 - alpha))

            alpha = max(0.0, min(1.0, alpha))
            text_size = cv2.getTextSize(notif.message, self.config.font, 0.56, 1)[0]
            x = (w - text_size[0]) // 2
            cy = y_offset + slide_offset

            pad_x, pad_y = 16, 10
            blend_roi_rounded_rect(
                output,
                (x - pad_x, cy - text_size[1] - pad_y),
                (x + text_size[0] + pad_x, cy + pad_y),
                self.config.bg_color, alpha * 0.85, radius=12
            )
            draw_rounded_rect(
                output,
                (x - pad_x, cy - text_size[1] - pad_y),
                (x + text_size[0] + pad_x, cy + pad_y),
                notif.color, radius=12, thickness=1
            )
            cv2.putText(
                output, notif.message,
                (x, cy),
                self.config.font, 0.56,
                notif.color, 1, cv2.LINE_AA
            )
            y_offset += 44

        return output


class BeforeAfterView:
    """Shows interactive before/after comparison view."""

    def __init__(self):
        self.enabled = False
        self.original_frame = None
        self.split_ratio = 0.5

    def toggle(self):
        """Toggle before/after view."""
        self.enabled = not self.enabled

    def set_original(self, frame: np.ndarray):
        """Store original frame for comparison."""
        self.original_frame = frame.copy()

    def set_split_from_x(self, mx: int, width: int):
        """Update split divider position from mouse x."""
        self.split_ratio = float(np.clip(mx / max(1, width), 0.1, 0.9))

    def is_near_divider(self, mx: int, width: int) -> bool:
        """Check if mouse is near the split divider."""
        if not self.enabled:
            return False
        return abs(mx - int(width * self.split_ratio)) <= 16

    def draw(self, processed_frame: np.ndarray, mode: str = 'split') -> np.ndarray:
        """Draw comparison view."""
        if not self.enabled or self.original_frame is None:
            return processed_frame

        h, w = processed_frame.shape[:2]
        if mode == 'split':
            split_x = int(w * self.split_ratio)
            output = processed_frame.copy()
            output[:, :split_x] = self.original_frame[:, :split_x]

            cv2.line(output, (split_x, 48), (split_x, h - 54), UIColor.WHITE, 2, cv2.LINE_AA)
            # Handle pill
            cy = h // 2
            cv2.circle(output, (split_x, cy), 14, UIColor.PANEL_BG, -1, cv2.LINE_AA)
            cv2.circle(output, (split_x, cy), 14, UIColor.CYAN, 2, cv2.LINE_AA)
            cv2.putText(output, "<>", (split_x - 10, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, UIColor.WHITE, 1, cv2.LINE_AA)

            cv2.putText(output, "ORIGINAL", (16, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, UIColor.LIGHT_GRAY, 1, cv2.LINE_AA)
            cv2.putText(output, "FILTERED", (split_x + 12, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.5, UIColor.CYAN, 1, cv2.LINE_AA)
            return output
        else:
            output = np.hstack([self.original_frame, processed_frame])
            return cv2.resize(output, (w, h))


class PresetTray:
    """Expandable horizontal chip tray for one-click preset selection."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()
        self.active_category: Optional[str] = None  # 'filter' | 'warp' | 'overlay' | None
        self.items: Dict[str, List[Tuple[str, Any]]] = {}
        self.chips: List[Tuple[Tuple[int, int, int, int], str, Any]] = []

    def set_items(self, category: str, items: List[Tuple[str, Any]]):
        """Register selectable (label, value) pairs for a category."""
        self.items[category] = items

    def toggle_category(self, category: str):
        """Open or close the tray for a category."""
        self.active_category = None if self.active_category == category else category

    def close(self):
        """Close the tray."""
        self.active_category = None

    def hit_test(self, mx: int, my: int) -> Optional[Tuple[str, Any]]:
        """Return (action, value) if a preset chip was clicked."""
        if not self.active_category:
            return None
        for (x1, y1, x2, y2), action, val in self.chips:
            if x1 <= mx <= x2 and y1 <= my <= y2:
                return (action, val)
        return None

    def draw(
        self,
        frame: np.ndarray,
        status: StatusInfo,
        mouse_pos: Tuple[int, int],
    ) -> np.ndarray:
        """Draw the preset chip strip above the bottom dock."""
        self.chips = []
        if not self.active_category or self.active_category not in self.items:
            return frame

        output = frame.copy()
        h, w = frame.shape[:2]
        entries = self.items[self.active_category]
        if not entries:
            return output

        accent_map = {
            "filter": UIColor.CYAN,
            "warp": UIColor.GREEN,
            "overlay": UIColor.MAGENTA,
        }
        current_map = {
            "filter": status.filter_name.lower(),
            "warp": status.warp_mode.lower(),
            "overlay": status.overlay_name.lower(),
        }
        action_map = {
            "filter": "set_filter",
            "warp": "set_warp",
            "overlay": "set_overlay",
        }

        accent = accent_map.get(self.active_category, UIColor.CYAN)
        current_name = current_map.get(self.active_category, "")
        action_name = action_map[self.active_category]

        font = self.config.font
        scale = 0.43
        chip_h = 28
        gap = 8
        row_pad = 12

        # Measure chips and wrap into 1 or 2 centered rows if needed
        max_row_w = min(w - 40, 1120)
        rows: List[List[Tuple[str, Any, int]]] = [[]]
        cur_w = 0
        for label, val in entries:
            cw = cv2.getTextSize(label, font, scale, 1)[0][0] + 20
            if rows[-1] and cur_w + cw + gap > max_row_w:
                rows.append([])
                cur_w = 0
            rows[-1].append((label, val, cw))
            cur_w += cw + gap

        tray_h = len(rows) * (chip_h + 6) + row_pad
        tray_w = min(max_row_w + 24, max(sum(c[2] for c in r) + gap * max(0, len(r) - 1) + 24 for r in rows))
        tray_x = (w - tray_w) // 2
        tray_y = h - 62 - tray_h

        blend_roi_rounded_rect(output, (tray_x, tray_y), (tray_x + tray_w, tray_y + tray_h), self.config.bg_color, 0.86, radius=12)
        draw_rounded_rect(output, (tray_x, tray_y), (tray_x + tray_w, tray_y + tray_h), accent, radius=12, thickness=1)

        mx, my = mouse_pos
        ry = tray_y + 8
        for row in rows:
            row_w = sum(c[2] for c in row) + gap * max(0, len(row) - 1)
            cx = (w - row_w) // 2
            for label, val, cw in row:
                rect = (cx, ry, cx + cw, ry + chip_h)
                is_selected = label.lower() == current_name
                is_hovered = rect[0] <= mx <= rect[2] and rect[1] <= my <= rect[3]
                self.chips.append((rect, action_name, val))

                bg = accent if is_selected else (UIColor.BORDER if is_hovered else UIColor.DARK_GRAY)
                fg = UIColor.BLACK if is_selected else UIColor.WHITE
                border = accent if (is_selected or is_hovered) else UIColor.BORDER

                draw_rounded_rect(output, (cx, ry), (cx + cw, ry + chip_h), bg, radius=14, thickness=-1)
                draw_rounded_rect(output, (cx, ry), (cx + cw, ry + chip_h), border, radius=14, thickness=1)
                cv2.putText(output, label, (cx + 10, ry + 18), font, scale, fg, 1, cv2.LINE_AA)
                cx += cw + gap
            ry += chip_h + 6

        return output


class UIManager:
    """Main UI manager that coordinates all UI components."""

    def __init__(self, config: UIConfig = None):
        self.config = config or UIConfig()

        self.status_bar = StatusBar(self.config)
        self.help_panel = HelpPanel(self.config)
        self.intensity_slider = IntensitySlider(self.config)
        self.control_dock = ControlDock(self.config)
        self.preset_tray = PresetTray(self.config)
        self.notifications = NotificationManager(self.config)
        self.before_after = BeforeAfterView()

        self.status = StatusInfo()
        self.mouse_pos: Tuple[int, int] = (-1, -1)
        self.hud_hidden: bool = False
        self._flash_until: float = 0.0
        self._show_hud_pill: Optional[Tuple[int, int, int, int]] = None

    def update_status(self, **kwargs):
        """Update status information."""
        for key, value in kwargs.items():
            if hasattr(self.status, key):
                setattr(self.status, key, value)

    def toggle_help(self):
        """Toggle help panel."""
        self.help_panel.toggle()
        self.status.show_help = self.help_panel.visible

    def toggle_before_after(self):
        """Toggle before/after comparison."""
        self.before_after.toggle()

    def toggle_hud(self):
        """Hide or show the HUD."""
        self.hud_hidden = not self.hud_hidden

    def trigger_flash(self):
        """Trigger brief camera shutter flash."""
        self._flash_until = time.time() + 0.20

    def notify(self, message: str, color: Tuple[int, int, int] = None):
        """Show notification."""
        self.notifications.add(message, color)

    def set_mouse_pos(self, x: int, y: int):
        """Update tracked mouse position for hover states."""
        self.mouse_pos = (x, y)

    def hit_test(self, x: int, y: int) -> Optional[Any]:
        """Hit-test interactive UI controls at (x, y)."""
        if self.hud_hidden:
            if self._show_hud_pill:
                x1, y1, x2, y2 = self._show_hud_pill
                if x1 <= x <= x2 and y1 <= y <= y2:
                    return "toggle_hud"
            return None

        chip_hit = self.preset_tray.hit_test(x, y)
        if chip_hit is not None:
            return chip_hit

        if self.status.warp_mode.lower() != "none":
            intensity = self.intensity_slider.hit_test(x, y)
            if intensity is not None:
                return ("set_intensity", intensity)

        dock_hit = self.control_dock.hit_test(x, y)
        if dock_hit is not None:
            return dock_hit

        return None

    def _draw_face_guide(self, frame: np.ndarray) -> np.ndarray:
        """Draw subtle corner-bracket framing guide when no face is detected."""
        h, w = frame.shape[:2]
        cx, cy = w // 2, h // 2 - 10
        gw, gh = 220, 260
        x1, y1 = cx - gw // 2, cy - gh // 2
        x2, y2 = cx + gw // 2, cy + gh // 2
        corner = 26
        col = UIColor.ORANGE

        for (px, py, dx, dy) in [
            (x1, y1, 1, 1), (x2, y1, -1, 1),
            (x1, y2, 1, -1), (x2, y2, -1, -1),
        ]:
            cv2.line(frame, (px, py), (px + dx * corner, py), col, 2, cv2.LINE_AA)
            cv2.line(frame, (px, py), (px, py + dy * corner), col, 2, cv2.LINE_AA)

        hint = "Center your face in frame"
        tw = cv2.getTextSize(hint, self.config.font, 0.5, 1)[0][0]
        cv2.putText(frame, hint, (cx - tw // 2, y2 + 28), self.config.font, 0.5, col, 1, cv2.LINE_AA)
        return frame

    def draw(self, frame: np.ndarray, show_slider: bool = True) -> np.ndarray:
        """Draw all UI elements."""
        output = frame.copy()

        if self.before_after.enabled:
            output = self.before_after.draw(output)

        if self.hud_hidden:
            w = output.shape[1]
            pill = (w - 135, 12, w - 14, 38)
            self._show_hud_pill = pill
            overlay = output.copy()
            draw_rounded_rect(overlay, (pill[0], pill[1]), (pill[2], pill[3]), self.config.bg_color, radius=13, thickness=-1)
            cv2.addWeighted(overlay, 0.72, output, 0.28, 0, output)
            draw_rounded_rect(output, (pill[0], pill[1]), (pill[2], pill[3]), UIColor.BORDER, radius=13, thickness=1)
            cv2.putText(output, "[TAB] Show UI", (pill[0] + 12, pill[1] + 18), self.config.font, 0.42, UIColor.WHITE, 1, cv2.LINE_AA)
        else:
            self._show_hud_pill = None
            if not self.status.face_detected:
                output = self._draw_face_guide(output)

            output = self.status_bar.draw(output, self.status)

            if show_slider and self.status.warp_mode.lower() != "none":
                output = self.intensity_slider.draw(output, self.status.warp_intensity)

            output = self.preset_tray.draw(output, self.status, self.mouse_pos)
            output = self.control_dock.draw(
                output, self.status, self.mouse_pos, self.before_after.enabled
            )
            output = self.notifications.draw(output)
            output = self.help_panel.draw(output)

        # Shutter flash overlay
        now = time.time()
        if now < self._flash_until:
            alpha = (self._flash_until - now) / 0.20 * 0.65
            white = np.full_like(output, 255)
            cv2.addWeighted(white, alpha, output, 1.0 - alpha, 0, output)

        return output

    def set_original_frame(self, frame: np.ndarray):
        """Store original frame for comparison."""
        self.before_after.set_original(frame)


class KeyboardHandler:
    """Handles keyboard input and maps keys to actions."""

    def __init__(self):
        self.key_handlers: Dict[int, Callable] = {}

    def register(self, key: str, handler: Callable):
        """Register a key handler."""
        if len(key) == 1:
            self.key_handlers[ord(key.lower())] = handler
            self.key_handlers[ord(key.upper())] = handler
        else:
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
        """Handle a key press."""
        if key in self.key_handlers:
            self.key_handlers[key]()
            return True
        return False
