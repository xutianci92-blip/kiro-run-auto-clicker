# -*- coding: utf-8 -*-
from __future__ import annotations

import ctypes
import ctypes.wintypes
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image
import tkinter as tk
from tkinter import messagebox, ttk


APP_DIR = Path(__file__).resolve().parent
TEMPLATE_PATH = APP_DIR / "templates" / "run_button.png"


# Keep the UI simple. Tune only here if needed.
MATCH_THRESHOLD = 0.86
BLUE_DENSITY_THRESHOLD = 0.18
WHITE_TEXT_MIN_PIXELS = 4
CONSECUTIVE_REQUIRED = 2
INTERVAL_SECONDS = 0.12
COOLDOWN_SECONDS = 1.6
POST_CLICK_SUPPRESS_SECONDS = 0.8


user32 = ctypes.windll.user32
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)
except Exception:
    try:
        user32.SetProcessDPIAware()
    except Exception:
        pass


SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.wintypes.ULONG)),
    ]


class INPUT_UNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", ctypes.wintypes.DWORD), ("union", INPUT_UNION)]


INPUT_MOUSE = 0
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004


@dataclass
class Detection:
    score: float
    blue_density: float
    white_pixels: int
    x: int
    y: int
    scale: float


def virtual_screen() -> Tuple[int, int, int, int]:
    left = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    top = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    width = user32.GetSystemMetrics(SM_CXVIRTUALSCREEN)
    height = user32.GetSystemMetrics(SM_CYVIRTUALSCREEN)
    return int(left), int(top), int(width), int(height)


class ScreenGrabber:
    def __init__(self) -> None:
        self.left, self.top, self.width, self.height = virtual_screen()
        self.backend = "PIL"
        self.dx_camera = None
        self.mss_instance = None
        self.mss_monitor = {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }
        try:
            import dxcam

            self.dx_camera = dxcam.create(output_color="BGR")
            if self.dx_camera is not None:
                self.backend = "DXcam"
                return
        except Exception:
            self.dx_camera = None
        try:
            import mss

            self.mss_instance = mss.mss()
            self.backend = "MSS"
        except Exception:
            self.mss_instance = None

    def grab_bgr(self) -> Tuple[np.ndarray, int, int]:
        if self.dx_camera is not None:
            frame = self.dx_camera.grab()
            if frame is not None:
                return frame, self.left, self.top
        if self.mss_instance is not None:
            raw = np.array(self.mss_instance.grab(self.mss_monitor))
            return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR), self.left, self.top
        from PIL import ImageGrab

        image = ImageGrab.grab(
            bbox=(self.left, self.top, self.left + self.width, self.top + self.height),
            all_screens=True,
        )
        rgb = np.array(image.convert("RGB"))
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), self.left, self.top


def load_templates() -> List[Tuple[float, np.ndarray, np.ndarray]]:
    if not TEMPLATE_PATH.exists():
        return []
    image = Image.open(TEMPLATE_PATH).convert("RGB")
    rgb = np.array(image)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    templates: List[Tuple[float, np.ndarray, np.ndarray]] = []
    # Multi-scale handles Windows/Kiro zoom differences.
    for scale in (0.80, 0.90, 1.00, 1.10, 1.25):
        width = max(12, int(bgr.shape[1] * scale))
        height = max(8, int(bgr.shape[0] * scale))
        scaled = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        gray = cv2.cvtColor(scaled, cv2.COLOR_BGR2GRAY)
        templates.append((scale, scaled, gray))
    return templates


def blue_mask_bgr(image: np.ndarray) -> np.ndarray:
    blue = image[:, :, 0]
    green = image[:, :, 1]
    red = image[:, :, 2]
    return ((blue > 120) & (green > 60) & (red < 130) & ((blue - red) > 45)).astype(np.uint8)


def validate_candidate(screen_bgr: np.ndarray, template_bgr: np.ndarray, left: int, top: int) -> Tuple[float, int]:
    h, w = template_bgr.shape[:2]
    if left < 0 or top < 0 or left + w > screen_bgr.shape[1] or top + h > screen_bgr.shape[0]:
        return 0.0, 0
    crop = screen_bgr[top : top + h, left : left + w]

    blue_density = float(np.count_nonzero(blue_mask_bgr(crop))) / float(max(1, h * w))
    b, g, r = crop[:, :, 0], crop[:, :, 1], crop[:, :, 2]
    white = (r > 175) & (g > 175) & (b > 175) & ((np.maximum.reduce([r, g, b]) - np.minimum.reduce([r, g, b])) < 55)
    white_pixels = int(np.count_nonzero(white))
    return blue_density, white_pixels


def locate_run(screen_bgr: np.ndarray, templates: List[Tuple[float, np.ndarray, np.ndarray]]) -> Optional[Detection]:
    if not templates:
        return None
    screen_gray = cv2.cvtColor(screen_bgr, cv2.COLOR_BGR2GRAY)
    best: Optional[Detection] = None

    for scale, template_bgr, template_gray in templates:
        h, w = template_gray.shape[:2]
        if screen_gray.shape[0] < h or screen_gray.shape[1] < w:
            continue
        result = cv2.matchTemplate(screen_gray, template_gray, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(result)
        if score < MATCH_THRESHOLD:
            continue
        left, top = int(loc[0]), int(loc[1])
        blue_density, white_pixels = validate_candidate(screen_bgr, template_bgr, left, top)
        if blue_density < BLUE_DENSITY_THRESHOLD or white_pixels < WHITE_TEXT_MIN_PIXELS:
            continue
        detection = Detection(
            score=float(score),
            blue_density=blue_density,
            white_pixels=white_pixels,
            x=left + w // 2,
            y=top + h // 2,
            scale=scale,
        )
        if best is None or detection.score > best.score:
            best = detection
    return best


def click(x: int, y: int) -> None:
    user32.SetCursorPos(int(x), int(y))
    time.sleep(0.035)
    down = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTDOWN, 0, None)))
    up = INPUT(type=INPUT_MOUSE, union=INPUT_UNION(mi=MOUSEINPUT(0, 0, 0, MOUSEEVENTF_LEFTUP, 0, None)))
    user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
    time.sleep(0.025)
    user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))


class FastClicker:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("Run 自动点击")
        self.root.geometry("390x330")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self.close)
        self.root.configure(bg="#eef3f8")

        self.running = False
        self.stop_event = threading.Event()
        self.worker: Optional[threading.Thread] = None
        self.last_target: Optional[Tuple[int, int]] = None
        self.stable_count = 0
        self.last_click_time = 0.0
        self.last_clicked_target: Optional[Tuple[int, int]] = None

        self.status = tk.StringVar(value="未启动")
        self.status_badge = tk.StringVar(value="未启动")
        self.detail = tk.StringVar(value="纯屏幕识别 Run 按钮，识别到后自动点击。")
        self.match_value = tk.StringVar(value="-")
        self.blue_value = tk.StringVar(value="-")
        self.white_value = tk.StringVar(value="-")
        self.time_value = tk.StringVar(value="-")
        self.backend_value = tk.StringVar(value="-")
        self.last_click_value = tk.StringVar(value="-")

        self.style = ttk.Style()
        self.style.configure("Root.TFrame", background="#eef3f8")
        self.style.configure("Card.TFrame", background="#ffffff", relief="flat")
        self.style.configure("Muted.TLabel", background="#ffffff", foreground="#64748b", font=("Microsoft YaHei UI", 9))
        self.style.configure("Title.TLabel", background="#ffffff", foreground="#0f172a", font=("Microsoft YaHei UI", 15, "bold"))
        self.style.configure("Sub.TLabel", background="#ffffff", foreground="#64748b", font=("Microsoft YaHei UI", 9))
        self.style.configure("Value.TLabel", background="#ffffff", foreground="#0f172a", font=("Microsoft YaHei UI", 10, "bold"))
        self.style.configure("Primary.TButton", font=("Microsoft YaHei UI", 10, "bold"))

        frame = ttk.Frame(root, padding=12, style="Root.TFrame")
        frame.pack(fill="both", expand=True)
        card = ttk.Frame(frame, padding=16, style="Card.TFrame")
        card.pack(fill="both", expand=True)

        header = ttk.Frame(card, style="Card.TFrame")
        header.pack(fill="x")
        title_box = ttk.Frame(header, style="Card.TFrame")
        title_box.pack(side="left", fill="x", expand=True)
        ttk.Label(title_box, text="Run 自动点击", style="Title.TLabel").pack(anchor="w")
        ttk.Label(title_box, text="纯屏幕识别 · 快速模式 · 自动点击", style="Sub.TLabel").pack(anchor="w", pady=(3, 0))
        self.badge_label = tk.Label(
            header,
            textvariable=self.status_badge,
            bg="#e2e8f0",
            fg="#334155",
            padx=12,
            pady=4,
            font=("Microsoft YaHei UI", 9, "bold"),
        )
        self.badge_label.pack(side="right", anchor="n")

        buttons = ttk.Frame(card, style="Card.TFrame")
        buttons.pack(fill="x", pady=(14, 10))
        self.start_button = ttk.Button(buttons, text="开始监测", command=self.start, style="Primary.TButton")
        self.start_button.pack(side="left", expand=True, fill="x", padx=(0, 7), ipady=4)
        self.stop_button = ttk.Button(buttons, text="停止", command=self.stop)
        self.stop_button.pack(side="left", expand=True, fill="x", padx=(7, 0), ipady=4)

        ttk.Label(card, textvariable=self.detail, style="Sub.TLabel", wraplength=330).pack(anchor="w", pady=(14, 0))

    def add_metric(self, parent: ttk.Frame, label: str, value: tk.StringVar, row: int, column: int) -> None:
        box = ttk.Frame(parent, padding=(10, 7), style="Card.TFrame")
        box.grid(row=row, column=column, sticky="ew", padx=(0 if column == 0 else 8, 8 if column == 0 else 0), pady=(0, 8))
        ttk.Label(box, text=label, style="Muted.TLabel").pack(side="left")
        ttk.Label(box, textvariable=value, style="Value.TLabel").pack(side="right")
        parent.columnconfigure(column, weight=1)

    def set_badge(self, text: str, bg: str, fg: str) -> None:
        self.status_badge.set(text)
        self.badge_label.configure(bg=bg, fg=fg)

    def start(self) -> None:
        if self.running:
            return
        if not TEMPLATE_PATH.exists():
            messagebox.showerror("缺少模板", f"没有找到 Run 模板：\n{TEMPLATE_PATH}")
            return
        self.running = True
        self.stop_event.clear()
        self.status.set("监测中")
        self.set_badge("监测中", "#dbeafe", "#1d4ed8")
        self.detail.set("正在监测屏幕，窗口即将自动最小化。")
        self.start_button.state(["disabled"])
        self.stop_button.state(["!disabled"])
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()
        self.root.after(300, self.root.iconify)

    def stop(self) -> None:
        self.running = False
        self.stop_event.set()
        self.status.set("已停止")
        self.set_badge("已停止", "#e2e8f0", "#334155")
        self.detail.set("已停止识别。")
        self.start_button.state(["!disabled"])

    def loop(self) -> None:
        templates = load_templates()
        if not templates:
            self.root.after(0, lambda: self.detail.set("Template missing."))
            return
        grabber = ScreenGrabber()
        self.root.after(0, lambda: self.backend_value.set(grabber.backend))

        while not self.stop_event.is_set():
            start = time.perf_counter()
            try:
                screen, offset_x, offset_y = grabber.grab_bgr()
                detection = locate_run(screen, templates)
                elapsed = int((time.perf_counter() - start) * 1000)
                if detection is None:
                    self.stable_count = 0
                    self.last_target = None
                    self.root.after(0, lambda ms=elapsed: self.update_no_run(ms))
                else:
                    x = offset_x + detection.x
                    y = offset_y + detection.y
                    target = (x, y)
                    same = self.last_target and abs(x - self.last_target[0]) <= 6 and abs(y - self.last_target[1]) <= 6
                    self.stable_count = self.stable_count + 1 if same else 1
                    self.last_target = target
                    self.root.after(
                        0,
                        lambda d=detection, px=x, py=y, ms=elapsed, n=self.stable_count: self.update_detected(d, px, py, ms, n),
                    )

                    same_clicked = (
                        self.last_clicked_target
                        and abs(x - self.last_clicked_target[0]) <= 6
                        and abs(y - self.last_clicked_target[1]) <= 6
                    )
                    cooldown_ok = time.time() - self.last_click_time >= COOLDOWN_SECONDS
                    suppress_ok = (not same_clicked) or (time.time() - self.last_click_time >= POST_CLICK_SUPPRESS_SECONDS)
                    if self.stable_count >= CONSECUTIVE_REQUIRED and cooldown_ok and suppress_ok:
                        click(x, y)
                        self.last_click_time = time.time()
                        self.last_clicked_target = target
                        self.root.after(0, lambda px=x, py=y: self.update_clicked(px, py))
            except Exception as exc:
                self.root.after(0, lambda e=exc: self.update_error(e))
            self.stop_event.wait(INTERVAL_SECONDS)

    def update_no_run(self, elapsed: int) -> None:
        self.time_value.set(f"{elapsed}ms")
        self.match_value.set("-")
        self.blue_value.set("-")
        self.white_value.set("-")
        self.detail.set("未识别到 Run。")

    def update_detected(self, detection: Detection, x: int, y: int, elapsed: int, stable_count: int) -> None:
        self.match_value.set(f"{detection.score:.3f}")
        self.blue_value.set(f"{detection.blue_density:.2f}")
        self.white_value.set(str(detection.white_pixels))
        self.time_value.set(f"{elapsed}ms")
        self.detail.set(f"识别到 Run：坐标 {x},{y}，连续 {stable_count}/{CONSECUTIVE_REQUIRED}。")

    def update_clicked(self, x: int, y: int) -> None:
        self.status.set("已点击")
        self.set_badge("已点击", "#dcfce7", "#15803d")
        self.last_click_value.set(f"{x},{y}")
        self.detail.set(f"已点击 Run：{x},{y}。")
        self.root.after(900, lambda: self.set_badge("监测中", "#dbeafe", "#1d4ed8") if self.running else None)

    def update_error(self, error: Exception) -> None:
        self.set_badge("异常", "#fee2e2", "#b91c1c")
        self.detail.set(f"异常：{error}")

    def close(self) -> None:
        self.stop()
        self.root.after(100, self.root.destroy)


def main() -> None:
    root = tk.Tk()
    FastClicker(root)
    root.mainloop()


if __name__ == "__main__":
    main()
