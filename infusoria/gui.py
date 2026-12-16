# -*- coding: utf-8 -*-
"""Окно для проверки и правки момента остановки инфузории."""

from __future__ import annotations

import base64
import csv
import json
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import cv2
import numpy as np

from .detect import StopResult, find_stop


VIDEO_SUFFIXES = {".mp4", ".mov", ".avi", ".mkv"}

_LABEL_FONTS: dict[int, object] = {}


def _label_font(size: int = 28):
    cached = _LABEL_FONTS.get(size)
    if cached is not None:
        return cached
    from PIL import ImageFont

    for name in ("segoeui.ttf", "arial.ttf", "tahoma.ttf"):
        path = Path(r"C:\Windows\Fonts") / name
        if path.is_file():
            font = ImageFont.truetype(str(path), size)
            _LABEL_FONTS[size] = font
            return font
    font = ImageFont.load_default()
    _LABEL_FONTS[size] = font
    return font


def _draw_label(frame_rgb: np.ndarray, text: str, origin: tuple[int, int]) -> np.ndarray:
    """Подпись с кириллицей поверх кадра (OpenCV putText её не рисует)."""
    from PIL import Image, ImageDraw

    img = Image.fromarray(frame_rgb)
    draw = ImageDraw.Draw(img)
    font = _label_font(max(22, frame_rgb.shape[0] // 28))
    x, y = origin
    draw.text((x + 1, y + 1), text, font=font, fill=(80, 20, 20))
    draw.text((x, y), text, font=font, fill=(255, 80, 80))
    return np.asarray(img)


def _clock(seconds: float | None) -> str:
    if seconds is None:
        return "—"
    seconds = max(0.0, float(seconds))
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:05.2f}"


def _parse_seconds(text: str) -> float | None:
    text = text.strip().replace(",", ".")
    if not text:
        return None
    if ":" in text:
        parts = text.split(":")
        if len(parts) != 2:
            raise ValueError("время в формате ММ:СС или секунды")
        return float(parts[0]) * 60 + float(parts[1])
    return float(text)


class InfusoriaApp(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.title("Остановка инфузории")
        self.geometry("1180x760")
        self.minsize(960, 640)

        self.video_path: Path | None = None
        self.playlist: list[Path] = []
        self.playlist_index = -1
        self.cap: cv2.VideoCapture | None = None
        self.fps = 30.0
        self.frame_count = 0
        self.duration = 0.0
        self.playing = False
        self.current_sec = 0.0
        self.result: StopResult | None = None
        self.stop_sec: float | None = None
        self.manual = False
        self.busy = False
        self._photo = None
        self.corrections: dict[str, dict] = {}
        self.corrections_path = Path.home() / "InfusoriaStop" / "corrections.json"
        self._load_corrections()

        self._build()
        self.after(40, self._tick)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build(self) -> None:
        top = ttk.Frame(self, padding=8)
        top.pack(fill="x")
        ttk.Button(top, text="Открыть файл…", command=self.open_file).pack(side="left")
        ttk.Button(top, text="Открыть папку…", command=self.open_folder).pack(side="left", padx=(6, 0))
        ttk.Button(top, text="◀", width=3, command=self.prev_video).pack(side="left", padx=(12, 0))
        ttk.Button(top, text="▶", width=3, command=self.next_video).pack(side="left", padx=(4, 0))
        ttk.Button(top, text="Найти остановку", command=self.analyze).pack(side="left", padx=(12, 0))
        self.status = ttk.Label(top, text="Откройте ролик или папку с роликами")
        self.status.pack(side="left", padx=12)

        body = ttk.Panedwindow(self, orient="horizontal")
        body.pack(fill="both", expand=True, padx=8, pady=(0, 8))

        left = ttk.Frame(body)
        right = ttk.Frame(body)
        body.add(left, weight=3)
        body.add(right, weight=2)

        self.video_label = ttk.Label(left, anchor="center", background="#111")
        self.video_label.pack(fill="both", expand=True)
        self.video_label.bind("<Configure>", lambda _e: self._show_frame(self.current_sec, force=True))

        seek = ttk.Frame(left)
        seek.pack(fill="x", pady=6)
        self.seek = tk.Scale(
            seek,
            from_=0,
            to=1,
            orient="horizontal",
            resolution=0.05,
            showvalue=0,
            command=self._on_seek,
        )
        self.seek.pack(fill="x", side="left", expand=True)
        self.time_label = ttk.Label(seek, text="00:00.00 / 00:00.00", width=18)
        self.time_label.pack(side="right", padx=(8, 0))

        controls = ttk.Frame(left)
        controls.pack(fill="x")
        ttk.Button(controls, text="◀◀ −5 с", command=lambda: self.nudge(-5)).pack(side="left")
        ttk.Button(controls, text="−1 с", command=lambda: self.nudge(-1)).pack(side="left", padx=4)
        ttk.Button(controls, text="▶ / ❚❚", command=self.toggle_play).pack(side="left", padx=4)
        ttk.Button(controls, text="+1 с", command=lambda: self.nudge(1)).pack(side="left", padx=4)
        ttk.Button(controls, text="+5 с ▶▶", command=lambda: self.nudge(5)).pack(side="left")
        ttk.Button(controls, text="К найденной", command=self.jump_to_stop).pack(side="right")

        info = ttk.LabelFrame(right, text="Результат", padding=10)
        info.pack(fill="x")
        self.file_label = ttk.Label(info, text="Файл: —", wraplength=360, justify="left")
        self.file_label.pack(anchor="w")
        self.auto_label = ttk.Label(info, text="Автоматически: —")
        self.auto_label.pack(anchor="w", pady=(8, 0))
        self.conf_label = ttk.Label(info, text="Уверенность: —")
        self.conf_label.pack(anchor="w", pady=(2, 0))

        edit = ttk.Frame(info)
        edit.pack(fill="x", pady=(10, 0))
        ttk.Label(edit, text="Остановка (сек или ММ:СС):").pack(side="left")
        self.stop_entry = ttk.Entry(edit, width=12)
        self.stop_entry.pack(side="left", padx=6)
        ttk.Button(edit, text="Применить", command=self.apply_entry).pack(side="left")

        buttons = ttk.Frame(info)
        buttons.pack(fill="x", pady=(10, 0))
        ttk.Button(buttons, text="Взять текущий кадр", command=self.use_current_frame).pack(side="left")
        ttk.Button(buttons, text="Сохранить правку", command=self.save_correction).pack(side="left", padx=6)
        ttk.Button(buttons, text="Экспорт CSV…", command=self.export_csv).pack(side="left")

        help_text = (
            "Проверьте найденный момент на видео. Если клетка ещё двигается — "
            "перемотайте на нужную секунду и нажмите «Взять текущий кадр». "
            "Пробел — пауза, стрелки — ±1 с, Shift+стрелки — ±5 с."
        )
        ttk.Label(right, text=help_text, wraplength=360, justify="left").pack(anchor="w", pady=10)

        plot_frame = ttk.LabelFrame(right, text="Движение", padding=4)
        plot_frame.pack(fill="both", expand=True)
        self.plot_host = ttk.Frame(plot_frame)
        self.plot_host.pack(fill="both", expand=True)
        self._init_plot()

        self.bind("<space>", lambda _e: self.toggle_play())
        self.bind("<Left>", lambda _e: self.nudge(-1))
        self.bind("<Right>", lambda _e: self.nudge(1))
        self.bind("<Shift-Left>", lambda _e: self.nudge(-5))
        self.bind("<Shift-Right>", lambda _e: self.nudge(5))

    def _init_plot(self) -> None:
        try:
            from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
            from matplotlib.figure import Figure
        except ImportError:
            ttk.Label(
                self.plot_host,
                text="Для графика поставьте matplotlib:\npython -m pip install matplotlib",
                justify="center",
            ).pack(expand=True)
            self.figure = None
            self.canvas = None
            self.ax = None
            return
        self.figure = Figure(figsize=(4.2, 2.6), dpi=100)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_xlabel("секунды")
        self.ax.set_ylabel("движение")
        self.figure.tight_layout()
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.plot_host)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def _load_corrections(self) -> None:
        if self.corrections_path.is_file():
            try:
                self.corrections = json.loads(self.corrections_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                self.corrections = {}

    def _save_corrections_file(self) -> None:
        self.corrections_path.parent.mkdir(parents=True, exist_ok=True)
        self.corrections_path.write_text(
            json.dumps(self.corrections, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def open_file(self) -> None:
        path = filedialog.askopenfilename(
            title="Видео с инфузорией",
            filetypes=[("Видео", "*.mp4 *.mov *.avi *.mkv"), ("Все файлы", "*.*")],
        )
        if path:
            self.set_playlist([Path(path)], 0)

    def open_folder(self) -> None:
        folder = filedialog.askdirectory(title="Папка с роликами")
        if not folder:
            return
        videos = sorted(
            p for p in Path(folder).iterdir() if p.suffix.lower() in VIDEO_SUFFIXES
        )
        if not videos:
            messagebox.showwarning("Пусто", "В папке нет видеофайлов.")
            return
        self.set_playlist(videos, 0)

    def set_playlist(self, videos: list[Path], index: int) -> None:
        self.playlist = videos
        self.playlist_index = index
        self.load_video(videos[index])

    def prev_video(self) -> None:
        if self.playlist_index > 0:
            self.playlist_index -= 1
            self.load_video(self.playlist[self.playlist_index])

    def next_video(self) -> None:
        if 0 <= self.playlist_index < len(self.playlist) - 1:
            self.playlist_index += 1
            self.load_video(self.playlist[self.playlist_index])

    def load_video(self, path: Path) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.playing = False
        self.video_path = path
        self.file_label.config(text=f"Файл: {path.name}")
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            messagebox.showerror("Ошибка", f"Не удалось открыть:\n{path}")
            self.cap = None
            return
        self.fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        self.duration = self.frame_count / self.fps if self.frame_count else 0.0
        self.seek.config(to=max(self.duration, 0.1))
        self.current_sec = 0.0
        self.result = None
        self.manual = False
        saved = self.corrections.get(str(path.resolve()))
        self.stop_sec = None if saved is None else float(saved["stop_sec"])
        if self.stop_sec is not None:
            self.manual = True
            self.auto_label.config(text=f"Автоматически: (есть сохранённая правка {_clock(self.stop_sec)})")
            self.conf_label.config(text="Уверенность: —")
            self.stop_entry.delete(0, "end")
            self.stop_entry.insert(0, f"{self.stop_sec:.2f}")
        else:
            self.auto_label.config(text="Автоматически: ещё не считали")
            self.conf_label.config(text="Уверенность: —")
            self.stop_entry.delete(0, "end")
        self._draw_plot()
        self._show_frame(0.0, force=True)
        self.status.config(text=path.name)
        if self.stop_sec is None:
            self.after(200, self.analyze)

    def analyze(self) -> None:
        if self.video_path is None or self.busy:
            return
        self.busy = True
        self.status.config(text="Считаю движение… это может занять минуту-две")
        path = self.video_path

        def worker() -> None:
            try:
                result = find_stop(path)
                error = None
            except Exception as exc:  # noqa: BLE001 — показать в окне
                result = None
                error = str(exc)
            self.after(0, lambda: self._analyze_done(result, error))

        threading.Thread(target=worker, daemon=True).start()

    def _analyze_done(self, result: StopResult | None, error: str | None) -> None:
        self.busy = False
        if error:
            self.status.config(text="Ошибка")
            messagebox.showerror("Ошибка", error)
            return
        assert result is not None
        self.result = result
        saved = self.corrections.get(str(self.video_path.resolve())) if self.video_path else None
        if saved is None:
            self.stop_sec = result.time_sec
            self.manual = False
            self.stop_entry.delete(0, "end")
            if result.time_sec is not None:
                self.stop_entry.insert(0, f"{result.time_sec:.2f}")
        self.auto_label.config(text=f"Автоматически: {_clock(result.time_sec)}")
        self.conf_label.config(
            text="Уверенность: —" if result.time_sec is None else f"Уверенность: {result.confidence:.2f}"
        )
        self._draw_plot()
        self.status.config(text="Готово")
        if self.stop_sec is not None:
            self.jump_to_stop()

    def _draw_plot(self) -> None:
        if self.ax is None or self.canvas is None:
            return
        self.ax.clear()
        if self.result is not None:
            self.ax.plot(self.result.times, self.result.scores, color="#1f4e79", lw=1.2)
            self.ax.axhline(self.result.threshold, color="#c47b00", ls="--", lw=1)
        if self.stop_sec is not None:
            self.ax.axvline(self.stop_sec, color="#9b2226", ls="--", lw=1.2)
        self.ax.axvline(self.current_sec, color="#2a9d8f", lw=1)
        self.ax.set_xlabel("секунды")
        self.ax.set_ylabel("движение")
        self.figure.tight_layout()
        self.canvas.draw_idle()

    def _on_seek(self, value: str) -> None:
        if self.playing:
            return
        self._show_frame(float(value))

    def _show_frame(self, seconds: float, force: bool = False) -> None:
        if self.cap is None:
            return
        seconds = float(np.clip(seconds, 0.0, max(self.duration, 0.0)))
        if not force and abs(seconds - self.current_sec) < 0.001:
            return
        self.current_sec = seconds
        self.cap.set(cv2.CAP_PROP_POS_MSEC, seconds * 1000.0)
        ok, frame = self.cap.read()
        if not ok:
            return
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        if self.stop_sec is not None and abs(seconds - self.stop_sec) <= 0.2:
            cv2.rectangle(frame, (8, 8), (frame.shape[1] - 8, frame.shape[0] - 8), (255, 80, 80), 4)
            frame = _draw_label(frame, f"остановка {_clock(self.stop_sec)}", (20, 16))
        widget_w = max(self.video_label.winfo_width(), 320)
        widget_h = max(self.video_label.winfo_height(), 240)
        scale = min(widget_w / frame.shape[1], widget_h / frame.shape[0])
        new_size = (max(1, int(frame.shape[1] * scale)), max(1, int(frame.shape[0] * scale)))
        shown = cv2.resize(frame, new_size, interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".png", cv2.cvtColor(shown, cv2.COLOR_RGB2BGR))
        if not ok:
            return
        self._photo = tk.PhotoImage(data=base64.b64encode(buf.tobytes()))
        self.video_label.configure(image=self._photo)
        self.seek.set(seconds)
        self.time_label.config(text=f"{_clock(seconds)} / {_clock(self.duration)}")
        if self.ax is not None:
            self._draw_plot()

    def _tick(self) -> None:
        if self.playing and self.cap is not None and not self.busy:
            nxt = self.current_sec + 1.0 / max(self.fps, 1.0)
            if nxt >= self.duration:
                self.playing = False
            else:
                self._show_frame(nxt)
        self.after(33, self._tick)

    def toggle_play(self) -> None:
        if self.cap is None:
            return
        self.playing = not self.playing

    def nudge(self, delta: float) -> None:
        self.playing = False
        self._show_frame(self.current_sec + delta)

    def jump_to_stop(self) -> None:
        if self.stop_sec is None:
            return
        self.playing = False
        self._show_frame(self.stop_sec)

    def use_current_frame(self) -> None:
        self.stop_sec = round(self.current_sec, 2)
        self.manual = True
        self.stop_entry.delete(0, "end")
        self.stop_entry.insert(0, f"{self.stop_sec:.2f}")
        self._draw_plot()
        self.status.config(text=f"Ручная отметка: {_clock(self.stop_sec)}")

    def apply_entry(self) -> None:
        try:
            value = _parse_seconds(self.stop_entry.get())
        except ValueError as exc:
            messagebox.showerror("Формат", str(exc))
            return
        self.stop_sec = None if value is None else round(value, 2)
        self.manual = True
        if self.stop_sec is not None:
            self.jump_to_stop()
        self._draw_plot()

    def save_correction(self) -> None:
        if self.video_path is None:
            return
        if self.stop_sec is None:
            messagebox.showwarning("Пусто", "Сначала укажите секунду остановки.")
            return
        key = str(self.video_path.resolve())
        self.corrections[key] = {
            "file": self.video_path.name,
            "stop_sec": self.stop_sec,
            "auto_sec": None if self.result is None else self.result.time_sec,
            "manual": self.manual,
        }
        self._save_corrections_file()
        self.status.config(text=f"Сохранено: {_clock(self.stop_sec)}")
        messagebox.showinfo(
            "Сохранено",
            f"Правка записана в\n{self.corrections_path}",
        )

    def export_csv(self) -> None:
        if not self.corrections:
            messagebox.showwarning("Пусто", "Пока нет сохранённых правок.")
            return
        path = filedialog.asksaveasfilename(
            title="Экспорт правок",
            defaultextension=".csv",
            filetypes=[("CSV", "*.csv")],
            initialfile="infusoria_stops.csv",
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.writer(handle, delimiter=";")
            writer.writerow(["файл", "остановка_сек", "авто_сек", "вручную"])
            for item in self.corrections.values():
                writer.writerow(
                    [
                        item.get("file"),
                        item.get("stop_sec"),
                        item.get("auto_sec"),
                        "да" if item.get("manual") else "нет",
                    ]
                )
        messagebox.showinfo("Готово", f"CSV сохранён:\n{path}")

    def _on_close(self) -> None:
        self.playing = False
        if self.cap is not None:
            self.cap.release()
        self.destroy()


def main() -> None:
    app = InfusoriaApp()
    app.mainloop()


if __name__ == "__main__":
    main()
