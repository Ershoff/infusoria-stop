# -*- coding: utf-8 -*-
"""Момент, когда инфузория в поле микроскопа перестала двигаться.

Ролики сняты телефоном через окуляр. В начале камеру обычно наводят на образец:
это не движение клетки. Дальше скрипт держит круг окуляра, вычитает общий
сдвиг кадра и смотрит оптический поток только в ровном светлом центре.
Пока клетка плывёт, там есть компактное движение. Остановка — конец
последнего такого участка, когда центр уже остаётся тихим.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_SAMPLE_STEP = 2
_WIDTH = 480


@dataclass
class StopResult:
    time_sec: float | None
    """Секунда от начала ролика. None — до конца кадра она ещё двигалась."""

    duration_sec: float
    confidence: float
    fps: float
    frame_count: int
    times: np.ndarray = field(repr=False)
    scores: np.ndarray = field(repr=False)
    threshold: float

    def format_timestamp(self) -> str:
        if self.time_sec is None:
            return "движение не прекратилось"
        total = max(0.0, float(self.time_sec))
        minutes = int(total // 60)
        seconds = total - minutes * 60
        return f"{minutes:02d}:{seconds:05.2f}"


def find_stop(
    video_path: str | Path,
    *,
    min_still_sec: float = 5.0,
    sample_step: int = _SAMPLE_STEP,
    width: int = _WIDTH,
) -> StopResult:
    """Найти момент остановки инфузории в одном видеофайле."""
    path = Path(video_path)
    if not path.is_file():
        raise FileNotFoundError(path)

    frames, times, fps, frame_count = _read_frames(path, sample_step, width)
    if len(frames) < 8:
        raise ValueError(f"Слишком короткий или нечитаемый ролик: {path.name}")

    circle = _choose_circle(frames, times)
    raw = _motion(frames, times, circle)
    smooth = _smooth(times, raw, 2.5)
    time_sec, confidence, threshold = _terminal_stop(times, smooth, min_still_sec)

    return StopResult(
        time_sec=time_sec,
        duration_sec=float(times[-1]) if len(times) else 0.0,
        confidence=confidence,
        fps=fps,
        frame_count=frame_count,
        times=times,
        scores=smooth,
        threshold=threshold,
    )


def _read_frames(path: Path, step: int, width: int):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"OpenCV не открыл файл: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0) or 30.0
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frames: list[np.ndarray] = []
    times: list[float] = []
    crop_rows: int | None = None
    index = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if index % step == 0:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            height = max(1, int(round(gray.shape[0] * width / gray.shape[1])))
            gray = cv2.resize(gray, (width, height), interpolation=cv2.INTER_AREA)
            if crop_rows is None:
                crop_rows = _black_bar_rows(gray)
            if crop_rows:
                gray = gray[: gray.shape[0] - crop_rows]
            frames.append(gray)
            times.append(index / fps)
        index += 1
    cap.release()
    return frames, np.asarray(times, dtype=np.float64), fps, frame_count


def _black_bar_rows(gray: np.ndarray) -> int:
    """Чёрная полоса плеера внизу кадра. Её не надо путать с полем микроскопа."""
    rows = gray.mean(axis=1)
    cut = 0
    for value in rows[::-1]:
        if value < 18:
            cut += 1
        else:
            break
    if cut < 4 or cut > gray.shape[0] * 0.25:
        return 0
    return cut


def _choose_circle(frames: list[np.ndarray], times: np.ndarray) -> tuple[float, float, float]:
    """Круг окуляра по кадру, где образец уже стоит. Маленький круг — это мусор."""
    dur = float(times[-1])
    best = None
    for frac in (0.42, 0.55, 0.30, 0.68):
        moment = min(dur * frac, dur - 1.0)
        if moment < 12:
            moment = min(dur * 0.5, dur - 1.0)
        idx = int(np.argmin(np.abs(times - moment)))
        found = _fit_circle(frames[idx])
        if found is None:
            continue
        if best is None or found[3] > best[3]:
            best = found
            if found[3] >= 40 and found[2] >= 130:
                break
    # Маленький контрастный круг — мусор у края. Тогда ищем пошире.
    if best is not None and best[2] < 140:
        for frac in (0.35, 0.5, 0.62, 0.25):
            moment = min(max(12.0, dur * frac), dur - 1.0)
            found = _fit_circle(frames[int(np.argmin(np.abs(times - moment)))])
            if found is not None and found[3] >= 24 and found[2] > best[2]:
                best = found
    if best is None or best[2] < 120:
        loose = _fit_large_circle(frames[len(frames) // 2])
        if loose is not None and (best is None or loose[2] > best[2]):
            return loose
    if best is None:
        height, width = frames[0].shape
        return width / 2, height / 2, min(height, width) * 0.28
    return best[0], best[1], best[2]


def _fit_circle(gray: np.ndarray):
    """Круг, у которого середина светлая и ровная, а ободок темнее."""
    blur = cv2.GaussianBlur(gray, (13, 13), 0)
    height, width = blur.shape
    dark = cv2.dilate((blur < 75).astype(np.uint8), np.ones((7, 7), np.uint8))
    edge = (dark > 0) & (blur > 115)
    ys, xs = np.nonzero(edge)
    if len(xs) < 80:
        return None
    pts = np.stack([xs[:: max(1, len(xs) // 900)], ys[:: max(1, len(xs) // 900)]], 1).astype(np.float64)
    rng = np.random.default_rng(0)
    yy, xx = np.ogrid[:height, :width]
    scale = width / 520.0
    best = None
    for _ in range(280):
        tri = pts[rng.choice(len(pts), 3, replace=False)]
        (x1, y1), (x2, y2), (x3, y3) = tri
        det = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(det) < 1e-3:
            continue
        cx = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / det
        cy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / det
        radius = math.hypot(x1 - cx, y1 - cy)
        if not (100 * scale <= radius <= 200 * scale):
            continue
        if not (30 < cx < width - 15 and 25 < cy < height - 12):
            continue
        distance = np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - radius)
        inliers = distance < 8 * scale
        if int(inliers.sum()) < 40:
            continue
        rad = np.hypot(xx - cx, yy - cy)
        inside = rad < radius * 0.5
        ring = (rad > radius * 0.90) & (rad < radius * 1.06)
        if int(inside.sum()) < 80 or int(ring.sum()) < 30:
            continue
        contrast = float(blur[inside].mean() - blur[ring].mean())
        bright = float((blur[inside] > 110).mean())
        if contrast < 22 or bright < 0.7:
            continue
        patch = blur[int(max(0, cy - 12)) : int(min(height, cy + 13)), int(max(0, cx - 12)) : int(min(width, cx + 13))]
        if float(patch.mean()) < 150 or float(patch.std()) > 22:
            continue
        angles = np.arctan2(pts[inliers, 1] - cy, pts[inliers, 0] - cx)
        bins = np.histogram(angles, bins=12, range=(-math.pi, math.pi))[0]
        cover = float((bins >= 3).mean())
        if cover < 0.25:
            continue
        score = int(inliers.sum()) * contrast * (0.4 + cover)
        if best is None or score > best[0]:
            best = (score, float(cx), float(cy), float(radius), float(contrast))
    return None if best is None else best[1:]


def _fit_large_circle(gray: np.ndarray):
    """Запасной круг, когда окуляр упёрт в край кадра и строгий поиск берёт мусор."""
    blur = cv2.GaussianBlur(gray, (13, 13), 0)
    height, width = blur.shape
    dark = cv2.dilate((blur < 78).astype(np.uint8), np.ones((9, 9), np.uint8))
    edge = (dark > 0) & (blur > 112)
    ys, xs = np.nonzero(edge)
    if len(xs) < 60:
        return None
    pts = np.stack([xs[:: max(1, len(xs) // 800)], ys[:: max(1, len(xs) // 800)]], 1).astype(np.float64)
    rng = np.random.default_rng(0)
    yy, xx = np.ogrid[:height, :width]
    scale = width / 520.0
    best = None
    for _ in range(360):
        tri = pts[rng.choice(len(pts), 3, replace=False)]
        (x1, y1), (x2, y2), (x3, y3) = tri
        det = 2 * (x1 * (y2 - y3) + x2 * (y3 - y1) + x3 * (y1 - y2))
        if abs(det) < 1e-3:
            continue
        cx = ((x1 * x1 + y1 * y1) * (y2 - y3) + (x2 * x2 + y2 * y2) * (y3 - y1) + (x3 * x3 + y3 * y3) * (y1 - y2)) / det
        cy = ((x1 * x1 + y1 * y1) * (x3 - x2) + (x2 * x2 + y2 * y2) * (x1 - x3) + (x3 * x3 + y3 * y3) * (x2 - x1)) / det
        radius = math.hypot(x1 - cx, y1 - cy)
        if not (120 * scale <= radius <= 230 * scale):
            continue
        if not (-20 < cx < width + 20 and -10 < cy < height + 10):
            continue
        rad = np.hypot(xx - cx, yy - cy)
        inside = (rad < radius * 0.42) & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
        ring = (rad > radius * 0.9) & (rad < radius * 1.08)
        if int(inside.sum()) < 100 or int(ring.sum()) < 25:
            continue
        contrast = float(blur[inside].mean() - blur[ring].mean())
        if contrast < 20 or float(blur[inside].mean()) < 140:
            continue
        support = float((np.abs(np.hypot(pts[:, 0] - cx, pts[:, 1] - cy) - radius) < 9 * scale).mean())
        if support < 0.08:
            continue
        score = radius * (contrast ** 0.5) * (0.5 + support)
        if best is None or score > best[0]:
            best = (score, float(cx), float(cy), float(radius))
    return None if best is None else best[1:]


def _motion(frames: list[np.ndarray], times: np.ndarray, circle: tuple[float, float, float]) -> np.ndarray:
    """Компактное движение в светлом центре. Общий сдвиг кадра вычтен."""
    height, width = frames[0].shape
    cx, cy, radius = circle
    pad = radius * 1.05
    x0, y0 = int(max(0, cx - pad)), int(max(0, cy - pad))
    x1, y1 = int(min(width, cx + pad)), int(min(height, cy + pad))
    ref_i = int(np.argmin(np.abs(times - float(times[-1]) * 0.4)))
    ref = frames[ref_i][y0:y1, x0:x1].astype(np.float32)
    yy, xx = np.ogrid[:height, :width]
    rad = np.hypot(xx - cx, yy - cy)
    gx = cv2.Sobel(frames[ref_i], cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(frames[ref_i], cv2.CV_32F, 0, 1, ksize=3)
    field = (rad < radius * 0.58) & (frames[ref_i] > 135) & (np.hypot(gx, gy) < 28)
    if int(field.sum()) < 400:
        field = rad < radius * 0.5

    flow_engine = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_FAST)
    scores = np.full(len(frames), np.nan)
    kept: list[tuple[float, np.ndarray]] = []
    for i, (frame, moment) in enumerate(zip(frames, times)):
        piece = frame[y0:y1, x0:x1].astype(np.float32)
        if piece.shape != ref.shape:
            continue
        (dx, dy), response = cv2.phaseCorrelate(ref, piece)
        if response < 0.03 or math.hypot(dx, dy) > 42:
            continue
        matrix = np.float32([[1, 0, -dx], [0, 1, -dy]])
        aligned = cv2.warpAffine(frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        earlier = None
        # Сравниваем с кадром ~1 с назад: медленное плавание так видно лучше,
        # чем на соседних кадрах, где клетка почти стоит на месте.
        for previous_t, previous in reversed(kept):
            if moment - previous_t >= 1.0:
                earlier = previous
                break
        kept.append((float(moment), aligned))
        if len(kept) > 40:
            kept.pop(0)
        if earlier is None:
            continue
        flow = flow_engine.calc(earlier, aligned, None)
        magnitude = np.hypot(flow[..., 0], flow[..., 1]).astype(np.float32)
        local = cv2.GaussianBlur(magnitude, (0, 0), 2.2)
        broad = cv2.GaussianBlur(magnitude, (0, 0), 16)
        values = (local - broad)[field]
        if values.size and float(np.median(magnitude[field])) < 10:
            scores[i] = float(np.percentile(values, 99.2))
    return scores


def _smooth(times: np.ndarray, values: np.ndarray, half: float) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    for i, moment in enumerate(times):
        window = (times >= moment - half) & (times <= moment + half) & np.isfinite(values)
        if int(window.sum()) >= 4:
            out[i] = float(np.median(values[window]))
    return out


def _runs(mask: np.ndarray, times: np.ndarray, gap: float) -> list[tuple[int, int]]:
    idx = np.nonzero(mask)[0]
    if len(idx) == 0:
        return []
    found = []
    start = end = int(idx[0])
    for i in idx[1:]:
        i = int(i)
        if times[i] - times[end] > gap:
            found.append((start, end))
            start = i
        end = i
    found.append((start, end))
    return found


def _terminal_stop(times: np.ndarray, scores: np.ndarray, min_still: float):
    """Конец последнего участка, после которого центр остаётся тихим.

    Начало ролика в порог не входит: там наводят образец. Всплеск без
    последующей тишины — толчок камеры в конце записи, его не берём.
    """
    usable = (times > 18) & np.isfinite(scores)
    if int(usable.sum()) < 20:
        return None, 0.0, 0.0
    floor = float(np.percentile(scores[usable], 12))
    peak = float(np.percentile(scores[usable], 99))
    span = peak - floor
    if span < 0.03:
        return None, 0.0, floor
    # Порог «ещё плывёт» невысокий: к концу клетка двигается слабее.
    active_line = floor + 0.18 * span
    quiet_line = float(np.percentile(scores[usable], 28))
    alive = usable & (scores > active_line)
    confirmed: list[float] = []
    last_end_t = None
    peak_height = 0.0
    for start, end in _runs(alive, times, 5.0):
        if times[end] - times[start] < 0.8:
            continue
        height = float(np.nanmax(scores[start : end + 1]))
        # Поздний слабый всплеск после долгой тишины — толчок камеры, не клетка.
        if last_end_t is not None and times[start] - last_end_t > 12 and height < peak_height * 0.55:
            continue
        peak_height = max(peak_height, height)
        stop_here = None
        for i in range(end, len(times)):
            if times[i] + min_still > times[-1] + 0.5:
                break
            window = (times >= times[i]) & (times < times[i] + min_still) & np.isfinite(scores)
            if int(window.sum()) < 3:
                continue
            if float(np.median(scores[window])) <= quiet_line:
                stop_here = float(times[i])
                break
        if stop_here is not None:
            confirmed.append(stop_here)
            last_end_t = stop_here
    if not confirmed:
        return None, 0.0, quiet_line

    stop = confirmed[-1]
    before = scores[(times >= stop - 10) & (times < stop) & np.isfinite(scores)]
    after = scores[(times >= stop) & (times < stop + min_still) & np.isfinite(scores)]
    if len(before) == 0 or len(after) == 0 or float(np.median(before)) <= 1e-6:
        confidence = 0.5
    else:
        confidence = float(np.clip((np.median(before) - np.median(after)) / np.median(before), 0.0, 1.0))
    return stop, confidence, quiet_line
