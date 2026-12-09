# -*- coding: utf-8 -*-
"""Момент, когда инфузория в поле микроскопа перестала двигаться.

Ролики сняты телефоном через окуляр. В кадре круглое светлое поле, тёмный
ободок, царапины и мусор, а сама клетка — маленький тёмный объект, который
плывёт по относительно ровному фону. Камера слегка плывёт, экспозиция прыгает.

Скрипт не обводит клетку. Он находит круг окуляра, выбрасывает царапины и
ободок и смотрит, сколько пикселей ровного фона ещё меняется от кадра к кадру.
Пока инфузория плывёт, эта величина высокая. Когда она замирает и больше не
срывается с места, величина падает до шума и остаётся там. Ответ — конец
последней такой «живой» серии.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_SAMPLE_STEP = 3
_WIDTH = 520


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

    stab = _stabilize(frames)
    circle = _choose_circle(stab)
    raw_t, raw_score = _motion_scores(stab, times, circle)
    raw_score = _suppress_spikes(raw_score, raw_t)
    smooth = _nanmedian_filter(raw_score, _odd_window(raw_t, 2.2))
    threshold = _threshold(smooth, raw_t)
    time_sec, confidence = _terminal_stop(raw_t, smooth, threshold, min_still_sec)

    return StopResult(
        time_sec=time_sec,
        duration_sec=float(times[-1]) if times else 0.0,
        confidence=confidence,
        fps=fps,
        frame_count=frame_count,
        times=raw_t,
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
    return frames, times, fps, frame_count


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


def _stabilize(frames: list[np.ndarray]) -> list[np.ndarray]:
    """Вернуть кадры в координаты первого, чтобы дрожание телефона не было «движением»."""
    stab = [frames[0]]
    shift = np.zeros(2, dtype=np.float64)
    prev = frames[0]
    height, width = prev.shape
    for frame in frames[1:]:
        if frame.shape != (height, width):
            frame = cv2.resize(frame, (width, height))
        delta, response = cv2.phaseCorrelate(prev.astype(np.float32), frame.astype(np.float32))
        if abs(delta[0]) < 8 and abs(delta[1]) < 8 and response > 0.08:
            shift = shift + np.array(delta, dtype=np.float64)
        matrix = np.float32([[1, 0, -shift[0]], [0, 1, -shift[1]]])
        warped = cv2.warpAffine(
            frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        stab.append(warped)
        prev = frame
    return stab


def _choose_circle(frames: list[np.ndarray]) -> tuple[int, int, int] | None:
    """Круг окуляра. Берём тот кадр, где ободок темнее середины сильнее всего."""
    indexes = sorted({min(len(frames) - 1, int(len(frames) * part)) for part in (0.18, 0.35, 0.5, 0.68)})
    candidates = [frames[i] for i in indexes]
    best = None
    best_contrast = 8.0
    for image in candidates:
        found = _fit_circle(image)
        if found is None:
            continue
        contrast = _circle_contrast(image, *found)
        if contrast > best_contrast:
            best_contrast = contrast
            best = found
    return best


def _fit_circle(gray: np.ndarray) -> tuple[int, int, int] | None:
    """Центр светлого поля и радиус, на котором яркость падает к ободку.

    Стол справа почти белый и связан с краем кадра, слева и снизу — чёрная
    оправа. Середина между ними и есть окуляр.
    """
    height, width = gray.shape
    paper = _flood_from_border(gray > 230, right=True, bottom=False, left=False)
    border = _flood_from_border(gray < 28, right=False, bottom=True, left=True)
    seed = (gray > 55) & ~paper & ~border
    seed_u8 = cv2.morphologyEx(seed.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    ys, xs = np.nonzero(seed_u8)
    if len(xs) < 300:
        return None
    cx = int(np.median(xs))
    cy = int(np.median(ys))
    yy, xx = np.ogrid[:height, :width]
    rad = np.hypot(xx - cx, yy - cy)
    limit = int(min(cx, cy, width - 1 - cx, height - 1 - cy))
    if limit < 30:
        return None
    profile = []
    for radius in range(8, limit):
        band = (rad >= radius - 1.5) & (rad < radius + 1.5)
        if int(band.sum()) < 20:
            break
        profile.append(float(gray[band].mean()))
    if len(profile) < 12:
        return None
    level = float(np.median(profile[:8]))
    below = np.where(np.asarray(profile) < level * 0.62)[0]
    radius = int(below[0]) + 8 if len(below) else 8 + len(profile) - 1
    if radius < min(height, width) * 0.12 or radius > min(height, width) * 0.62:
        return None
    return cx, cy, radius


def _flood_from_border(mask: np.ndarray, *, right: bool, bottom: bool, left: bool) -> np.ndarray:
    height, width = mask.shape
    image = mask.astype(np.uint8) * 255
    flood = np.zeros((height + 2, width + 2), np.uint8)
    seeds = []
    if right:
        seeds.extend((width - 1, y) for y in range(0, height, 3))
    if left:
        seeds.extend((0, y) for y in range(0, height, 3))
    if bottom:
        seeds.extend((x, height - 1) for x in range(0, width, 3))
    for x, y in seeds:
        if image[y, x] == 255:
            cv2.floodFill(image, flood, (int(x), int(y)), 128)
    return image == 128


def _circle_contrast(gray: np.ndarray, cx: int, cy: int, radius: int) -> float:
    height, width = gray.shape
    yy, xx = np.ogrid[:height, :width]
    rad = np.hypot(xx - cx, yy - cy)
    inside = rad <= radius * 0.55
    ring = (rad >= radius * 0.9) & (rad <= radius * 1.08)
    ring = ring & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    if int(inside.sum()) < 200 or int(ring.sum()) < 40:
        return -1e9
    return float(gray[inside].mean() - gray[ring].mean())


def _motion_scores(frames, times, circle):
    """Средняя разница самых живых пикселей ровного фона внутри окуляра."""
    height, width = frames[0].shape
    if circle is None:
        mask = np.zeros((height, width), np.uint8)
        cv2.ellipse(mask, (width // 2, height // 2), (width // 5, height // 5), 0, 0, 360, 255, -1)
    else:
        cx, cy, radius = circle
        mask = np.zeros((height, width), np.uint8)
        cv2.circle(mask, (cx, cy), max(8, int(radius * 0.84)), 255, -1)

    # Царапины и прилипший мусор дают ложную дрожь на любом сдвиге камеры.
    # У клетки, наоборот, фон под ней ровный: в усреднённом кадре её нет.
    sample = np.stack(frames[:: max(1, len(frames) // 40)]).astype(np.float32)
    median = np.median(sample, axis=0)
    grad_x = cv2.Sobel(median, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(median, cv2.CV_32F, 0, 1, ksize=3)
    smooth = (mask > 0) & (np.hypot(grad_x, grad_y) < 36)
    if int(smooth.sum()) < 200:
        smooth = mask > 0

    scores = []
    score_times = []
    prev = None
    hot_count = max(8, int(0.008 * int(smooth.sum())))
    for frame, t in zip(frames, times):
        level = float(np.median(frame[mask > 0]))
        normalized = frame.astype(np.float32) - level
        if prev is not None:
            delta = np.abs(normalized - prev)
            values = delta[smooth]
            # Весь круг дёрнулся разом — это телефон, а не клетка.
            if float(np.median(values)) > 12:
                scores.append(np.nan)
            else:
                top = np.partition(values, -hot_count)[-hot_count:]
                scores.append(float(top.mean()))
            score_times.append(t)
        prev = normalized
    return np.asarray(score_times, dtype=np.float64), np.asarray(scores, dtype=np.float64)


def _odd_window(times: np.ndarray, seconds: float) -> int:
    if len(times) < 2:
        return 3
    dt = float(np.median(np.diff(times)))
    window = int(round(seconds / max(dt, 1e-3)))
    window = max(3, window)
    if window % 2 == 0:
        window += 1
    return window


def _nanmedian_filter(values: np.ndarray, window: int) -> np.ndarray:
    if len(values) == 0:
        return values.copy()
    half = window // 2
    out = np.empty(len(values), dtype=np.float64)
    for i in range(len(values)):
        chunk = values[max(0, i - half) : min(len(values), i + half + 1)]
        chunk = chunk[np.isfinite(chunk)]
        out[i] = float(np.median(chunk)) if len(chunk) else np.nan
    return out


def _suppress_spikes(scores: np.ndarray, times: np.ndarray) -> np.ndarray:
    """Толчок телефона даёт короткий пик на всём поле. Клетка так не умеет."""
    if len(scores) < 5:
        return scores.copy()
    base = _nanmedian_filter(scores, _odd_window(times, 8.0))
    out = scores.copy()
    finite = np.isfinite(out) & np.isfinite(base)
    limit = np.maximum(base * 3.2, base + 14)
    out[finite & (out > limit)] = np.nan
    return out


def _threshold(scores: np.ndarray, times: np.ndarray) -> float:
    finite = scores[np.isfinite(scores) & (times >= times[0] + 3.0)]
    if len(finite) < 8:
        finite = scores[np.isfinite(scores)]
    if len(finite) == 0:
        return 1.0
    # Пол — самые тихие секунды ролика. Порог чуть выше него:
    # так отмечается само замирание, а не первое замедление.
    floor = float(np.percentile(finite, 8))
    capped = finite[finite <= np.percentile(finite, 90)]
    active = float(np.percentile(capped if len(capped) else finite, 72))
    return floor + 0.14 * max(active - floor, 0.0)


def _terminal_stop(times, scores, threshold, min_still_sec):
    if len(scores) == 0 or not np.any(np.isfinite(scores)):
        return None, 0.0

    known = np.isfinite(scores)
    quiet = known & (scores <= threshold)
    # Короткая вспышка внутри тишины не разрывает остановку.
    quiet = _fill_internal_gaps(quiet, times, 2.0)

    runs = _true_runs(quiet, times)
    runs = [run for run in runs if run[2] >= min_still_sec]
    if not runs:
        return None, 0.0
    # Остановка — не любая длинная тишина, а та, где поле стало настолько
    # же тихим, как в самый спокойный кусок ролика. Если таких несколько,
    # берём более раннюю: это первое замирание, а не поздний толчок камеры.
    ranked = []
    for start, end, length in runs:
        before = scores[:start]
        before = before[np.isfinite(before)]
        if len(before) < 3 or float(np.median(before)) < threshold * 1.35:
            continue
        during = scores[start:end]
        during = during[np.isfinite(during)]
        if len(during) == 0:
            continue
        ranked.append((float(np.median(during)), -length, start, end))
    if not ranked:
        return None, 0.0
    best_level = min(item[0] for item in ranked)
    close = [item for item in ranked if item[0] <= best_level * 1.2 + 0.5]
    # Из одинаково тихих кусков берём тот, что начался раньше:
    # это первое замирание, а не поздний сдвиг камеры.
    close.sort(key=lambda item: item[2])
    _quiet_level, _neg_len, start, end = close[0]
    stop_at = float(times[start])
    before = scores[:start]
    before = before[np.isfinite(before) & (before > threshold)]
    during = scores[start:end]
    during = during[np.isfinite(during)]
    if len(before) == 0 or len(during) == 0:
        return None, 0.0
    active_level = float(np.median(before))
    quiet_level = float(np.median(during))
    if active_level <= 1e-6:
        return None, 0.0
    confidence = float(np.clip((active_level - quiet_level) / active_level, 0.0, 1.0))
    if confidence < 0.2:
        return None, confidence
    return stop_at, confidence


def _true_runs(mask: np.ndarray, times: np.ndarray) -> list[tuple[int, int, float]]:
    runs = []
    index = 0
    while index < len(mask):
        if not mask[index]:
            index += 1
            continue
        end = index
        while end < len(mask) and mask[end]:
            end += 1
        length = float(times[end - 1] - times[index])
        runs.append((index, end, length))
        index = end
    return runs


def _fill_internal_gaps(mask: np.ndarray, times: np.ndarray, max_gap: float) -> np.ndarray:
    """Заполнить короткие дырки False внутри серии True. Края серии не трогает."""
    out = mask.copy()
    index = 0
    while index < len(out):
        if out[index]:
            index += 1
            continue
        end = index
        while end < len(out) and not out[end]:
            end += 1
        has_before = index > 0 and out[index - 1]
        has_after = end < len(out) and out[end]
        if has_before and has_after and float(times[end - 1] - times[index]) <= max_gap:
            out[index:end] = True
        index = end
    return out

