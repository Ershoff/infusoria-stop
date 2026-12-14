# -*- coding: utf-8 -*-
"""Момент, когда инфузория в поле микроскопа перестала двигаться.

Два этапа. Сначала по компактному движению в светлом центре окуляра
находим конец сильного плавания (наводка образца в начале не считается).
Потом в окне вокруг этой оценки следим за самой тёмной клеткой: вычитаем
скользящий фон, держим компактное пятно и смотрим, когда оно перестаёт
смещаться. Если трек клетки молчит, остаётся оценка по потоку.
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
    # Поток считаем к одному опорному кадру — так короткие смерти стабильнее.
    flow = _motion_to_ref(frames, times, circle)
    flow_smooth = _smooth(times, flow, 2.5)
    rough, _conf, flow_thr = _flow_stop(times, flow_smooth, min_still_sec)

    # Клетку ведём на покадровом выравнивании — иначе на длинных роликах
    # теряется регистрация и хвост плавания.
    aligned, shifts, centers = _align_sequence(frames, times, circle)
    cell = _cell_activity(aligned, times, centers, circle[2], shifts)
    cell_smooth = _smooth(times, cell, 2.0)
    stop, confidence, threshold = _hybrid_stop(
        times, flow_smooth, cell_smooth, rough, flow_thr, min_still_sec
    )

    plot_scores = np.where(np.isfinite(cell_smooth), cell_smooth, flow_smooth)

    return StopResult(
        time_sec=stop,
        duration_sec=float(times[-1]) if len(times) else 0.0,
        confidence=confidence,
        fps=fps,
        frame_count=frame_count,
        times=times,
        scores=plot_scores,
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
        patch = blur[
            int(max(0, cy - 12)) : int(min(height, cy + 13)),
            int(max(0, cx - 12)) : int(min(width, cx + 13)),
        ]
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


def _align_sequence(frames, times, circle):
    """Выравнивание кадр-к-кадру: круг едет за камерой, поздние кадры не теряются."""
    height, width = frames[0].shape
    cx, cy, radius = circle
    aligned: list[np.ndarray | None] = [frames[0]]
    shifts = np.zeros(len(frames), dtype=np.float64)
    centers = np.zeros((len(frames), 2), dtype=np.float64)
    centers[0] = (cx, cy)
    for i in range(1, len(frames)):
        prev = frames[i - 1]
        frame = frames[i]
        if frame.shape != prev.shape:
            aligned.append(None)
            shifts[i] = np.nan
            centers[i] = centers[i - 1]
            continue
        (dx, dy), response = cv2.phaseCorrelate(prev.astype(np.float32), frame.astype(np.float32))
        step = math.hypot(dx, dy)
        shifts[i] = step
        if response >= 0.03 and step <= 16:
            centers[i] = centers[i - 1] + (dx, dy)
        else:
            centers[i] = centers[i - 1]
        # накопленный сдвиг от первого кадра
        total = centers[i] - centers[0]
        if response < 0.03 or step > 18:
            aligned.append(None)
            continue
        matrix = np.float32([[1, 0, -total[0]], [0, 1, -total[1]]])
        warped = cv2.warpAffine(
            frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        aligned.append(warped)
    return aligned, shifts, centers


def _field_mask(gray: np.ndarray, cx: float, cy: float, radius: float) -> np.ndarray:
    height, width = gray.shape
    yy, xx = np.ogrid[:height, :width]
    rad = np.hypot(xx - cx, yy - cy)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mask = (rad < radius * 0.58) & (gray > 130) & (np.hypot(gx, gy) < 32)
    mask &= (xx >= 2) & (xx < width - 2) & (yy >= 2) & (yy < height - 2)
    if int(mask.sum()) < 350:
        mask = (rad < radius * 0.5) & (xx >= 0) & (xx < width) & (yy >= 0) & (yy < height)
    return mask


def _motion_to_ref(frames, times, circle):
    """Компактное движение относительно одного опорного кадра."""
    height, width = frames[0].shape
    cx, cy, radius = circle
    pad = radius * 1.05
    x0, y0 = int(max(0, cx - pad)), int(max(0, cy - pad))
    x1, y1 = int(min(width, cx + pad)), int(min(height, cy + pad))
    ref_i = int(np.argmin(np.abs(times - float(times[-1]) * 0.4)))
    ref = frames[ref_i][y0:y1, x0:x1].astype(np.float32)
    field = _field_mask(frames[ref_i], cx, cy, radius)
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
        aligned = cv2.warpAffine(
            frame, matrix, (width, height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        earlier = None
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


def _cell_activity(aligned, times, centers, radius, shifts):
    """Активность самой клетки: энергия тёмного пятна × скорость смещения."""
    height, width = aligned[0].shape if aligned[0] is not None else (1, 1)
    cx0, cy0 = float(centers[0, 0]), float(centers[0, 1])
    # Индексы годных кадров для скользящего фона.
    good = [
        i
        for i, frame in enumerate(aligned)
        if frame is not None and np.isfinite(shifts[i]) and shifts[i] < 12 and times[i] > 12
    ]
    if len(good) < 12:
        return np.full(len(times), np.nan)

    scores = np.full(len(times), np.nan)
    prev_xy = None
    prev_t = None
    # Кэш фона: пересчитываем раз в ~2 с.
    bg = None
    bg_until = -1.0
    for i in good:
        moment = float(times[i])
        frame = aligned[i]
        assert frame is not None
        if bg is None or moment >= bg_until:
            # Фон — медиана кадров за 8–28 с до текущего: клетка ещё плавает и размазывается.
            hist = [j for j in good if moment - 28 <= times[j] <= moment - 8]
            if len(hist) < 8:
                hist = [j for j in good if times[j] < moment - 2][-40:]
            if len(hist) < 6:
                continue
            step = max(1, len(hist) // 24)
            stack = np.stack([aligned[j].astype(np.float32) for j in hist[::step]])
            bg = np.median(stack, axis=0)
            bg_until = moment + 4.0
        mask = _field_mask(frame, cx0, cy0, radius)
        dark = np.clip(bg - frame.astype(np.float32), 0, None)
        dark[~mask] = 0
        dark = cv2.GaussianBlur(dark, (0, 0), 1.5)
        vals = dark[mask]
        if vals.size < 40:
            prev_xy = None
            continue
        thr = max(5.0, float(np.percentile(vals, 99.3)))
        blob = (dark >= thr).astype(np.uint8)
        num, labels, stats, cents = cv2.connectedComponentsWithStats(blob, 8)
        best = None
        for lab in range(1, num):
            area = int(stats[lab, cv2.CC_STAT_AREA])
            if area < 3 or area > 100:
                continue
            bx = float(cents[lab, 0])
            by = float(cents[lab, 1])
            iy, ix = int(round(by)), int(round(bx))
            if not (0 <= iy < height and 0 <= ix < width and mask[iy, ix]):
                continue
            strength = float(dark[labels == lab].mean()) * math.sqrt(area)
            if prev_xy is not None:
                dist = math.hypot(bx - prev_xy[0], by - prev_xy[1])
                if dist > 30:
                    continue
                strength *= 1.2 - 0.6 * (dist / 30)
            if best is None or strength > best[0]:
                best = (strength, bx, by, area, lab)
        if best is None:
            prev_xy = None
            continue
        _strength, bx, by, area, lab = best
        energy = float(dark[labels == lab].sum()) / max(area, 1)
        speed = 0.0
        if prev_xy is not None and prev_t is not None and 0.05 < moment - prev_t < 1.6:
            jump = math.hypot(bx - prev_xy[0], by - prev_xy[1])
            if jump < 28:
                speed = jump / (moment - prev_t)
        prev_xy = (bx, by)
        prev_t = moment
        # Считаем только смещение пятна. Стоячий мусор после смерти не двигается
        # сам — у него «скорость» то нулевая, то телепорт, его отсекает порог jump.
        if speed >= 1.6:
            scores[i] = energy * (0.4 + min(speed, 30.0) / 30.0)
    return scores


def _smooth(times: np.ndarray, values: np.ndarray, half: float) -> np.ndarray:
    out = np.full(len(values), np.nan, dtype=np.float64)
    for i, moment in enumerate(times):
        window = (times >= moment - half) & (times <= moment + half) & np.isfinite(values)
        if int(window.sum()) >= 3:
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


def _flow_stop(times: np.ndarray, scores: np.ndarray, min_still: float):
    usable = (times > 18) & np.isfinite(scores)
    if int(usable.sum()) < 20:
        return None, 0.0, 0.0
    floor = float(np.percentile(scores[usable], 12))
    peak = float(np.percentile(scores[usable], 99))
    span = peak - floor
    if span < 0.03:
        return None, 0.0, floor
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


def _hybrid_stop(
    times: np.ndarray,
    flow: np.ndarray,
    cell: np.ndarray,
    rough: float | None,
    flow_thr: float,
    min_still: float,
):
    """Уточнить остановку по треку клетки в окне вокруг грубой оценки."""
    if rough is None:
        return _cell_stop_window(times, cell, 18.0, float(times[-1]), min_still, flow_thr)

    lo = max(18.0, rough - 10.0)
    hi = min(float(times[-1]), rough + 45.0)
    refined, conf, thr = _cell_stop_window(times, cell, lo, hi, min_still, flow_thr)
    if refined is None:
        return rough, 0.45, flow_thr
    if refined < rough - 6:
        return rough, conf, thr
    if refined <= rough + 8:
        return refined, conf, thr
    # Длинное продление: клетка плыла и до rough, и после, и к концу окна затихла.
    prior = (times >= rough - 12) & (times <= rough) & np.isfinite(cell)
    after = (times > rough) & (times <= refined) & np.isfinite(cell)
    if int(prior.sum()) < 3 or int(after.sum()) < 6:
        return rough, conf, thr
    dt = max(float(np.median(np.diff(times))), 0.05)
    coverage = float(after.sum()) * dt / max(refined - rough, 1.0)
    if coverage < 0.22:
        return rough, conf, thr
    head = cell[(times > rough) & (times <= min(rough + 8, refined)) & np.isfinite(cell)]
    tail = cell[(times >= max(rough, refined - 8)) & (times <= refined) & np.isfinite(cell)]
    if len(head) < 3 or len(tail) < 3:
        return rough, conf, thr
    head_med = float(np.median(head))
    tail_med = float(np.median(tail))
    # Яркий остаток после грубой оценки — почти всегда мусор/царапина, не клетка.
    # У настоящей клетки в этом месте энергия обычно единицы, не десятки.
    if head_med > 20.0:
        return rough, conf, thr
    if tail_med > head_med * 1.05:
        return rough, conf, thr
    return refined, conf, thr


def _cell_stop_window(
    times: np.ndarray,
    cell: np.ndarray,
    lo: float,
    hi: float,
    min_still: float,
    fallback_thr: float,
):
    usable = (times >= lo) & (times <= hi) & np.isfinite(cell)
    if int(usable.sum()) < 10:
        return None, 0.0, fallback_thr
    floor = float(np.percentile(cell[usable], 18))
    peak = float(np.percentile(cell[usable], 92))
    span = peak - floor
    if span < 0.5:
        return None, 0.0, fallback_thr
    active = floor + 0.28 * span
    quiet = floor + 0.12 * span
    alive = usable & (cell > active)
    last = None
    peak_h = 0.0
    last_end = None
    for start, end in _runs(alive, times, 4.0):
        if times[end] - times[start] < 0.6:
            continue
        height = float(np.nanmax(cell[start : end + 1]))
        if last_end is not None and times[start] - last_end > 14 and height < peak_h * 0.5:
            continue
        peak_h = max(peak_h, height)
        stop_here = None
        for i in range(end, len(times)):
            if times[i] > hi + 1:
                break
            if times[i] + min_still > times[-1] + 0.5:
                break
            window = (times >= times[i]) & (times < times[i] + min_still) & np.isfinite(cell)
            if int(window.sum()) < 3:
                continue
            if float(np.median(cell[window])) <= quiet:
                stop_here = float(times[i])
                break
        if stop_here is not None:
            last = stop_here
            last_end = stop_here
    if last is None:
        return None, 0.0, quiet
    before = cell[(times >= last - 8) & (times < last) & np.isfinite(cell)]
    after = cell[(times >= last) & (times < last + min_still) & np.isfinite(cell)]
    if len(before) == 0 or len(after) == 0 or float(np.median(before)) <= 1e-6:
        confidence = 0.55
    else:
        confidence = float(np.clip((np.median(before) - np.median(after)) / np.median(before), 0.0, 1.0))
    return last, confidence, quiet
