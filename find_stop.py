# -*- coding: utf-8 -*-
"""Когда инфузория в ролике перестала двигаться.

Один файл:

    python find_stop.py "ролик.mp4"

Все ролики в папке:

    python find_stop.py "data\\videos"

Рядом с роликом можно положить график оценки движения:

    python find_stop.py "ролик.mp4" --plot
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from infusoria import find_stop


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Найти момент, когда инфузория в кадре перестала двигаться."
    )
    parser.add_argument("path", type=Path, help="Видеофайл или папка с роликами")
    parser.add_argument(
        "--plot",
        action="store_true",
        help="Сохранить график оценки движения рядом с роликом (нужен matplotlib)",
    )
    parser.add_argument(
        "--min-still",
        type=float,
        default=5.0,
        help="Сколько секунд тишины нужно, чтобы засчитать остановку (по умолчанию 5)",
    )
    args = parser.parse_args(argv)

    videos = _collect(args.path)
    if not videos:
        print(f"Нет видеофайлов: {args.path}", file=sys.stderr)
        return 2

    exit_code = 0
    for video in videos:
        print(f"разбираю {video.name} ...", file=sys.stderr)
        try:
            result = find_stop(video, min_still_sec=args.min_still)
        except (OSError, ValueError) as exc:
            print(f"{video.name}: ошибка: {exc}", file=sys.stderr)
            exit_code = 1
            continue
        if len(videos) > 1:
            print(f"{video.name}")
        print(f"Остановка: {result.format_timestamp()}")
        if result.time_sec is not None:
            print(f"Секунды от начала: {result.time_sec:.2f}")
            print(f"Уверенность: {result.confidence:.2f}")
        print(f"Длительность: {_clock(result.duration_sec)}")
        if len(videos) > 1:
            print()
        if args.plot:
            plot_path = video.with_name(video.stem + "_движение.png")
            _plot(result, plot_path, video.name)
            print(f"График: {plot_path}", file=sys.stderr)
    return exit_code


def _collect(path: Path) -> list[Path]:
    if path.is_file():
        return [path]
    if path.is_dir():
        videos = []
        for pattern in ("*.mp4", "*.mov", "*.avi", "*.mkv"):
            videos.extend(path.glob(pattern))
        return sorted(videos)
    return []


def _clock(seconds: float) -> str:
    seconds = max(0.0, seconds)
    minutes = int(seconds // 60)
    rest = seconds - minutes * 60
    return f"{minutes:02d}:{rest:05.2f}"


def _plot(result, plot_path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(10, 3.4))
    ax.plot(result.times, result.scores, color="#1f4e79", lw=1.4)
    ax.axhline(result.threshold, color="#c47b00", ls="--", lw=1, label="порог")
    if result.time_sec is not None:
        ax.axvline(result.time_sec, color="#9b2226", ls="--", lw=1.2, label="остановка")
    ax.set_xlabel("секунды от начала ролика")
    ax.set_ylabel("движение")
    ax.set_title(title)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(plot_path, dpi=120)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main())
