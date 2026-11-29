"""Per-frame statistics and the JSON report written by --stats."""

import json
from pathlib import Path
from typing import Any

from yolotrack.tracking import FrameResult

PATH_SETTINGS = ("input", "output", "model", "stats")


def sanitize_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Reduce the path settings to file names, so reports carry no directory layout.

    Args:
        settings: Setting name to value.

    Returns:
        A copy where the values of ``PATH_SETTINGS`` keep only their file name.
    """
    clean = dict(settings)
    for key in PATH_SETTINGS:
        if clean.get(key):
            clean[key] = Path(str(clean[key])).name
    return clean


def _mean(frames: list[dict[str, int]], key: str) -> float:
    """Mean of a per-frame counter.

    Args:
        frames: Per-frame records.
        key: Counter name.

    Returns:
        The mean rounded to 3 decimals, or 0.0 without frames.
    """
    return round(sum(f[key] for f in frames) / len(frames), 3) if frames else 0.0


def _peak(frames: list[dict[str, int]], key: str) -> int:
    """Maximum of a per-frame counter.

    Args:
        frames: Per-frame records.
        key: Counter name.

    Returns:
        The maximum, or 0 without frames.
    """
    return max((f[key] for f in frames), default=0)


class StatsCollector:
    """Collects one record per processed frame and builds the summary."""

    def __init__(self) -> None:
        self.frames: list[dict[str, int]] = []
        self.ids: set[int] = set()

    def record(self, frame_index: int, result: FrameResult) -> None:
        """Store the outcome of one frame.

        Args:
            frame_index: Index of the frame in the source video.
            result: What the tracker did in this frame.
        """
        self.frames.append(
            {
                "frame": frame_index,
                "detections": result.detections,
                "matched": result.matched,
                "new_tracks": result.new_tracks,
                "ignored": result.ignored,
                "active_trackers": result.active,
            }
        )
        self.ids.update(track_id for track_id, _ in result.associations)

    def summary(self, settings: dict[str, Any], elapsed_seconds: float) -> dict[str, Any]:
        """Build the summary block.

        Args:
            settings: The run settings (paths are reduced to file names).
            elapsed_seconds: Wall-clock duration of the run.

        Returns:
            The summary with frame count, unique IDs, mean/max per frame and settings.
        """
        return {
            "frames": len(self.frames),
            "unique_ids": len(self.ids),
            "detections_mean": _mean(self.frames, "detections"),
            "detections_max": _peak(self.frames, "detections"),
            "active_trackers_mean": _mean(self.frames, "active_trackers"),
            "active_trackers_max": _peak(self.frames, "active_trackers"),
            "elapsed_seconds": round(elapsed_seconds, 3),
            "settings": sanitize_settings(settings),
        }

    def write(self, path: str, settings: dict[str, Any], elapsed_seconds: float) -> None:
        """Write the report as JSON.

        Args:
            path: Destination file; its folder is created if needed.
            settings: The run settings.
            elapsed_seconds: Wall-clock duration of the run.
        """
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        report = {"summary": self.summary(settings, elapsed_seconds), "frames": self.frames}
        target.write_text(json.dumps(report, indent=2), encoding="utf-8")
