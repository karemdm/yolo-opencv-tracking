"""Command-line interface."""

import argparse
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

from yolotrack.detector import PersonDetector, cuda_available, device_argument
from yolotrack.model import load_model
from yolotrack.stats import StatsCollector
from yolotrack.tracking import MultiTracker, TrackingConfig, available_trackers
from yolotrack.video import VideoError, process_video, resolve_output_path

DEFAULT_TRACKER = "KCF"


def unit_float(text: str) -> float:
    """Parse a float in [0, 1] (argparse type).

    Args:
        text: The command-line value.

    Returns:
        The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the value is not a number in [0, 1].
    """
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a number: {text!r}") from None
    if not 0.0 <= value <= 1.0:
        raise argparse.ArgumentTypeError(f"must be between 0 and 1, got {text}")
    return value


def whole_number(text: str, minimum: int) -> int:
    """Parse an integer that must be at least ``minimum``.

    Args:
        text: The command-line value.
        minimum: Smallest accepted value.

    Returns:
        The parsed value.

    Raises:
        argparse.ArgumentTypeError: If the value is not an integer or is too small.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not an integer: {text!r}") from None
    if value < minimum:
        raise argparse.ArgumentTypeError(f"must be at least {minimum}, got {text}")
    return value


def non_negative_int(text: str) -> int:
    """Parse an integer >= 0 (argparse type).

    Args:
        text: The command-line value.

    Returns:
        The parsed value.
    """
    return whole_number(text, 0)


def positive_int(text: str) -> int:
    """Parse an integer >= 1 (argparse type).

    Args:
        text: The command-line value.

    Returns:
        The parsed value.
    """
    return whole_number(text, 1)


def build_parser(trackers: Optional[Sequence[str]] = None) -> argparse.ArgumentParser:
    """Build the argument parser.

    Args:
        trackers: Tracker names offered by --tracker (default: those the OpenCV build has).

    Returns:
        The parser.
    """
    names = list(trackers) if trackers is not None else list(available_trackers())
    parser = argparse.ArgumentParser(
        description="Track people in a video with YOLOv8 detection and OpenCV trackers.",
    )
    parser.add_argument("--input", type=str, required=True, help="Input video path")
    parser.add_argument(
        "--output",
        type=str,
        default="",
        help="Output video file or directory; by default NAME_proc.EXT next to the input",
    )
    parser.add_argument("--model", type=str, default="yolov8n.pt", help="YOLO weights")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto", help="Inference device")
    parser.add_argument("--conf", type=unit_float, default=0.25, help="Minimum detector confidence")
    parser.add_argument("--start_frame", type=non_negative_int, default=0, help="First frame to process")
    parser.add_argument("--frames", type=positive_int, default=None, help="Maximum number of frames to process; all by default")
    parser.add_argument(
        "--tracker",
        type=str,
        default=DEFAULT_TRACKER,
        choices=names or None,
        help="OpenCV tracker type",
    )
    parser.add_argument("--track_high_thresh", type=unit_float, default=0.7, help="IoU for a strong match")
    parser.add_argument(
        "--track_low_thresh",
        type=unit_float,
        default=0.3,
        help="Minimum IoU for an intermediate match (must not exceed --track_high_thresh)",
    )
    parser.add_argument("--match_thresh", type=unit_float, default=0.3, help="IoU an intermediate match must exceed")
    parser.add_argument(
        "--new_track_thresh", type=unit_float, default=0.5, help="Minimum detection confidence to start a new tracker"
    )
    parser.add_argument(
        "--track_buffer", type=positive_int, default=30, help="Frames without a match after which a tracker is removed"
    )
    parser.add_argument(
        "--no_reinit",
        dest="reinit",
        action="store_false",
        help="Do not re-initialise a matched tracker on its detection box",
    )
    parser.add_argument("--stats", type=str, default=None, help="Write per-frame statistics to this JSON file")
    return parser


def markdown_arguments_table(parser: argparse.ArgumentParser) -> str:
    """Render the parser options as a Markdown table (used for the README).

    Args:
        parser: The parser built by ``build_parser``.

    Returns:
        The table, one row per option.
    """
    rows = ["| Argument | Default | Description |", "|---|---|---|"]
    for action in parser._actions:
        if not action.option_strings or action.dest == "help":
            continue
        name = f"`{action.option_strings[0]}`"
        if action.required:
            default = "*(required)*"
        elif action.dest == "reinit":
            default = "*(flag)*"
        elif action.default in (None, ""):
            default = "*(none)*"
        else:
            default = f"`{action.default}`"
        rows.append(f"| {name} | {default} | {action.help} |")
    return "\n".join(rows)


def format_elapsed(seconds: float) -> str:
    """Format a duration as ``Xh Ym Zs``.

    Args:
        seconds: Duration in seconds.

    Returns:
        The formatted text.
    """
    total = int(seconds)
    return f"{total // 3600}h {(total % 3600) // 60}m {total % 60}s"


def validate(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Check the combinations of arguments that single-value types cannot.

    Args:
        args: Parsed arguments.
        parser: The parser, used to report errors (exit code 2).
    """
    if not args.input.strip():
        parser.error("no input video given")
    if args.track_low_thresh > args.track_high_thresh:
        parser.error("--track_low_thresh must not exceed --track_high_thresh")
    if args.new_track_thresh < args.conf:
        print(
            f"Warning: --new_track_thresh ({args.new_track_thresh}) is below --conf ({args.conf}); "
            "the detector never reports weaker detections, so --conf is the effective minimum.",
            file=sys.stderr,
        )
    if args.tracker not in available_trackers():
        parser.error(f"tracker {args.tracker} is not available in this OpenCV build")


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the command-line tool.

    Args:
        argv: Arguments (default: ``sys.argv[1:]``).

    Returns:
        The process exit code: 0 on success, 1 on a runtime error such as an unreadable video or
        an unwritable file (argparse exits 2 itself).
    """
    start_time = time.time()
    parser = build_parser()
    args = parser.parse_args(argv)
    validate(args, parser)

    try:
        if not Path(args.input).is_file():
            raise VideoError(f"input video not found: {args.input}")
        output = resolve_output_path(args.input, args.output)
        if args.stats and Path(args.stats).resolve() in (output.resolve(), Path(args.input).resolve()):
            raise VideoError("--stats must be a different file from the input and output videos")
        if args.device == "cuda" and not cuda_available():
            raise VideoError("--device cuda was given but CUDA is not available")
        output.parent.mkdir(parents=True, exist_ok=True)
        model = load_model(args.model)
        detector = PersonDetector(model, args.conf, device_argument(args.device))
        config = TrackingConfig(
            args.track_high_thresh,
            args.track_low_thresh,
            args.match_thresh,
            args.new_track_thresh,
            args.track_buffer,
            args.reinit,
        )
        tracker = MultiTracker(available_trackers()[args.tracker], config)
        stats = StatsCollector() if args.stats else None
        frames = process_video(args.input, output, detector, tracker, args.start_frame, args.frames, stats)
        elapsed = time.time() - start_time
        print(f"Done. {frames} frames saved to {output}")
        if stats is not None:
            settings = {**vars(args), "output": str(output)}
            stats.write(args.stats, settings, elapsed)
            print(f"Statistics saved to {args.stats}")
    except (VideoError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    print(f"Elapsed time: {format_elapsed(elapsed)}")
    return 0
