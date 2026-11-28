"""Entry point: python track_objects.py --input video.mp4 (see README.md)."""

import sys

from yolotrack.cli import main

if __name__ == "__main__":
    sys.exit(main())
