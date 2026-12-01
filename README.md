# yolo-opencv-tracking

Multi-person tracking in video that combines **YOLOv8 person detection** with **OpenCV single-object trackers** (CSRT, KCF, MIL, ...).
Each detected person gets its own OpenCV tracker and a numeric ID. Detections are matched to trackers frame by frame using IoU, and the annotated video is written to disk.

![KCF tracking on the Abbey Road crossing: each person keeps a numbered box](docs/assets/demo.gif)

## How it works

For every frame of the input video:

```mermaid
flowchart TD
    A["Read frame"] --> B["YOLO: person detections<br/>above --conf"]
    B --> C["Every tracker predicts its box<br/>update fails: keep last box"]
    C --> D["IoU of every detection<br/>with every prediction"]
    D --> E["Keep pairs that pass the<br/>thresholds, best IoU first"]
    E --> F{"Detection<br/>matched?"}
    F -- yes --> G["Tracker keeps its ID<br/>re-initialised on the detection box"]
    F -- no --> H{"Confidence >=<br/>--new_track_thresh?"}
    H -- yes --> I["New tracker, new ID"]
    H -- no --> J["Detection ignored"]
    G --> K["Unmatched trackers: lost + 1<br/>remove at --track_buffer"]
    I --> K
    J --> K
    K --> L["Draw ID and box of<br/>matched detections"]
    L --> M["Write frame"]
    M --> A
```

1. **Detect**: YOLOv8 runs on the frame and keeps only the `person` class (COCO class 0), with confidence at least `--conf`. Boxes are rounded to whole pixels and clipped to the frame; empty boxes are dropped.
2. **Predict**: every active OpenCV tracker is updated on the frame. If the update fails (returns False, an empty box, or raises an OpenCV error) the tracker's last known box is used.
3. **Associate**: every detection is scored (IoU) against every tracker prediction. A pair is a match when its IoU is above 0 and either reaches `--track_high_thresh`, or reaches `--track_low_thresh` and exceeds `--match_thresh` (in practice the larger of the two). Matches are taken greedily from the highest IoU down, so the result does not depend on the order of the detections and a tracker is never matched twice.
4. **Update**: a matched tracker keeps its ID, its box becomes the detection box, and the OpenCV tracker is re-initialised on it (disable with `--no_reinit`). An unmatched detection starts a new tracker and ID if its confidence is at least `--new_track_thresh` and its box is at least 8 px wide and tall (`MIN_TRACK_SIZE`; OpenCV's MIL tracker hangs on boxes of a few pixels); otherwise it is ignored. If OpenCV refuses to initialise a tracker, the detection is ignored (new track) or the old tracker is kept (re-init).
5. **Clean up**: a tracker that goes `--track_buffer` consecutive frames without a match is removed. IDs are never reused.
6. **Draw**: boxes and `ID n` labels of the matched detections are drawn and the frame is written to the output video.

## Installation

Requires Python 3.9+.

Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Windows (PowerShell):

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Windows (cmd):

```bat
python -m venv .venv
.venv\Scripts\activate.bat
pip install -r requirements.txt
```

`opencv-contrib-python` is required for the legacy trackers (MOSSE, MedianFlow, TLD, Boosting) and, depending on the OpenCV version, CSRT and KCF; builds without it only offer the trackers they contain. Do not install it together with `opencv-python`.
The YOLO weights (`yolov8n.pt` by default) are downloaded automatically by Ultralytics on first run.

## Usage

```bash
python track_objects.py --input path/to/video.mp4
```

The output is saved as `NAME_proc.EXT` (same extension as the input, `mp4v` codec) next to the input video, unless `--output` is given: a file path, or a directory (an existing one, or a path ending with `/`, which is created if needed). The output size is the size of the decoded frames, and the frame rate is the input's (30 if the video reports none).

```bash
python track_objects.py --input video.mp4 --output results/ --tracker CSRT --model yolov8s.pt --stats results/stats.json
```

The program exits with code 0 on success, 1 on a runtime error (the input is missing or unreadable, the output or statistics file cannot be written or would overwrite a video, or the video has no frame to process), and 2 on invalid arguments. `--input` must be a video file; streams, URLs and image sequences are not accepted.

### Arguments

| Argument | Default | Description |
|---|---|---|
| `--input` | *(required)* | Input video path |
| `--output` | *(none)* | Output video file or directory; by default NAME_proc.EXT next to the input |
| `--model` | `yolov8n.pt` | YOLO weights |
| `--device` | `auto` | Inference device |
| `--conf` | `0.25` | Minimum detector confidence |
| `--start_frame` | `0` | First frame to process |
| `--frames` | *(none)* | Maximum number of frames to process; all by default |
| `--tracker` | `KCF` | OpenCV tracker type |
| `--track_high_thresh` | `0.7` | IoU for a strong match |
| `--track_low_thresh` | `0.3` | Minimum IoU for an intermediate match (must not exceed --track_high_thresh) |
| `--match_thresh` | `0.3` | IoU an intermediate match must exceed |
| `--new_track_thresh` | `0.5` | Minimum detection confidence to start a new tracker |
| `--track_buffer` | `30` | Frames without a match after which a tracker is removed |
| `--no_reinit` | *(flag)* | Do not re-initialise a matched tracker on its detection box |
| `--stats` | *(none)* | Write per-frame statistics to this JSON file |

Thresholds are in [0, 1], `--track_buffer` and `--frames` are at least 1, `--start_frame` is at least 0, and `--track_low_thresh` must not exceed `--track_high_thresh`.
`--new_track_thresh` below `--conf` has no effect (the detector never reports weaker detections); a warning is printed.
`--device auto` lets Ultralytics choose (CUDA when available, otherwise CPU); `--device cuda` without an available GPU is an error (exit 1).

### Statistics

`--stats PATH` writes a JSON report with one record per processed frame (`frame`, `detections`, `matched`, `new_tracks`, `ignored`, `active_trackers`) and a `summary` (`frames`, `unique_ids`, mean and max of detections and active trackers per frame, `elapsed_seconds`, and the settings used, with paths reduced to file names).

### Tracker options

The choices offered by `--tracker` depend on your OpenCV build; trackers that are not available are hidden automatically.

| Tracker | Notes |
|---|---|
| **CSRT** | most accurate, slower |
| **KCF** | good speed/accuracy trade-off (default) |
| **MIL** | robust to partial occlusion |
| **MOSSE** | very fast, less accurate (legacy) |
| **MedianFlow** | smooth, slow motion (legacy) |
| **TLD** | long-term, slow (legacy) |
| **Boosting** | oldest, mainly for comparison (legacy) |

## Results

[`samples/abbey_road_day_20s.mp4`](samples/README.md) (600 frames of a pedestrian crossing) processed with `yolov8n.pt` and the default thresholds; the videos, statistics files and commands are in [`results/`](results/README.md).

| Run | Unique IDs | Detections per frame (mean / max) | Matched per frame (mean) | Active trackers per frame (mean / max) |
|---|---|---|---|---|
| KCF | 35 | 11.9 / 17 | 10.9 | 12.8 / 16 |
| KCF, `--no_reinit` | 42 | 11.9 / 17 | 10.7 | 13.0 / 16 |
| CSRT | 34 | 11.9 / 17 | 10.9 | 12.9 / 16 |
| MIL | 34 | 11.9 / 17 | 10.9 | 12.8 / 16 |

Re-initialising matched trackers on their detection keeps them on the person, so fewer detections are left unmatched and start a new ID. In the frames checked across the clip, people standing on the pavement keep the same ID throughout; the rider on the motorbike is not detected.

## Limitations

- Association is greedy by IoU, not a globally optimal (Hungarian) assignment; crowded scenes with many overlapping people can still swap IDs.
- There is no appearance model: two people who cross can exchange IDs.
- Only boxes matched to a detection in the current frame are drawn; a tracker that is coasting without a detection is not drawn.
- A detection that overlaps a tracker too little (below the match thresholds) starts a new ID, so a tracker that drifted away from its person can leave a duplicate ID on that person until the old tracker expires.
- Re-initialising every matched tracker on every frame costs time with the slower trackers (CSRT); use `--no_reinit` to keep the OpenCV tracker's own state.
- The output codec is always `mp4v`; the output extension must be one the OpenCV build can write with it.

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
python -m pytest --cov=yolotrack --cov-report=term-missing
```

The tests use synthetic frames and fake models, trackers, captures and writers, so they need no video, no YOLO weights and no inference.

## Project structure

```
track_objects.py        # entry point
yolotrack/
  cli.py                # arguments, validation, exit codes
  video.py              # capture/writer, seeking, drawing, the frame loop
  detector.py           # YOLO results to clipped (x, y, w, h) detections
  model.py              # loads the YOLO weights
  tracking.py           # OpenCV tracker factory, one tracker per person, per-frame update
  association.py        # IoU matching rules and greedy assignment
  geometry.py           # box conversion, clipping, IoU
  stats.py              # --stats JSON report
docs/assets/demo.gif    # demo animation used above
samples/                # input clip and its source
results/                # output videos, --stats JSON and commands
tests/yolotrack/        # one test module per source module (+ fakes.py)
requirements.txt
requirements-dev.txt
pytest.ini
```

## License

[AGPL-3.0](LICENSE), because the project uses [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics) (AGPL-3.0).
