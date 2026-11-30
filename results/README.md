# Results

Outputs of `track_objects.py` on [`samples/abbey_road_day_20s.mp4`](../samples/abbey_road_day_20s.mp4) with `yolov8n.pt` and the default thresholds. Each video has a statistics file with the same name (see [Statistics](../README.md#statistics)). The videos were re-encoded to H.264 to reduce their size.

| Files | Command |
|---|---|
| `abbey_road_KCF.*` | `python track_objects.py --input samples/abbey_road_day_20s.mp4 --output results/abbey_road_KCF.mp4 --device cpu --stats results/abbey_road_KCF.json` |
| `abbey_road_noreinit_KCF.*` | `python track_objects.py --input samples/abbey_road_day_20s.mp4 --output results/abbey_road_noreinit_KCF.mp4 --device cpu --no_reinit --stats results/abbey_road_noreinit_KCF.json` |
| `abbey_road_CSRT.*` | `python track_objects.py --input samples/abbey_road_day_20s.mp4 --output results/abbey_road_CSRT.mp4 --device cpu --tracker CSRT --stats results/abbey_road_CSRT.json` |
| `abbey_road_MIL.*` | `python track_objects.py --input samples/abbey_road_day_20s.mp4 --output results/abbey_road_MIL.mp4 --device cpu --tracker MIL --stats results/abbey_road_MIL.json` |

`docs/assets/demo.gif` (6 s, 720×405, 10 FPS) is a crop of `abbey_road_KCF.mp4`, from 8 s.
