# monitoring/

The IP-camera monitoring and medical-display OCR application introduced by
upstream PR #452. It is a consumer of GroundingDINO, not part of the library —
nothing under `groundingdino/` imports anything here.

These files previously sat loose in the repository root; they were moved here
together because they import one another by bare module name and because
`web_app.py` uses `Flask(__name__)`, which resolves `templates/` and `static/`
relative to this directory.

## Layout

| Path | Purpose |
| --- | --- |
| `web_app.py` | Flask UI; serves `templates/`, reads via `mongo_manager` |
| `video_screen_digit_extractor.py` | main pipeline: frames → detection → OCR → Mongo |
| `video_digit_extractor.py`, `stream.py` | video/RTSP variants |
| `inference_screen_crop.py` | GroundingDINO screen detection and bezel cropping |
| `convert_to_yolo_format.py`, `run_conversion.py` | export detections as YOLO annotations |
| `mongo_manager.py`, `check_db.py`, `debug_mongo.py` | MongoDB access and debugging |
| `medical_mongodb_exporter.py` | Prometheus exporter |
| `batch_screen_crop.py`, `screen_crop_demo.py` | batch and demo entry points |
| `run_medical_analysis_with_monitoring.py` | end-to-end driver |
| `*.sh` | start/stop/run helpers |
| `prometheus.yml`, `alerts/`, `mediamtx.yml`, `docker-compose.monitoring.yml`, `Dockerfile.exporter` | service configuration |
| `templates/`, `static/` | Flask views and assets |
| `device_templates/` | per-device OCR region templates |
| `mongodb_config/` | MongoDB container configuration |

## Running

Every shell script here begins with `cd "$(dirname "$0")"`, so it can be invoked
from any directory:

```bash
./monitoring/start_medical_monitoring.sh
./monitoring/run.sh                        # Flask UI
```

The Python entry points still expect the **repository root** as the working
directory, because they reference `groundingdino/config/...` and `weights/`:

```bash
python monitoring/web_app.py
python monitoring/video_screen_digit_extractor.py --help
```

## Caveats inherited from PR #452

- `run.sh` hard-codes a conda prefix under `/home/cluster/miniforge3` and an
  empty `OPENAI_API_KEY` export.
- `scripts/run_yolo_conversion_examples.sh` and
  `scripts/run_inference_examples.sh` reference a checkpoint under
  `/home/aic/.cache/huggingface/...`.
- Extra runtime dependencies are listed in `requirements/monitoring.txt`; they
  are deliberately kept out of the library's `requirements/runtime.txt`. The
  same set is declared as the `monitoring` feature in `pixi.toml`.
- `run_mcp_grafana.sh` needs the third-party mcp-grafana server. PR #452
  vendored its whole source tree; it now comes from conda-forge instead
  (`pixi add mcp-grafana`), or set `MCP_GRAFANA_BIN` to an existing binary.
- Three defects in `convert_to_yolo_format.py` found while vetting it (blank
  lines in `classes.txt`, ineffective box clamping, and unused image-size
  parameters) are fixed and covered by `tests/test_yolo_conversion.py`.

Documentation for this application lives in `docs/`.
