# tests/

These scripts arrived with upstream PR #452 (the IP-camera monitoring app) and
were previously sitting loose in the repository root.

**They are manual verification scripts, not an automated test suite.** Despite the
`test_*.py` names and `test_*` function names, they:

- contain no assertions — they print results and return `True`/`False`
- require hardware, network services or large downloads: a CUDA GPU, an attached
  camera or RTSP stream, a running MongoDB, a running `web_app.py`, and the
  GroundingDINO checkpoints under `weights/`
- shell out to root-level scripts such as `convert_to_yolo_format.py`

Running `pytest tests/` will therefore collect them but tell you very little. Run
them individually instead:

```bash
python tests/test_gpu_mode.py
```

Each script re-anchors `sys.path` and the working directory to the repository
root on import, so it can be run from anywhere.

| Script | Needs |
| --- | --- |
| `test_camera_mode.py` | camera / OpenCV, optional OpenAI key |
| `test_conversion.py` | checkpoint in `weights/`, images in `medSample/` |
| `test_frame_extraction.py` | a source video |
| `test_gpu_mode.py` | CUDA GPU and the compiled `groundingdino._C` extension |
| `test_iou_filtering.py` | checkpoint in `weights/`, images in `medSample/` |
| `test_mongodb_api.py` | running MongoDB and `web_app.py` |
| `test_multi_detection.py` | checkpoint in `weights/`, images in `medSample/` |

There is currently no automated test suite for the GroundingDINO library itself.
The dashboards vendored by PR #452 do have real suites, under
`helper-dashboard/tests/`, `nl-prometheus-dashboard/backend/tests/` and
`mcp-grafana/`.
