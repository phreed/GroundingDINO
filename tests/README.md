# tests/

Two different kinds of file live here.

## Automated tests

`pytest tests/` runs these. They need no GPU, no checkpoint and no sample
imagery, and finish in a few seconds.

| File | Covers |
| --- | --- |
| `test_yolo_conversion.py` | `calculate_iou`, `calculate_box_area`, `remove_duplicate_detections`, `get_class_mapping`, `convert_to_yolo_format` from `monitoring/convert_to_yolo_format.py` |

```bash
pytest tests/            # 22 passed, 3 xfailed
```

The three `xfail`s are not flakiness. They are defects found while vetting
these helpers, pinned with `strict=True` so that fixing the underlying bug
makes the test suite fail and tells you to remove the marker:

1. **`get_class_mapping` does not skip blank lines.** A `classes.txt` with a
   trailing or embedded blank line produces an empty-string class and shifts
   every later class id, silently corrupting label indices.
2. **`convert_to_yolo_format` clamps ineffectively.** Centre and size are
   clamped independently, so a box can still extend past the image edge:
   `cx=0.95, w=0.50` yields `x2=1.20`.
3. **`convert_to_yolo_format` ignores `image_width`/`image_height`.** Both
   parameters are accepted and never used.

## Manual verification scripts

These came in with upstream PR #452 and were previously loose in the
repository root. Despite the `test_*.py` names they contain **no assertions** —
they print results and return `True`/`False` — and they need a CUDA GPU, an
attached camera or RTSP stream, a running MongoDB, a running `monitoring/web_app.py`, or
the checkpoints under `weights/`.

Collected by pytest they would pass vacuously and report a green suite that
verified nothing, so `tests/conftest.py` ignores them unless you ask:

```bash
pytest tests/ --run-manual     # collects them too
python tests/test_gpu_mode.py  # or just run one directly
```

Each re-anchors `sys.path` and the working directory to the repository root on
import, so it can be run from any directory.

| Script | Needs |
| --- | --- |
| `test_camera_mode.py` | camera / OpenCV, optional OpenAI key |
| `test_conversion.py` | checkpoint in `weights/`, images in `medSample/` |
| `test_frame_extraction.py` | a source video |
| `test_gpu_mode.py` | CUDA GPU and the compiled `groundingdino._C` extension |
| `test_iou_filtering.py` | checkpoint in `weights/`, images in `medSample/` |
| `test_mongodb_api.py` | running MongoDB and `monitoring/web_app.py` |
| `test_multi_detection.py` | checkpoint in `weights/`, images in `medSample/` |

## Elsewhere in the repository

The dashboards vendored by PR #452 carry their own real suites:
`helper-dashboard/tests/` (492 tests), `nl-prometheus-dashboard/backend/tests/`
(15 tests) and `mcp-grafana/` (`go test ./...`).

The GroundingDINO library itself still has no automated tests. The obvious next
candidates are the pure helpers in `groundingdino/util/box_ops.py` and
`groundingdino/util/vl_utils.py`, and the `forward()`/`forward_nn()`
equivalence that currently has to be checked by hand.
