# tests/

Two different kinds of file live here.

## Automated tests

`pytest tests/` runs these. They need no GPU, no checkpoint and no sample
imagery, and finish in a few seconds.

| File | Covers |
| --- | --- |
| `test_yolo_conversion.py` | `calculate_iou`, `calculate_box_area`, `remove_duplicate_detections`, `get_class_mapping`, `convert_to_yolo_format` from `monitoring/convert_to_yolo_format.py` |
| `test_upstream_regressions.py` | Demonstrates that the merged upstream PRs were needful — each test fails on upstream main and passes here |

```bash
pytest tests/            # 33 passed, 4 xfailed
```

### Were the merged PRs actually needful?

`test_upstream_regressions.py` answers that by construction: every test in it
was run against a worktree of `pre-integration-backup` (upstream main,
`856dde2`) as well as against this tree. The result there is **10 failed,
1 passed** — the single pass being `test_pr423_ordinary_span_is_unaffected`,
which is the deliberate control confirming the fix changed nothing for
well-ordered spans.

Demonstrated needful, 8 PRs:

| PR | Without it |
| --- | --- |
| #458 | `build_model()` raises `AttributeError: 'BertModel' object has no attribute 'get_head_mask'` on transformers 5.x — **the library cannot construct a model at all** |
| #447 | `update_cm()` adds false negatives to `tn`, so `fn` is always 0 and `tn` is inflated; `update()` counts every false positive as a true negative |
| #423 | A span with `right_idx <= left_idx` blanks the whole posmap and returns `''` |
| #453 | `get_grounding_output` reads `text_prompt`, bound only under `if __name__ == "__main__"`, so importing and calling it raises `NameError` |
| #414 | `docker_test.py` points at `GroundingDINO_SwinT_OGC.pyy`, which does not exist |
| #380 | (as merged) `forward()` and `forward_nn()` must agree; the PR as written would have removed the caption API four callers rely on |
| #460 | No `groundingdino/version.py` |
| #371 | No `requirements/` split, so opencv-python vs -headless is not selectable |

### Not demonstrated

Being straight about the limits — this covers 8 of the 37 merged PRs:

- **Cannot be tested here** (no GPU, no nvcc, no Apple Silicon): the CUDA and
  HIP kernel work in #383, #409, #415, #449, #459, #462, the sm_120 gencode in
  #424, the MPS fixes in #349, and the fp16 kernel path in #279.
- **Forward-looking rather than currently broken**, checked and confirmed: #417
  (`timm.models.layers` still resolves via a shim in timm 1.0.28) and #393
  (`torch.meshgrid` without `indexing=` and `checkpoint` without
  `use_reentrant=` are warnings, not errors, in torch 2.13). Both are worth
  having; neither fails today.
- **Not yet covered**: #295, #299, #313, #319, #329, #346, #357, #372, #376,
  #381, #419, #433, #452, #455, #461, #463.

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
`helper-dashboard/tests/` (492 tests) and `nl-prometheus-dashboard/backend/tests/`
(15 tests). The vendored `mcp-grafana/` tree, which also carried a Go suite, was
removed in favour of the conda-forge package.

The GroundingDINO library itself still has no automated tests. The obvious next
candidates are the pure helpers in `groundingdino/util/box_ops.py` and
`groundingdino/util/vl_utils.py`, and the `forward()`/`forward_nn()`
equivalence that currently has to be checked by hand.
