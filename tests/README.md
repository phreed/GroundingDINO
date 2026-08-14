# tests/

Upstream GroundingDINO had no test suite: two files named `test_*`, neither
containing an assertion, and no CI.

| File | Covers |
| --- | --- |
| `test_upstream_regressions.py` | that the merged PRs were needful — each test fails on upstream main |
| `test_box_ops.py` | box format conversion, IoU, GIoU, `masks_to_boxes` |
| `test_vl_utils.py` | caption/token-span construction and the positive map |
| `test_utils.py` | state-dict cleaning, EMA, best-metric tracking, embedders |
| `test_inference_api.py` | `Model`, module-level `predict()`, `annotate`, image loading |
| `test_batched_model.py` | the batched float16 API from PR #279 |
| `test_training.py` | PR #376's box maths, dataset and collation |
| `test_config_and_misc.py` | `SLConfig`, `NestedTensor`, batching, metrics |
| `test_io_and_logging.py` | `slio` handlers, `time_counter`, `setup_logger`, `visualizer` helpers |

Coverage is **62%** overall, or **35%** from the fast tests alone
(`pytest tests/ -m "not slow"`, ~7 seconds). The gap between the two is code
executed by the twelve `slow` tests while building a model — executed, not
asserted, so treat the lower figure as the honest one.

```bash
pytest tests/            # 240 passed
```

## Were the merged upstream PRs actually needful?

`test_upstream_regressions.py` answers that by construction. Every test in it
was run against a worktree of `pre-integration-backup` (upstream main,
`856dde2`) as well as against this tree. The result there is **11 failed,
1 passed** — the single pass being `test_pr423_ordinary_span_is_unaffected`,
the deliberate control confirming the fix changed nothing for well-ordered
spans.

The standard applied is that a change is needful only if its absence is
observable.

| PR | Without it |
| --- | --- |
| #458 | `build_model()` raises `AttributeError: 'BertModel' object has no attribute 'get_head_mask'` on transformers 5.x — **the library cannot construct a model at all** |
| #447 | `update_cm()` adds false negatives to `tn`, so `fn` is always 0 and `tn` is inflated; `update()` counts every false positive as a true negative |
| #423 | A span with `right_idx <= left_idx` blanks the whole posmap and returns `''` |
| #453 | `get_grounding_output` reads `text_prompt`, bound only under `if __name__ == "__main__"`, so importing and calling it raises `NameError` |
| #456 | `load_model()` accepts `device` and never applies it |
| #414 | `docker_test.py` points at `GroundingDINO_SwinT_OGC.pyy`, which does not exist |
| #380 | (as merged) `forward()` and `forward_nn()` must agree; the PR as written would have removed the caption API four callers rely on |
| #460 | No `groundingdino/version.py` |
| #371 | No `requirements/` split, so opencv-python vs -headless is not selectable |

## BatchedModel

`test_batched_model.py` covers the batched float16 inference API that PR #279
added to `groundingdino/util/inference.py`. The notebook that PR shipped was its
only usage example and has since been dropped, so this is now the sole coverage.

Most of it is static or classmethod and needs no weights. Three tests are marked
`slow`: they build a real model on CPU against an empty checkpoint (loaded with
`strict=False`) and run a two-image batch, about a minute in total.

It found two bugs, both fixed:

1. **`BatchedModel(device="cpu")` crashed with "Torch not compiled with CUDA
   enabled" on any host without CUDA.** An interaction between two merged PRs,
   neither wrong alone: #279 wrote `__init__` without forwarding `device=` to
   `load_model`, harmless while `load_model` ignored it; #456 then made
   `load_model` apply it, defaulting to `"cuda"`.
2. **`post_process_result` scaled its input boxes in place** (`bbox_cxcywh *= ...`),
   so calling it twice on the same batch scaled them twice.

Both are pinned by tests that were confirmed to fail when the fix is reverted.

## A defect this found, and fixed

`APOPMeter.update()` never recorded false negatives. PR #447 corrected the mask
to `(pred==0, gt==1)` but kept adding the result to `self.tn`, so `fn` was
always 0 and `tn` was inflated. Completed here: the four counters now sum to the
number of samples.

## Not covered

This covers 9 of the 37 merged PRs. Being straight about the limits:

- **Cannot be tested here** (no GPU, no nvcc, no Apple Silicon): the CUDA and
  HIP kernel work in #383, #409, #415, #449, #459, #462, the sm_120 gencode in
  #424, the MPS fixes in #349, and the fp16 kernel path in #279.
- **Forward-looking rather than currently broken**, checked and confirmed: #417
  (`timm.models.layers` still resolves via a shim in timm 1.0.28) and #393
  (`torch.meshgrid` without `indexing=` and `checkpoint` without
  `use_reentrant=` are warnings, not errors, in torch 2.13). Both are worth
  having; neither fails today.
- **Not yet covered**: #295, #299, #313, #319, #329, #346, #357, #372, #376,
  #381, #419, #433, #455, #461, #463.

`test_pr458_*`, `test_pr380_*` and `test_pr456_*` are marked `slow`: they build
the full model and need the `bert-base-uncased` weights, and skip if those
cannot be fetched.

## Where to go next

The obvious candidates are the pure helpers in `groundingdino/util/box_ops.py`
and `groundingdino/util/vl_utils.py`, and `training/` from PR #376, which has no
coverage at all.
