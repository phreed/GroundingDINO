# tests/

Upstream GroundingDINO had no test suite: two files named `test_*`, neither
containing an assertion, and no CI. This directory is the start of one.

```bash
pytest tests/            # 12 passed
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
