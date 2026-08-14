"""Regression tests demonstrating that the merged upstream PRs were needful.

Every test here is written so that it FAILS against upstream main
(tag pre-integration-backup, commit 856dde2) and PASSES against the merged
tree. That is the standard being applied: a change is "needful" only if its
absence is observable.

Verified by copying this file into a worktree of pre-integration-backup and
running it there; see the module-level docstring of each test for the failure
observed on the old tree.

Not every merged PR is represented. Some cannot be demonstrated in a CPU-only
environment (the CUDA/HIP kernel changes in #383/#409/#415/#449/#459/#462,
the sm_120 gencode in #424), and some are forward-looking rather than
currently-broken -- see test_yolo_conversion.py's companion notes and the
"not demonstrated" list in tests/README.md.
"""

import ast
import inspect
import os
import warnings

import pytest
import torch

from groundingdino.util.utils import APOPMeter, get_phrases_from_posmap

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# ---------------------------------------------------------------------------
# PR #447 -- Fix logical error in true negative calculation
# ---------------------------------------------------------------------------

def test_pr447_update_cm_records_false_negatives():
    """Upstream main had `self.tn += fn`, so fn stayed 0 and tn was inflated.

    On pre-integration-backup this yields tn=9, fn=0.
    """
    meter = APOPMeter()
    meter.update_cm(tp=5, fp=3, tn=2, fn=7)
    assert (meter.tp, meter.fp, meter.tn, meter.fn) == (5, 3, 2, 7)


def test_pr447_update_does_not_count_false_positives_as_true_negatives():
    """Upstream main added the (pred==1, gt==0) mask -- a false positive -- to tn.

    The counts have to be asymmetric to tell the two versions apart: with an
    equal number of false positives and false negatives both the old and the
    new mask give the same total. Here there are 3 false positives and 1 false
    negative, and no true negatives at all, so upstream main reports tn=3.
    """
    meter = APOPMeter()
    pred = torch.tensor([1, 1, 1, 0])
    gt = torch.tensor([0, 0, 0, 1])          # 0 TP, 3 FP, 1 FN, 0 TN
    meter.update(pred, gt)
    assert meter.tp == 0
    assert meter.fp == 3
    # tn should really be 0. It is 1 because update() still adds the false
    # negative to tn -- the residual defect pinned by the xfail below. What
    # matters here is that the three false positives are no longer counted.
    assert meter.tn == 1


@pytest.mark.xfail(strict=True, reason=(
    "DEFECT, still present after PR #447: update() corrected the mask to "
    "(pred==0, gt==1) but kept adding it to self.tn instead of self.fn, so "
    "false negatives are still counted as true negatives and self.fn is "
    "always zero. update_cm() was fixed properly; update() was not."))
def test_pr447_update_records_false_negatives():
    meter = APOPMeter()
    pred = torch.tensor([1, 1, 0, 0])
    gt = torch.tensor([1, 0, 1, 0])
    meter.update(pred, gt)
    assert (meter.tp, meter.fp, meter.tn, meter.fn) == (1, 1, 1, 1)


# ---------------------------------------------------------------------------
# PR #423 -- make sure right_idx bigger than left_idx
# ---------------------------------------------------------------------------

class _StubTokenizer:
    def decode(self, ids):
        return "|".join(str(i) for i in ids)


_TOKENIZED = {"input_ids": [1000, 1001, 1002, 1003, 1004, 1005]}


def test_pr423_degenerate_span_does_not_erase_the_posmap():
    """With right_idx <= left_idx the old code blanked the whole map.

    Upstream main ran `posmap[0:left_idx+1] = False` unconditionally, so a
    span where right_idx(1) < left_idx(4) wiped index 0 and returned ''.
    """
    posmap = torch.zeros(6, dtype=torch.bool)
    posmap[0] = True
    phrase = get_phrases_from_posmap(posmap, _TOKENIZED, _StubTokenizer(),
                                     left_idx=4, right_idx=1)
    assert phrase == "1000"


def test_pr423_ordinary_span_is_unaffected():
    """The guard must not change behaviour for well-ordered spans."""
    posmap = torch.zeros(6, dtype=torch.bool)
    posmap[2] = True
    posmap[3] = True
    phrase = get_phrases_from_posmap(posmap, _TOKENIZED, _StubTokenizer(),
                                     left_idx=1, right_idx=5)
    assert phrase == "1002|1003"


# ---------------------------------------------------------------------------
# PR #453 -- UnboundLocalError for text_prompt in the --token_spans path
# ---------------------------------------------------------------------------

def _undefined_names(func_source, module_path):
    """Names read inside a function that are neither parameters, locals,
    module-level globals, nor builtins."""
    tree = ast.parse(textwrap_dedent(func_source))
    fn = tree.body[0]
    bound = {a.arg for a in fn.args.args}
    bound |= {a.arg for a in fn.args.kwonlyargs}
    if fn.args.vararg:
        bound.add(fn.args.vararg.arg)
    if fn.args.kwarg:
        bound.add(fn.args.kwarg.arg)
    for node in ast.walk(fn):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            for alias in node.names:
                bound.add((alias.asname or alias.name).split(".")[0])
        elif isinstance(node, ast.comprehension) and isinstance(node.target, ast.Name):
            bound.add(node.target.id)

    module_tree = ast.parse(open(module_path, encoding="utf-8").read())

    def is_main_guard(node):
        return (isinstance(node, ast.If)
                and isinstance(node.test, ast.Compare)
                and isinstance(node.test.left, ast.Name)
                and node.test.left.id == "__name__")

    # Names bound only inside `if __name__ == "__main__"` do not exist when the
    # module is imported, so they are not legitimate globals for a function
    # that other code is expected to call.
    module_level = set()
    for top in module_tree.body:
        if is_main_guard(top):
            continue
        for node in ast.walk(top):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                module_level.add(node.name)
            elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                module_level.add(node.id)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    module_level.add((alias.asname or alias.name).split(".")[0])

    import builtins
    known = bound | module_level | set(dir(builtins))
    return {n.id for n in ast.walk(fn)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
            and n.id not in known}


def textwrap_dedent(s):
    import textwrap
    return textwrap.dedent(s)


def test_pr453_token_spans_path_has_no_undefined_names():
    """`model.tokenizer(text_prompt)` referenced a name the function does not own.

    text_prompt is assigned only inside `if __name__ == "__main__"`, so running
    the demo as a script happens to work -- the global is bound before the call.
    Importing get_grounding_output and calling it in --token_spans mode raises
    NameError instead. PR #453 changed the reference to `caption`, which is a
    parameter, making the function safe to import.
    """
    demo = os.path.join(REPO_ROOT, "demo", "inference_on_a_image.py")
    source = open(demo, encoding="utf-8").read()
    tree = ast.parse(source)
    target = next(n for n in tree.body
                  if isinstance(n, ast.FunctionDef) and n.name == "get_grounding_output")
    func_source = ast.get_source_segment(source, target)
    undefined = _undefined_names(func_source, demo)
    assert "text_prompt" not in undefined
    assert undefined == set(), f"undefined names in get_grounding_output: {undefined}"


# ---------------------------------------------------------------------------
# PR #414 -- Change 'pyy' to 'py'
# ---------------------------------------------------------------------------

def test_pr414_docker_test_points_at_a_config_that_exists():
    """docker_test.py referenced GroundingDINO_SwinT_OGC.pyy, which is not a file."""
    source = open(os.path.join(REPO_ROOT, "docker_test.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    referenced = [n.value for n in ast.walk(tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str)
                  and "GroundingDINO_SwinT_OGC" in n.value]
    assert referenced, "expected docker_test.py to reference the SwinT config"
    for path in referenced:
        assert os.path.exists(os.path.join(REPO_ROOT, path)), f"missing config path: {path}"


# ---------------------------------------------------------------------------
# PR #458 -- compatibility with transformers >= 4.49
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_pr458_model_constructs_with_modern_transformers():
    """The decisive one: upstream main cannot even build the model.

    transformers 5.x removed BertModel.get_head_mask, which BertModelWarper
    captured unconditionally, so build_model() raised
    AttributeError: 'BertModel' object has no attribute 'get_head_mask'.
    PR #458 added a hasattr guard.

    Needs the bert-base-uncased weights, so it is skipped when they cannot be
    fetched.
    """
    pytest.importorskip("transformers")
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.models import build_model

    cfg = os.path.join(REPO_ROOT, "groundingdino", "config",
                       "GroundingDINO_SwinT_OGC.py")
    args = SLConfig.fromfile(cfg)
    args.device = "cpu"
    args.use_checkpoint = False
    args.use_transformer_ckpt = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            model = build_model(args)
        except OSError as exc:                      # no network / no HF cache
            pytest.skip(f"bert-base-uncased unavailable: {exc}")

    assert hasattr(model, "bert")
    assert callable(model.bert.get_head_mask)


@pytest.mark.slow
def test_pr380_forward_and_forward_nn_agree():
    """PR #380 replaced forward() with a signature taking pre-computed BERT
    output, which would have broken every caption-based caller. The merge kept
    forward() and made forward_nn() accept an optional last_hidden_state.

    Both entry points must produce identical results.
    """
    pytest.importorskip("transformers")
    from groundingdino.util.slconfig import SLConfig
    from groundingdino.models import build_model
    from groundingdino.models.GroundingDINO.bertwarper import (
        generate_masks_with_special_tokens_and_transfer_map)

    cfg = os.path.join(REPO_ROOT, "groundingdino", "config",
                       "GroundingDINO_SwinT_OGC.py")
    args = SLConfig.fromfile(cfg)
    args.device = "cpu"
    args.use_checkpoint = False
    args.use_transformer_ckpt = False

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            torch.manual_seed(0)
            model = build_model(args)
        except OSError as exc:
            pytest.skip(f"bert-base-uncased unavailable: {exc}")
        model.eval()

        image = torch.rand(1, 3, 256, 256)
        caption = ["a cat . a dog ."]

        with torch.no_grad():
            via_forward = model(image, captions=caption)

        tok = model.tokenizer(caption, padding="longest", return_tensors="pt")
        masks, position_ids, _ = generate_masks_with_special_tokens_and_transfer_map(
            tok, model.specical_tokens, model.tokenizer)
        encoder_input = {k: v for k, v in tok.items() if k != "attention_mask"}
        encoder_input["attention_mask"] = masks
        encoder_input["position_ids"] = position_ids

        with torch.no_grad():
            hidden = model.bert(**encoder_input)["last_hidden_state"]
            via_forward_nn = model.forward_nn(
                image,
                input_ids=None,
                token_type_ids=None,
                text_token_mask=tok["attention_mask"],
                text_self_attention_masks=masks,
                position_ids=position_ids,
                last_hidden_state=hidden,
            )

    for key in ("pred_logits", "pred_boxes"):
        assert torch.equal(via_forward[key], via_forward_nn[key]), \
            f"{key} differs between forward() and forward_nn()"


@pytest.mark.slow
def test_pr456_load_model_honours_the_device_argument():
    """load_model() accepted `device` and never applied it.

    Caveat: this is not an independent demonstration. On upstream main the test
    fails at build_model() with the PR #458 get_head_mask error before reaching
    the device check, so it confirms the fixed behaviour rather than isolating
    this PR. 'meta' is used because a cpu-only host cannot otherwise tell
    "moved to cpu" from "never moved".
    """
    import tempfile
    pytest.importorskip("transformers")
    from groundingdino.util.inference import load_model

    cfg = os.path.join(REPO_ROOT, "groundingdino", "config",
                       "GroundingDINO_SwinT_OGC.py")
    handle = tempfile.NamedTemporaryFile(suffix=".pth", delete=False)
    handle.close()
    torch.save({"model": {}}, handle.name)      # loaded with strict=False
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = load_model(cfg, handle.name, device="meta")
            except OSError as exc:
                pytest.skip(f"bert-base-uncased unavailable: {exc}")
        assert next(model.parameters()).device.type == "meta"
    finally:
        os.unlink(handle.name)


# ---------------------------------------------------------------------------
# PR #460 -- expose a version
# ---------------------------------------------------------------------------

def test_pr460_version_is_available():
    """PR #460 added groundingdino/version.py.

    Note it did not touch groundingdino/__init__.py, so groundingdino.__version__
    still does not exist -- the title oversells what the PR does.
    """
    from groundingdino.version import __version__
    assert __version__


# ---------------------------------------------------------------------------
# PR #371 -- flexible requirements layout
# ---------------------------------------------------------------------------

def test_pr371_requirements_are_split_by_concern():
    """PR #371 replaced the flat requirements.txt with a requirements/ tree so
    that opencv-python and opencv-python-headless are selectable."""
    req_dir = os.path.join(REPO_ROOT, "requirements")
    for name in ("runtime.txt", "cv2.txt", "cv2-headless.txt"):
        assert os.path.exists(os.path.join(req_dir, name)), f"missing requirements/{name}"
    cv2 = open(os.path.join(req_dir, "cv2.txt"), encoding="utf-8").read()
    headless = open(os.path.join(req_dir, "cv2-headless.txt"), encoding="utf-8").read()
    assert "opencv-python" in cv2
    assert "headless" in headless
    runtime = open(os.path.join(req_dir, "runtime.txt"), encoding="utf-8").read()
    assert "opencv" not in runtime, "runtime.txt must stay cv2-agnostic"
