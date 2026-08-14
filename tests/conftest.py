"""Shared pytest configuration for the repository-root test suite.

The modules under test were written to run from the repository root, so
sys.path is anchored there for every test session.

This directory holds two very different kinds of file:

* Automated tests (test_yolo_conversion.py). Pure functions, no hardware,
  run in seconds. These are what `pytest tests/` runs.
* Manual verification scripts inherited from upstream PR #452
  (MANUAL_SCRIPTS below). They need a GPU, a camera, MongoDB or model
  checkpoints, and they contain no assertions -- they print results and
  return True/False. Collected by pytest they would pass vacuously and
  report a green suite that verified nothing, so they are ignored unless
  you pass --run-manual.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# monitoring/ holds convert_to_yolo_format.py, whose pure helpers are covered by
# test_yolo_conversion.py. Those modules use flat imports of one another, so the
# directory itself has to be importable.
for _path in (REPO_ROOT, os.path.join(REPO_ROOT, "monitoring")):
    if _path not in sys.path:
        sys.path.insert(0, _path)

MANUAL_SCRIPTS = {
    "test_camera_mode.py",
    "test_conversion.py",
    "test_frame_extraction.py",
    "test_gpu_mode.py",
    "test_iou_filtering.py",
    "test_mongodb_api.py",
    "test_multi_detection.py",
}


def pytest_addoption(parser):
    parser.addoption(
        "--run-manual",
        action="store_true",
        default=False,
        help="also collect the manual verification scripts in tests/ "
             "(these need a GPU, camera, MongoDB or model checkpoints)",
    )


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "manual: needs a GPU, camera, MongoDB or model checkpoints; "
        "collected only with --run-manual",
    )
    config.addinivalue_line(
        "markers",
        "slow: builds the full model and needs the bert-base-uncased weights",
    )


def pytest_ignore_collect(collection_path, config):
    # Skip at the file level rather than by marker: importing these modules
    # chdir()s to the repo root and pulls in cv2/requests, which we do not
    # want to require for the automated suite.
    if collection_path.name in MANUAL_SCRIPTS:
        return not config.getoption("--run-manual")
    return None
