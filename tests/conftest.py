"""Shared pytest configuration.

The tests import groundingdino from the working tree rather than from an
installed copy, so the repository root goes on sys.path.
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "slow: builds the full model and needs the bert-base-uncased weights",
    )
