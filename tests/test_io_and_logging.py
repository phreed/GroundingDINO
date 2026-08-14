"""Tests for the remaining support modules: slio, time_counter, logger,
visualizer and the pure parts of cocogrounding_eval.

These were all at 0-11% coverage. They are support code rather than model code,
but they are ordinary Python and there is no reason to leave them unexercised.
"""

import io
import json
import logging
import os
import pickle

import numpy as np
import pytest
import torch

from groundingdino.util.slio import file_handlers, sldump, slload
from groundingdino.util.time_counter import AverageMeter, TimeCounter, TimeHolder


# ---------------------------------------------------------------------------
# slio
# ---------------------------------------------------------------------------

def test_supported_formats_are_registered():
    assert {"json", "yaml", "yml", "pickle", "pkl"} <= set(file_handlers)


@pytest.mark.parametrize("suffix", ["json", "yaml", "pkl"])
def test_dump_then_load_round_trips(tmp_path, suffix):
    payload = {"name": "dino", "layers": [1, 2, 3], "nested": {"lr": 0.5}}
    path = str(tmp_path / f"data.{suffix}")
    sldump(payload, path)
    assert slload(path) == payload


def test_dump_to_string_when_no_file_is_given():
    text = sldump({"a": 1}, file_format="json")
    assert json.loads(text) == {"a": 1}


def test_dump_without_a_file_or_format_is_rejected():
    with pytest.raises(ValueError):
        sldump({"a": 1})


def test_unsupported_format_is_rejected(tmp_path):
    with pytest.raises(TypeError):
        sldump({"a": 1}, str(tmp_path / "data.xyz"))
    with pytest.raises(TypeError):
        slload(str(tmp_path / "data.xyz"))


def test_load_infers_the_format_from_the_extension(tmp_path):
    path = tmp_path / "cfg.json"
    path.write_text('{"a": 1}')
    assert slload(str(path)) == {"a": 1}


def test_explicit_format_overrides_the_extension(tmp_path):
    path = tmp_path / "cfg.txt"
    path.write_text('{"a": 1}')
    assert slload(str(path), file_format="json") == {"a": 1}


def test_dump_and_load_via_file_objects():
    buffer = io.StringIO()
    file_handlers["json"].dump_to_fileobj({"a": 1}, buffer)
    buffer.seek(0)
    assert file_handlers["json"].load_from_fileobj(buffer) == {"a": 1}


def test_pickle_handler_round_trips_a_tensor(tmp_path):
    path = str(tmp_path / "t.pkl")
    sldump({"w": torch.arange(4)}, path)
    assert torch.equal(slload(path)["w"], torch.arange(4))


def test_load_rejects_a_non_path_non_fileobj():
    with pytest.raises(TypeError):
        slload(12345, file_format="json")


# ---------------------------------------------------------------------------
# time_counter
# ---------------------------------------------------------------------------

def test_time_counter_records_named_intervals():
    counter = TimeCounter()
    counter.clear()
    counter.timeit("first")
    counter.timeit("second")
    assert set(counter.timedict) == {"first", "second"}
    assert all(value >= 0 for value in counter.timedict.values())


def test_time_counter_clear_resets_the_record():
    counter = TimeCounter()
    counter.clear()
    counter.timeit("a")
    counter.clear()
    assert counter.timedict == {}


def test_average_meter_tracks_mean_and_last_value():
    meter = AverageMeter("loss")
    meter.update(2.0)
    meter.update(4.0)
    assert meter.val == pytest.approx(4.0)
    assert meter.avg == pytest.approx(3.0)
    assert meter.count == 2
    assert meter.sum == pytest.approx(6.0)


def test_average_meter_weighted_update():
    meter = AverageMeter("loss")
    meter.update(1.0, n=3)
    meter.update(5.0, n=1)
    assert meter.count == 4
    assert meter.avg == pytest.approx((3 * 1.0 + 5.0) / 4)


def test_average_meter_reset():
    meter = AverageMeter("loss")
    meter.update(9.0)
    meter.reset()
    assert meter.count == 0
    assert meter.sum == 0


def test_average_meter_formats():
    meter = AverageMeter("loss", fmt=":.2f")
    meter.update(1.234)
    assert "1.23" in str(meter)


def test_time_holder_averages_across_updates():
    holder = TimeHolder()
    holder.update({"forward": 1.0, "backward": 3.0})
    holder.update({"forward": 3.0, "backward": 5.0})
    result = holder.final_res()
    assert result["forward"] == pytest.approx(2.0)
    assert result["backward"] == pytest.approx(4.0)


def test_time_holder_str_is_json():
    holder = TimeHolder()
    holder.update({"forward": 1.0})
    assert json.loads(str(holder))["forward"] == pytest.approx(1.0)


def test_time_holder_accepts_new_keys_later():
    holder = TimeHolder()
    holder.update({"a": 1.0})
    holder.update({"b": 2.0})
    assert set(holder.final_res()) == {"a", "b"}


# ---------------------------------------------------------------------------
# logger
# ---------------------------------------------------------------------------

def test_setup_logger_returns_a_configured_logger():
    from groundingdino.util.logger import setup_logger

    logger = setup_logger(name="gd-test-basic")
    assert isinstance(logger, logging.Logger)
    assert logger.handlers


def test_setup_logger_writes_to_a_file(tmp_path):
    from groundingdino.util.logger import setup_logger

    target = tmp_path / "log.txt"
    logger = setup_logger(output=str(target), name="gd-test-file", color=False)
    logger.info("hello from the test")
    for handler in logger.handlers:
        handler.flush()
    assert target.exists()
    assert "hello from the test" in target.read_text()


def test_setup_logger_writes_into_a_directory(tmp_path):
    from groundingdino.util.logger import setup_logger

    logger = setup_logger(output=str(tmp_path), name="gd-test-dir", color=False)
    logger.info("directory form")
    for handler in logger.handlers:
        handler.flush()
    assert (tmp_path / "log.txt").exists()


def test_setup_logger_adds_no_console_handler_on_a_non_zero_rank(tmp_path):
    """Only rank 0 logs to stdout; every rank still writes its own file, under
    a name suffixed with the rank so workers do not clobber each other."""
    from groundingdino.util.logger import setup_logger

    rank0 = setup_logger(output=str(tmp_path / "r0.txt"), distributed_rank=0,
                         name="gd-test-rank0", color=False)
    rank1 = setup_logger(output=str(tmp_path / "r1.txt"), distributed_rank=1,
                         name="gd-test-rank1", color=False)
    rank1.info("worker output")
    for handler in rank1.handlers:
        handler.flush()

    assert len(rank0.handlers) == 2, "rank 0 gets both a console and a file handler"
    assert len(rank1.handlers) == 1, "a worker gets only the file handler"
    assert (tmp_path / "r1.txt.rank1").exists(), "the filename carries the rank"
    assert "worker output" in (tmp_path / "r1.txt.rank1").read_text()


def test_setup_logger_abbrev_name_is_accepted():
    from groundingdino.util.logger import setup_logger

    logger = setup_logger(name="groundingdino-test-abbrev", abbrev_name="gd")
    assert logger.name == "groundingdino-test-abbrev"


# ---------------------------------------------------------------------------
# visualizer  (the pure helpers; COCOVisualizer needs matplotlib and real data)
# ---------------------------------------------------------------------------

def test_visualizer_renorm_inverts_normalisation():
    from groundingdino.util.visualizer import renorm

    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    original = torch.rand(3, 6, 6)
    assert torch.allclose(renorm((original - mean) / std), original, atol=1e-5)


def test_visualizer_renorm_handles_a_batch():
    from groundingdino.util.visualizer import renorm

    assert renorm(torch.rand(2, 3, 6, 6)).shape == (2, 3, 6, 6)


def test_visualizer_renorm_rejects_bad_shapes():
    from groundingdino.util.visualizer import renorm

    with pytest.raises(AssertionError):
        renorm(torch.rand(6, 6))


def test_colormap_produces_an_rgba_image():
    from groundingdino.util.visualizer import ColorMap

    colormap = ColorMap(basergb=[255, 0, 0])
    attention = (np.random.RandomState(0).rand(8, 8) * 255).astype(np.uint8)
    out = colormap(attention)
    assert out.shape == (8, 8, 4), "RGB plus an alpha channel"
    assert out.dtype == np.uint8
    assert (out[..., 0] == 255).all(), "the base colour is carried through"


def test_colormap_alpha_follows_attention_magnitude():
    from groundingdino.util.visualizer import ColorMap

    colormap = ColorMap(basergb=[0, 255, 0])
    attention = np.array([[0, 255]], dtype=np.uint8)
    out = colormap(attention)
    assert out[0, 0, 3] < out[0, 1, 3], "stronger attention is more opaque"


# ---------------------------------------------------------------------------
# cocogrounding_eval: the pure helper
# ---------------------------------------------------------------------------

def test_convert_to_xywh():
    from groundingdino.datasets.cocogrounding_eval import convert_to_xywh

    boxes = torch.tensor([[10.0, 20.0, 30.0, 50.0]])      # xmin ymin xmax ymax
    assert convert_to_xywh(boxes).tolist() == [[10.0, 20.0, 20.0, 30.0]]


def test_convert_to_xywh_keeps_the_batch():
    from groundingdino.datasets.cocogrounding_eval import convert_to_xywh

    assert convert_to_xywh(torch.rand(7, 4)).shape == (7, 4)


def test_convert_to_xywh_widths_are_non_negative_for_valid_boxes():
    from groundingdino.datasets.cocogrounding_eval import convert_to_xywh

    xy = torch.rand(16, 2)
    boxes = torch.cat([xy, xy + torch.rand(16, 2)], dim=1)
    converted = convert_to_xywh(boxes)
    assert (converted[:, 2:] >= 0).all()
