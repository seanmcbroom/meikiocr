# ./tests/test_det_targets.py
"""Detector training targets (training/det/data.py) must round-trip through the pipeline's postprocessing."""

import copy
import importlib.util
from pathlib import Path

import pytest

from data import crop_boxes, kernel_targets
from meikiocr.ocr import _boxes_from_text_map

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("stride", [2, 4])
@pytest.mark.parametrize("box", [(40, 30, 400, 60), (100, 100, 124, 400), (10, 10, 200, 22), (300, 50, 340, 60)])
def test_kernel_round_trips_to_the_box(stride, box):
    kernel, mask = kernel_targets([box], 640, 480, stride)
    assert mask.all()
    (found,) = _boxes_from_text_map(kernel, stride, stride, 640, 480, conf_threshold=0.5, min_area=1)
    for got, want in zip(found["bbox"], box):
        assert abs(got - want) <= 1.5 * stride


def test_adjacent_lines_stay_separate():
    # two 12 px rows with a 3 px gap (0.25 of the size), at stride 2
    boxes = [(0, 0, 300, 12), (0, 15, 300, 27)]
    kernel, _ = kernel_targets(boxes, 320, 32, 2)
    assert len(_boxes_from_text_map(kernel, 2, 2, 320, 32, min_area=1)) == 2


def test_tiny_text_still_marks_a_cell():
    kernel, _ = kernel_targets([(50, 50, 80, 53)], 128, 128, 4)
    assert kernel.sum() >= 1


def test_ignored_boxes_masked():
    kernel, mask = kernel_targets([], 64, 64, 2, ignore=[(0, 0, 20, 10)])
    assert mask[:5, :10].sum() == 0 and mask.sum() > 0 and kernel.sum() == 0


def test_crop_boxes():
    kept, ignored = crop_boxes([(10, 10, 110, 30), (90, 10, 300, 30), (500, 500, 600, 520)], 0, 0, 200, 200)
    assert kept == [(10, 10, 110, 30)]
    assert ignored == [(90, 10, 200, 30)]  # only ~52% inside the crop


def test_negatives_weigh_more_but_stay_background():
    kernel, mask = kernel_targets([(0, 0, 40, 20)], 64, 64, 2, ignore=[(0, 40, 20, 50)],
                                  negatives=[(30, 0, 64, 50)], neg_weight=3.0)
    assert mask[30:, 20:].max() == 1.0                   # outside any negative
    assert (mask[2:8, 25:32] == 3.0).all()               # a negative's background cells weigh more
    assert (mask[kernel > 0] == 1.0).all()               # the line's kernel cells inside it keep weight 1
    assert mask[20:25, 0:10].sum() == 0                  # an ignore region stays masked inside a negative
    plain, plain_mask = kernel_targets([(0, 0, 40, 20)], 64, 64, 2)
    assert (plain == kernel).all() and plain_mask.min() == plain_mask.max() == 1.0


def _det_model():
    pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    spec = importlib.util.spec_from_file_location("det_model", ROOT / "training" / "det" / "model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("kw", [{}, {"fine": 32}, {"stride": 4}])
def test_exported_detector_computes_the_same_map(kw):
    model_mod = _det_model()
    import torch
    torch.manual_seed(0)
    model = model_mod.TextDetector("small", pretrained=False, **({"stride": 2} | kw))
    torch.nn.init.constant_(model.out.bias, 0.0)
    model.out.weight.data *= 300  # an untrained map is nearly flat, and a flat one would match anything
    model.train()
    with torch.no_grad():
        model(torch.rand(2, 3, 64, 96))  # batch-norm statistics that aren't the defaults
        model.eval()
        x = torch.rand(2, 3, 96, 160)
        want = model(x)
        got = model_mod.Exported(copy.deepcopy(model))(x)
    assert want.std() > 0.02
    assert torch.allclose(got, want, atol=1e-5)


def test_slim_state_keeps_the_map_when_the_dropped_channels_do_nothing():
    model_mod = _det_model()
    import torch
    torch.manual_seed(0)
    wide = model_mod.TextDetector("small", 2, pretrained=False).eval()
    keep = torch.arange(0, 64, 2)
    dead = torch.arange(1, 64, 2)
    wide.head[0][3].weight.data[:, dead] = 0  # nothing after the first depthwise layer reads these
    wide.head[1][3].weight.data[:, dead] = 0
    slim = model_mod.TextDetector("small", 2, pretrained=False, fine=32).eval()
    slim.load_state_dict(model_mod.slim_state(wide.state_dict(), len(keep)))
    x = torch.rand(1, 3, 96, 160)
    with torch.no_grad():
        assert torch.allclose(slim.logits(x), wide.logits(x), atol=1e-5)
