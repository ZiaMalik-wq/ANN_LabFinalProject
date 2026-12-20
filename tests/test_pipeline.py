"""Checks on the pieces whose errors would silently change the conclusions."""

import numpy as np
import pytest
import torch

from src.config import MODEL_NAMES
from src.data import VARIANTS, content_to_noise, make_variant, region_masks, zeros_to_noise
from src.gradcam import grad_cam, region_shares
from src.models import build_model, cam_layer


@pytest.fixture
def arr():
    a = np.random.default_rng(0).integers(1, 256, (600, 256), dtype=np.uint8)
    a[300:450] = 0
    return a


def test_masks_partition_and_header_area(arr):
    m = region_masks(arr)
    np.testing.assert_allclose(m.sum(0), 1, atol=1e-5)
    assert m[1].mean() == pytest.approx(4 / 600, abs=1e-4)  # 1024 bytes / 256 wide = 4 rows
    assert m[2].mean() == pytest.approx(150 / 600, abs=1e-3)


def test_noise_only_touches_its_target(arr):
    rng = np.random.default_rng(1)
    z = zeros_to_noise(arr, rng)
    assert (z[arr != 0] == arr[arr != 0]).all() and (z[arr == 0] != 0).mean() > 0.9
    c = content_to_noise(arr, rng)
    assert (c[arr == 0] == 0).all()
    assert 0.95 * 150 * 256 < (c != arr).sum() <= 150 * 256


def test_variants_shape_and_determinism(arr):
    for v in VARIANTS:
        assert make_variant(arr, v, 3).shape == (128, 128)
        assert (make_variant(arr, v, 3) == make_variant(arr, v, 3)).all()


def test_uniform_heatmap_scores_region_area(arr):
    m = torch.from_numpy(region_masks(arr))[None]
    s = region_shares(torch.ones(1, 128, 128), m)
    torch.testing.assert_close(s, m.mean((2, 3)))
    assert torch.isnan(region_shares(torch.zeros(1, 128, 128), m)).all()


@pytest.mark.parametrize("name", MODEL_NAMES)
def test_gradcam_matches_library(name):
    from pytorch_grad_cam import GradCAM

    torch.manual_seed(0)
    model = build_model(name).eval()
    x = torch.randn(4, 1, 128, 128)
    for depth, grid in (("last", 4), ("mid", 16)):
        layer = cam_layer(model, name, depth)
        shapes = []
        h = layer.register_forward_hook(lambda *a: shapes.append(a[2].shape[-1]))
        model(x)
        h.remove()
        assert shapes == [grid]
        ours = grad_cam(model, layer, x)[0].numpy()
        with GradCAM(model=model, target_layers=[layer]) as lib:
            ref = lib(input_tensor=x, targets=None)
        for a, b in zip(ours, ref):
            if a.std() > 0 and b.std() > 0:
                assert np.corrcoef(a.ravel(), b.ravel())[0, 1] > 0.99


def test_split_never_leaks_groups():
    import pandas as pd

    from src.prepare_data import assign_splits

    rng = np.random.default_rng(0)
    df = pd.DataFrame({"label_id": np.repeat([0, 1, 2], [300, 100, 80])})
    df["group_id"] = np.r_[np.arange(300), 300 + rng.integers(0, 5, 100), np.full(80, 400)]
    split = assign_splits(df, 42)
    assert (split.groupby(df.group_id).nunique() == 1).all()
    assert set(split[df.label_id == 2]) == {"train"}  # one duplicate group: cannot be split
    assert all(split[df.label_id == k].nunique() == 3 for k in (0, 1))
    assert (split[df.label_id == 0] == "train").mean() == pytest.approx(0.7, abs=0.01)
