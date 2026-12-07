import numpy as np
import torch

from skincv.models import build_model
from skincv.xai import attention_rollout, border_share, gradcam_vit


def _model():
    torch.manual_seed(0)
    return build_model("deit_linear", pretrained=False).eval()


def test_rollout_shape_and_normalised():
    x = torch.randn(2, 3, 224, 224)
    maps = attention_rollout(_model(), x)
    assert maps.shape == (2, 14, 14)
    assert np.all(maps >= 0)
    assert np.allclose(maps.reshape(2, -1).sum(1), 1.0, atol=1e-5)


def test_gradcam_shape_and_normalised():
    x = torch.randn(2, 3, 224, 224)
    maps, preds = gradcam_vit(_model(), x)
    assert maps.shape == (2, 14, 14) and preds.shape == (2,)
    assert np.all(maps >= 0)
    s = maps.reshape(2, -1).sum(1)
    assert np.all((np.abs(s - 1.0) < 1e-5) | (s == 0))


def test_rollout_leaves_model_usable():
    m = _model()
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        before = m(x)
    attention_rollout(m, x)
    with torch.no_grad():
        after = m(x)
    assert torch.allclose(before, after, atol=1e-5)


def test_border_share():
    uniform = np.full((14, 14), 1 / 196)
    assert abs(border_share(uniform, width=2) - 96 / 196) < 1e-9
    centre = np.zeros((14, 14))
    centre[7, 7] = 1.0
    assert border_share(centre, width=2) == 0.0
