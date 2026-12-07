import timm
import torch

from skincv.models import (
    PureLinearPatchEmbed,
    build_model,
    count_params,
    get_head_params,
    has_conv2d,
)


def test_linear_equals_conv():
    torch.manual_seed(0)
    deit = timm.create_model("deit_tiny_patch16_224", pretrained=False)
    conv_embed = deit.patch_embed.eval()
    lin_embed = PureLinearPatchEmbed(conv_embed).eval()
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        diff = (conv_embed(x) - lin_embed(x)).abs().max().item()
    assert diff < 1e-5


def test_deit_linear_no_conv_and_params():
    m = build_model("deit_linear", pretrained=False)
    assert not has_conv2d(m)
    assert count_params(m) == 5_550_149


def test_harmonized_alias():
    m = build_model("deit_linear_harmonized", pretrained=False)
    assert not has_conv2d(m) and count_params(m) == 5_550_149


def test_deit_conv_has_conv():
    m = build_model("deit_conv", pretrained=False)
    assert has_conv2d(m)


def test_output_shapes():
    x = torch.randn(2, 3, 224, 224)
    for cfg in ["deit_linear", "deit_conv", "cnn_mobilenetv2"]:
        m = build_model(cfg, pretrained=False).eval()
        with torch.no_grad():
            assert m(x).shape == (2, 5), cfg


def test_head_params_only_head():
    for cfg in ["deit_linear", "cnn_mobilenetv2"]:
        m = build_model(cfg, pretrained=False)
        head = list(get_head_params(m))
        in_f = 192 if cfg == "deit_linear" else 1280
        expected = 2 * in_f + (in_f * 128 + 128) + (128 * 5 + 5)  # LayerNorm + 2 Linear
        assert sum(p.numel() for p in head) == expected, cfg


def test_same_seed_same_init_linear_vs_conv():
    """deit_linear dan deit_conv harus mulai dari bobot identik (beda hanya bentuk patch embedding)."""
    from skincv.train import seed_everything
    seed_everything(42)
    a = build_model("deit_linear", pretrained=False)
    seed_everything(42)
    b = build_model("deit_conv", pretrained=False)
    sa, sb = a.state_dict(), b.state_dict()
    for k in sa:
        if k.startswith("backbone.patch_embed.proj"):
            assert torch.equal(sa[k].reshape(sb[k].shape), sb[k]), k
        else:
            assert torch.equal(sa[k], sb[k]), k
