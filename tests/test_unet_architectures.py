import torch

from src.models.unet import UNet, UNetUpsampleConv


def test_legacy_unet_output_shape():
    model = UNet(in_channels=1, base_channels=32).eval()
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([0, 999])
    with torch.no_grad():
        y = model(x, t)
    assert y.shape == x.shape


def test_upsample_conv_unet_output_shape():
    model = UNetUpsampleConv(in_channels=1, base_channels=32).eval()
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([0, 999])
    with torch.no_grad():
        y = model(x, t)
    assert y.shape == x.shape


def test_experimental_upsamplers_are_not_transposed_convolutions():
    model = UNetUpsampleConv(in_channels=1, base_channels=32)
    assert isinstance(model.us1, torch.nn.Module)
    assert isinstance(model.us2, torch.nn.Module)
    assert not any(isinstance(m, torch.nn.ConvTranspose2d) for m in model.us1.modules())
    assert not any(isinstance(m, torch.nn.ConvTranspose2d) for m in model.us2.modules())
