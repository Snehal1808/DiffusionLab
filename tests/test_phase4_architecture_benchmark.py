import torch

from src.models.unet import UNet
from src.models.unet_upsample import UNetUpsampleConv


def test_both_unets_return_noise_with_input_shape():
    x = torch.randn(2, 1, 28, 28)
    t = torch.tensor([10, 900])
    for model in (
        UNet(in_channels=1, base_channels=32).eval(),
        UNetUpsampleConv(in_channels=1, base_channels=32).eval(),
    ):
        with torch.no_grad():
            prediction = model(x, t)
        assert prediction.shape == x.shape


def test_experimental_model_uses_interpolation_not_transposed_convolution():
    model = UNetUpsampleConv(in_channels=1, base_channels=32)
    assert not any(isinstance(layer, torch.nn.ConvTranspose2d) for layer in model.modules())
    assert sum(isinstance(layer, torch.nn.Upsample) for layer in model.modules()) == 2
