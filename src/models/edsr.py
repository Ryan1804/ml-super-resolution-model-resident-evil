import torch
import torch.nn as nn

#Definition of the Compact ESDR structure with reduced number of Residual Blocks due to hardware limitations

SCALE = 2

class ResidualBlock(nn.Module):

    def __init__(self, channels=64, res_scale=0.1):

        super().__init__()

        self.res_scale = res_scale

        self.block = nn.Sequential(

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(inplace=True),

            nn.Conv2d(
                channels,
                channels,
                kernel_size=3,
                padding=1
            )
        )

    def forward(self, x):

        residual = self.block(x)

        return x + residual * self.res_scale


class Upsampler(nn.Module):

    def __init__(self, scale, channels):

        super().__init__()

        if scale != 2:
            raise ValueError(
                "Este Upsampler suporta SCALE = 2 apenas."
            )

        self.body = nn.Sequential(

            nn.Conv2d(
                channels,
                channels * 4,
                kernel_size=3,
                padding=1
            ),

            nn.PixelShuffle(2)
        )

    def forward(self, x):

        return self.body(x)
    
class EDSR(nn.Module):

    def __init__(
        self,
        scale=SCALE,
        channels=64,
        num_blocks=8
    ):

        super().__init__()

        self.head = nn.Conv2d(
            3,
            channels,
            kernel_size=3,
            padding=1
        )

        self.body = nn.Sequential(
            *[
                ResidualBlock(channels)
                for _ in range(num_blocks)
            ]
        )

        self.body_conv = nn.Conv2d(
            channels,
            channels,
            kernel_size=3,
            padding=1
        )

        self.upsampler = Upsampler(
            scale,
            channels
        )

        self.tail = nn.Conv2d(
            channels,
            3,
            kernel_size=3,
            padding=1
        )

    def forward(self, x):

        x = self.head(x)

        residual = self.body(x)

        residual = self.body_conv(residual)

        x = x + residual

        x = self.upsampler(x)

        x = self.tail(x)

        return x