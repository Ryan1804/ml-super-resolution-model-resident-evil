import torch
import torch.nn as nn

#Definition of the Compact ESDR structure with reduced number of Residual Blocks due to hardware limitations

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

        layers = []

        if scale == 4:

            layers.append(
                nn.Conv2d(
                    channels,
                    channels * 4,
                    kernel_size=3,
                    padding=1
                )
            )

            layers.append(
                nn.PixelShuffle(2)
            )

            layers.append(
                nn.Conv2d(
                    channels,
                    channels * 4,
                    kernel_size=3,
                    padding=1
                )
            )

            layers.append(
                nn.PixelShuffle(2)
            )

        else:

            raise ValueError(
                "Este Upsampler suporta scale=4."
            )

        self.body = nn.Sequential(*layers)

    def forward(self, x):

        return self.body(x)


class EDSR(nn.Module):

    def __init__(
        self,
        scale=4,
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