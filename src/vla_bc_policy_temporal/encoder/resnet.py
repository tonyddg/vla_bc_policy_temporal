from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F

class SpatialSoftmax(nn.Module):
    def __init__(self, temperature: float = 1.0):
        super().__init__()
        self.temperature = temperature

    def forward(self, X: torch.Tensor):
        B, C, H, W = X.shape

        weight = torch.reshape(X, (B, C, H * W))
        weight = F.softmax(weight / self.temperature, dim = -1)
        weight = torch.reshape(weight, (B, C, H, W))

        y_idx = torch.linspace(-1, 1, H, device = X.device, dtype = X.dtype)
        y_idx = y_idx.reshape((1, 1, H))

        x_idx = torch.linspace(-1, 1, W, device = X.device, dtype = X.dtype)
        x_idx = x_idx.reshape((1, 1, W))

        if H == 1:
            y_idx = torch.zeros_like(y_idx)
        if W == 1:
            x_idx = torch.zeros_like(x_idx)

        y_center = torch.sum(
            # B, C, H 求和得到单个 Y 轴上的权重
            torch.sum(weight, dim = -1) * y_idx, dim = -1
        ) # B, C
        x_center = torch.sum(
            # B, C, W
            torch.sum(weight, dim = -2) * x_idx, dim = -1
        ) # B, C

        # B, 2C
        res = torch.concat([y_center, x_center], dim = -1)
        return res

def make_norm_layer(
    num_channels: int,
    is_use_group_norm: bool = False,
    num_group_channels: int = 8,
) -> nn.Module:

    if not is_use_group_norm:
        return nn.BatchNorm2d(num_channels)

    if num_group_channels <= 0:
        raise ValueError("num_group_channels must be positive")

    if num_channels % num_group_channels != 0:
        raise ValueError(
            f"num_channels ({num_channels}) must be divisible "
            f"by num_group_channels ({num_group_channels})"
        )

    return nn.GroupNorm(
        num_groups=num_channels // num_group_channels,
        num_channels=num_channels,
    )

class ResidualConv(nn.Module):
    def __init__(
            self,
            in_channels: int,
            out_channels: Optional[int] = None,
            stride: int = 1,
            # 使用 GroupNorm 代替 BatchNorm
            is_use_group_norm: bool = False,
            num_group_channels: int = 8, # 每个 group 内的特征数
        ):
        super().__init__()

        if out_channels is None:
            out_channels = in_channels

        def norm_layer():
            return make_norm_layer(
                out_channels,
                is_use_group_norm,
                num_group_channels,
            )
        
        self.main_side = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels,
                # BN 本身已经有可学习的 weight 和 bias，Conv 的 bias 基本会被 BN 抵消
                kernel_size = 3, stride = stride, padding = 1, bias = False
            ), 

            norm_layer(),

            nn.ReLU(True),
            nn.Conv2d(
                out_channels, out_channels,
                kernel_size = 3, stride = 1, padding = 1, bias = False
            ), 

            norm_layer(),
        )

        # 当输入通道与主干通道不同时, 需要使用 1x1 卷积调整通道数
        if out_channels != in_channels or stride != 1:
            self.res_side = nn.Sequential(
                nn.Conv2d(
                    in_channels, out_channels,
                    kernel_size = 1, stride = stride, padding = 0, bias = False
                ),

                norm_layer(),
            )
        else:
            self.res_side = nn.Identity()

        self.add_activate = nn.ReLU(True)
    
    def forward(self, X):
        main_feat = self.main_side(X)
        res_feat = self.res_side(X)
        return self.add_activate(torch.add(main_feat, res_feat))

class ResNetStage(nn.Module):
    def __init__(
            self, 
            in_channels: int,
            out_channels: int,
            num_resconv: int,
            shrink_feat: bool = True,
            # 使用 GroupNorm 代替 BatchNorm
            is_use_group_norm: bool = False,
            num_group_channels: int = 8, # 每个 group 内的特征数
        ):
        '''
        * `shrink_feat` 是否采用特征大小减半的结构
        '''
        super().__init__()

        first_stride = 1
        if shrink_feat:
            first_stride = 2

        blks = []
        for i in range(num_resconv):
            # 每个 ResNet Stage 中, 由第一个 ResBlock 负责转换通道数与降低特征尺寸
            if i == 0:
                blks.append(ResidualConv(
                    in_channels, out_channels, first_stride, 
                    is_use_group_norm = is_use_group_norm,
                    num_group_channels = num_group_channels,
                ))
            # 后续 ResBlock 仅提取特征
            else:
                blks.append(ResidualConv(
                    out_channels, out_channels, 1,
                    is_use_group_norm = is_use_group_norm,
                    num_group_channels = num_group_channels,
                ))
        self.model = nn.Sequential(*blks)
    
    def forward(self, X):
        return self.model(X)

class ResNetEncoder(nn.Module):
    def __init__(
        self,
        in_channels: int = 3,
        # 取 [3, 4, 6, 3] 变为 ResNet-34
        block_repeat: list[int] = [2, 2, 2, 2],
        # 取 [32, 32, 64, 128, 256] 变为半宽形式的 ResNet
        feat_channels: list[int] = [64, 64, 128, 256, 512],
        # 启用空间 softmax, 启用后输出的特征为 2 * feat_channels[-1]
        is_use_spatial_softmax: bool = False,
        temperature: float = 1.0, # softmax 温度
        # 使用 GroupNorm 代替 BatchNorm
        is_use_group_norm: bool = False,
        num_group_channels: int = 8, # 每个 group 内的特征数
        # 是否使用推荐方式初始化权重
        is_init_weight: bool = True,
        # 将残差主分支最后一个归一化层的缩放参数初始化为 0
        # 初始状态下主要由 Shortcut 传递特征, torch vision 推荐做法
        is_zero_init_residual: bool = False, 
    ):
        super().__init__()

        head = nn.Sequential(
            nn.Conv2d(in_channels, feat_channels[0], 7, 2, 3),
            make_norm_layer(
                feat_channels[0],
                is_use_group_norm,
                num_group_channels,
            ),
            nn.ReLU(True),
            nn.MaxPool2d(3, 2, 1)
        )

        stage_list = []
        for i in range(4):
            stage_list.append(
                ResNetStage(
                    feat_channels[i], feat_channels[i + 1], block_repeat[i], 
                    False if i == 0 else True, # 第一个 Stage 没有对特征尺寸减半
                    is_use_group_norm = is_use_group_norm,
                    num_group_channels = num_group_channels,
                )
            )

        if is_use_spatial_softmax:
            dense = SpatialSoftmax(
                temperature = temperature
            )
        else:
            dense = nn.Sequential(
                # 同样使用了全局均值池化将图像转为特征
                nn.AdaptiveAvgPool2d((1, 1)),
                nn.Flatten(),
            )

        stage_list.insert(0, head)
        stage_list.append(dense)
        self.model = nn.Sequential(*stage_list)
        # self.model = nn.Sequential(
        #     head, s2, s3, s4, s5, dense
        # )

        if is_init_weight:
            self.init_weight(is_zero_init_residual)

    def init_weight(
        self,
        zero_init_residual: bool
    ):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, ResidualConv):
                    nn.init.zeros_(m.main_side[-1].weight)

    def forward(self, X):
        return self.model(X)

# if __name__ == "__main__":
    
#     from model_garage.cls.lit_module import ClsLitModule
#     model = ClsLitModule(
#         ResNetEncoder, dict(),
#         input_size = (3, 32, 32),
#         decoder_kwargs = dict(
#             num_classes = 10
#         )
#     )
