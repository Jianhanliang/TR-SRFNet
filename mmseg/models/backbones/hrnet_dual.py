import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.modules.batchnorm import _BatchNorm

from mmcv.cnn import build_conv_layer, build_norm_layer
from mmcv.cnn import ConvModule
from mmcv.runner import BaseModule

from ..builder import BACKBONES
from .hrnet import HRNet


class SurfacePartitionRelationFusionBlock(nn.Module):


    def __init__(self,
                 rgb_channels,
                 traj_channels=64,
                 num_regions=8,
                 relation_channels=64,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()

        self.rgb_channels = int(rgb_channels)
        self.traj_channels = int(traj_channels)
        self.num_regions = int(num_regions)
        self.relation_channels = int(relation_channels)

        if self.num_regions < 2:
            raise ValueError('num_regions must be at least 2')
        if self.relation_channels <= 0:
            raise ValueError('relation_channels must be positive')

        self.surface_encoder = ConvModule(
            self.rgb_channels,
            self.relation_channels,
            kernel_size=3,
            padding=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))

        self.mobility_encoder = ConvModule(
            self.traj_channels,
            self.relation_channels,
            kernel_size=1,
            conv_cfg=conv_cfg,
            norm_cfg=norm_cfg,
            act_cfg=dict(type='ReLU'))

        self.partition_logits = nn.Conv2d(
            self.relation_channels,
            self.num_regions,
            kernel_size=1)

        self.relation_encoder = nn.Sequential(
            nn.Conv2d(
                self.relation_channels * 4,
                self.relation_channels,
                kernel_size=1),
            ConvModule(
                self.relation_channels,
                self.relation_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=dict(type='ReLU')))

        self.pixel_discriminator = nn.Sequential(
            ConvModule(
                self.relation_channels * 4,
                self.relation_channels,
                kernel_size=3,
                padding=1,
                conv_cfg=conv_cfg,
                norm_cfg=norm_cfg,
                act_cfg=dict(type='ReLU')),
            nn.Conv2d(
                self.relation_channels,
                self.relation_channels,
                kernel_size=1))


        nn.init.constant_(self.pixel_discriminator[-1].weight, 0)
        nn.init.constant_(self.pixel_discriminator[-1].bias, 2.0)

        self.restore = nn.Conv2d(
            self.relation_channels,
            self.rgb_channels + self.traj_channels,
            kernel_size=1)

        nn.init.constant_(self.restore.weight, 0)
        nn.init.constant_(self.restore.bias, 0)


    def forward(self, rgb_feat, traj_feat):
        if rgb_feat.shape[0] != traj_feat.shape[0]:
            raise ValueError('RGB and trajectory batch sizes must match')
        if rgb_feat.shape[2:] != traj_feat.shape[2:]:
            raise ValueError('RGB and trajectory spatial sizes must match')

        base = torch.cat([rgb_feat, traj_feat], dim=1)

        surface_feat = self.surface_encoder(rgb_feat)
        mobility_feat = self.mobility_encoder(traj_feat)

        assignment = torch.softmax(
            self.partition_logits(surface_feat), dim=1)

        batch_size, _, height, width = assignment.shape
        region_weights = assignment.flatten(2)
        region_denominator = region_weights.sum(
            dim=2, keepdim=True).clamp_min(1e-6)

        surface_flat = surface_feat.flatten(2).transpose(1, 2)
        mobility_flat = mobility_feat.flatten(2).transpose(1, 2)

        surface_tokens = torch.bmm(
            region_weights, surface_flat) / region_denominator
        mobility_tokens = torch.bmm(
            region_weights, mobility_flat) / region_denominator

        surface_center_flat = torch.bmm(
            region_weights.transpose(1, 2), surface_tokens)
        mobility_center_flat = torch.bmm(
            region_weights.transpose(1, 2), mobility_tokens)

        surface_center = surface_center_flat.transpose(1, 2).reshape(
            batch_size, self.relation_channels, height, width)
        mobility_center = mobility_center_flat.transpose(1, 2).reshape(
            batch_size, self.relation_channels, height, width)

        surface_delta = surface_feat - surface_center
        mobility_delta = mobility_feat - mobility_center

        relation_input = torch.cat([
            surface_delta,
            mobility_delta,
            surface_delta * mobility_delta,
            torch.abs(surface_delta - mobility_delta),
        ], dim=1)

        discriminator_input = torch.cat([
            surface_feat,
            mobility_feat,
            surface_delta,
            mobility_delta,
        ], dim=1)

        relation_map = self.relation_encoder(relation_input)
        alpha = torch.sigmoid(self.pixel_discriminator(discriminator_input))
        modulated_relation = relation_map * alpha

        residual = self.restore(modulated_relation)
        output = base + residual

        return output


class MultiScaleTrajectoryRefinement(nn.Module):


    def __init__(self,
                 channels,
                 regional_mode='normal',
                 strip_channels=16,
                 gamma_init=0.0,
                 conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True)):
        super().__init__()
        assert regional_mode in ('none', 'weak', 'normal')
        self.regional_mode = regional_mode
        self.local_branch = nn.Sequential(
            build_conv_layer(conv_cfg, channels, channels, 3, padding=1, bias=False),
            build_norm_layer(norm_cfg, channels)[1],
            nn.ReLU(inplace=True),
            build_conv_layer(conv_cfg, channels, channels, 3, padding=1, bias=False),
            build_norm_layer(norm_cfg, channels)[1],
            nn.ReLU(inplace=True),
        )

        self.strip_5 = nn.Sequential(
            build_conv_layer(conv_cfg, channels, strip_channels, (1, 5), padding=(0, 2), bias=False),
            build_norm_layer(norm_cfg, strip_channels)[1],
            nn.ReLU(inplace=True),
            build_conv_layer(conv_cfg, strip_channels, strip_channels, (5, 1), padding=(2, 0), bias=False),
            build_norm_layer(norm_cfg, strip_channels)[1],
            nn.ReLU(inplace=True),
        )
        self.strip_7 = nn.Sequential(
            build_conv_layer(conv_cfg, channels, strip_channels, (1, 7), padding=(0, 3), bias=False),
            build_norm_layer(norm_cfg, strip_channels)[1],
            nn.ReLU(inplace=True),
            build_conv_layer(conv_cfg, strip_channels, strip_channels, (7, 1), padding=(3, 0), bias=False),
            build_norm_layer(norm_cfg, strip_channels)[1],
            nn.ReLU(inplace=True),
        )
        self.strip_merge = nn.Sequential(
            build_conv_layer(conv_cfg, strip_channels * 2, channels, 1, bias=False),
            build_norm_layer(norm_cfg, channels)[1],
            nn.ReLU(inplace=True),
        )

        if regional_mode == 'weak':
            self.regional_branch = nn.Sequential(
                nn.AvgPool2d(kernel_size=3, stride=1, padding=1),
                build_conv_layer(conv_cfg, channels, channels, 3, padding=1, bias=False),
                build_norm_layer(norm_cfg, channels)[1],
                nn.ReLU(inplace=True),
            )
        elif regional_mode == 'normal':
            self.regional_branch = nn.Sequential(
                build_conv_layer(conv_cfg, channels, channels, 3, padding=1, bias=False),
                build_norm_layer(norm_cfg, channels)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(conv_cfg, channels, channels, 3, padding=2, dilation=2, bias=False),
                build_norm_layer(norm_cfg, channels)[1],
                nn.ReLU(inplace=True),
            )
        else:
            self.regional_branch = None

        if regional_mode != 'none':
            self.verifier = nn.Sequential(
                build_conv_layer(conv_cfg, channels * 4, channels, 3, padding=1, bias=False),
                build_norm_layer(norm_cfg, channels)[1],
                nn.ReLU(inplace=True),
                build_conv_layer(conv_cfg, channels, 1, 1, bias=True),
                nn.Sigmoid(),
            )
            merge_channels = channels * 3
        else:
            self.verifier = None
            merge_channels = channels * 2

        self.merge = nn.Sequential(
            build_conv_layer(conv_cfg, merge_channels, channels, 1, bias=False),
            build_norm_layer(norm_cfg, channels)[1],
            nn.ReLU(inplace=True),
            build_conv_layer(conv_cfg, channels, channels, 3, padding=1, bias=False),
            build_norm_layer(norm_cfg, channels)[1],
        )

        self.gamma = nn.Parameter(torch.tensor(float(gamma_init)))

    def forward(self, x):
        local = self.local_branch(x)
        strip = self.strip_merge(torch.cat(
            [self.strip_5(x), self.strip_7(x)], dim=1))
        if self.regional_branch is None:
            delta = self.merge(torch.cat([local, strip], dim=1))
        else:
            regional = self.regional_branch(x)
            verifier = self.verifier(torch.cat([x, local, strip, regional], dim=1))
            delta = self.merge(torch.cat([local, strip, verifier * regional], dim=1))
        return x + self.gamma * delta


@BACKBONES.register_module()
class HRNetDual(BaseModule):
    def __init__(self, extra, traj_in_channels=4, traj_out_channels=64,
                 rgb_channels=(48, 96, 192, 384), norm_eval=False,
                 mtr_regional_modes=('none', 'weak', 'normal', 'normal'),
                 mtr_gamma_init=0.0, sprf_scales=(0, 1), sprf_num_regions=8,
                 sprf_relation_channels=64, conv_cfg=None,
                 norm_cfg=dict(type='BN', requires_grad=True),
                 pretrained=None, init_cfg=None):
        super().__init__(init_cfg)
        self.rgb_net = HRNet(
            extra=extra, in_channels=3, conv_cfg=conv_cfg, norm_cfg=norm_cfg,
            norm_eval=norm_eval, pretrained=pretrained, init_cfg=None)
        self.traj_in_channels = traj_in_channels
        self.norm_eval = norm_eval

        downsamples = []
        in_channels = traj_in_channels
        for _ in range(5):
            downsamples.append(nn.Sequential(
                build_conv_layer(
                    conv_cfg, in_channels, traj_out_channels, 3,
                    stride=2, padding=1, bias=False),
                build_norm_layer(norm_cfg, traj_out_channels)[1],
                nn.ReLU(inplace=True)))
            in_channels = traj_out_channels
        self.traj_down = nn.ModuleList(downsamples)

        self.mtr_layers = nn.ModuleList([
            MultiScaleTrajectoryRefinement(
                channels=traj_out_channels, regional_mode=mode,
                gamma_init=mtr_gamma_init, conv_cfg=conv_cfg, norm_cfg=norm_cfg)
            for mode in mtr_regional_modes
        ])
        self.sprf_layers = nn.ModuleDict({
            str(index): SurfacePartitionRelationFusionBlock(
                rgb_channels=rgb_channels[index], traj_channels=traj_out_channels,
                num_regions=sprf_num_regions, relation_channels=sprf_relation_channels,
                conv_cfg=conv_cfg, norm_cfg=norm_cfg)
            for index in sprf_scales
        })

    def forward(self, x):
        image_features = self.rgb_net(x[:, :3])
        trajectory = x[:, 3:3 + self.traj_in_channels]
        trajectory_features = []
        for stage, layer in enumerate(self.traj_down):
            trajectory = layer(trajectory)
            if stage > 0:
                refinement = self.mtr_layers[stage - 1]
                trajectory_features.append(refinement(trajectory))

        fused = []
        for index, (image, traj) in enumerate(zip(image_features, trajectory_features)):
            if traj.shape[2:] != image.shape[2:]:
                traj = F.interpolate(
                    traj, size=image.shape[2:], mode='bilinear', align_corners=False)
            key = str(index)
            if key in self.sprf_layers:
                fused.append(self.sprf_layers[key](image, traj))
            else:
                fused.append(torch.cat([image, traj], dim=1))
        return fused

    def train(self, mode=True):
        super().train(mode)
        self.rgb_net.train(mode)
        if mode and self.norm_eval:
            for module in self.modules():
                if isinstance(module, _BatchNorm):
                    module.eval()
        return self
