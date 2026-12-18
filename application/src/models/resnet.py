# -*- coding: utf-8 -*-
"""
ResNet模型定义 (原始版本)

定义了 ResNet-50 的结构用于肺炎CT影像识别。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBN2d(nn.Module):
    """
    基础组件：卷积 + 归一化 + 可选激活
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, act=None):
        super(ConvBN2d, self).__init__()
        self.act = act
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=False),
            nn.BatchNorm2d(out_channels)
        )

    def forward(self, x):
        y = self.net(x)
        if self.act == "relu":
            return F.relu(y)
        return y


class Bottleneck(nn.Module):
    """
    ResNet Bottleneck残差块
    
    结构: 1x1 Conv -> 3x3 Conv -> 1x1 Conv + Shortcut
    """
    expansion = 4

    def __init__(self, in_size, out_size, stride=1):
        super(Bottleneck, self).__init__()
        end_size = self.expansion * out_size
        
        # 主干路径
        self.layers = nn.Sequential(
            ConvBN2d(in_size, out_size, 1, act="relu"),
            ConvBN2d(out_size, out_size, 3, stride, 1, "relu"),
            ConvBN2d(out_size, end_size, 1, act=None),
        )
        
        # 捷径路径
        if in_size != end_size or stride != 1:
            self.shortcut = ConvBN2d(in_size, end_size, 1, stride, act=None)
        else:
            self.shortcut = None

    def forward(self, x):
        fx = self.layers(x)
        if self.shortcut is not None:
            x_shortcut = self.shortcut(x)
        else:
            x_shortcut = x
        y = F.relu(fx + x_shortcut)
        return y


class BasicBlock(nn.Module):
    """
    ResNet BasicBlock残差块 (用于ResNet-18/34)
    
    结构: 3x3 Conv -> 3x3 Conv + Shortcut
    """
    expansion = 1

    def __init__(self, in_size, out_size, stride=1):
        super(BasicBlock, self).__init__()
        
        self.layers = nn.Sequential(
            ConvBN2d(in_size, out_size, 3, stride, 1, "relu"),
            ConvBN2d(out_size, out_size, 3, 1, 1, act=None),
        )
        
        if in_size != out_size or stride != 1:
            self.shortcut = ConvBN2d(in_size, out_size, 1, stride, act=None)
        else:
            self.shortcut = None

    def forward(self, x):
        fx = self.layers(x)
        if self.shortcut is not None:
            x_shortcut = self.shortcut(x)
        else:
            x_shortcut = x
        y = F.relu(fx + x_shortcut)
        return y


class ResNet(nn.Module):
    """
    ResNet网络
    
    支持 ResNet-18, 34, 50
    """
    def __init__(self, in_channels=3, n_classes=3, depth=50):
        super(ResNet, self).__init__()
        
        # 根据深度选择块类型和层数
        if depth == 18:
            self.Block = BasicBlock
            n_blocks = [2, 2, 2, 2]
        elif depth == 34:
            self.Block = BasicBlock
            n_blocks = [3, 4, 6, 3]
        else:  # 50
            self.Block = Bottleneck
            n_blocks = [3, 4, 6, 3]
            
        self.e = self.Block.expansion

        # 第一层
        self.conv1 = ConvBN2d(in_channels, 64, 7, 2, 3, "relu")
        self.pool1 = nn.MaxPool2d(3, 2, 1)

        # 四个残差阶段
        self.conv2 = self._make_stage(n_blocks[0], 64, 64, 1)
        self.conv3 = self._make_stage(n_blocks[1], 64 * self.e, 128, 2)
        self.conv4 = self._make_stage(n_blocks[2], 128 * self.e, 256, 2)
        self.conv5 = self._make_stage(n_blocks[3], 256 * self.e, 512, 2)

        # 分类器
        self.pool2 = nn.AdaptiveAvgPool2d((1, 1))
        self.linear = nn.Linear(512 * self.e, n_classes)

    def _make_stage(self, n_block, in_size, out_size, stride):
        blocks = []
        blocks.append(self.Block(in_size, out_size, stride))
        
        in_size = out_size * self.e
        for _ in range(1, n_block):
            blocks.append(self.Block(in_size, out_size, stride=1))
            
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv1(x)
        x = self.pool1(x)
        
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.conv5(x)
        
        x = self.pool2(x)
        x = torch.flatten(x, 1)
        y = self.linear(x)
        return y
    
    def count_parameters(self) -> int:
        """统计可训练参数数量"""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# === 便捷函数 ===

def resnet18(n_classes=3, in_channels=3):
    """创建ResNet-18"""
    return ResNet(in_channels, n_classes, depth=18)

def resnet34(n_classes=3, in_channels=3):
    """创建ResNet-34"""
    return ResNet(in_channels, n_classes, depth=34)

def resnet50(n_classes=3, in_channels=3):
    """创建ResNet-50"""
    return ResNet(in_channels, n_classes, depth=50)

