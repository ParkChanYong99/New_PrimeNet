import torch
import torch.nn as nn
import math

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        reduced_channels = max(1, in_channels // reduction_ratio)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(in_channels, reduced_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(reduced_channels, in_channels, kernel_size=1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.fc2(self.relu(self.fc1(self.avg_pool(x))))
        return x * self.sigmoid(avg_out)

class Conv_Attention(nn.Module):
    def __init__(self, in_channels, kernel_size=3):
        super(Conv_Attention, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()
        # self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0, bias=False)
    def forward(self, x):
        # return self.conv2(x) * self.sigmoid(self.conv1(x))
        return x * self.sigmoid(self.conv1(x))

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 1), stride=(1, 1)):
        super(ResidualConvBlock, self).__init__()
        # 第一层卷积
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=(1, 0))
        self.relu = nn.ReLU(inplace=True)
        # 第二层卷积
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 1), stride=(1, 1))       
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        # 计算残差
        residual = self.residual(x)
        # 卷积过程
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        # 返回卷积后的输出与残差相加
        return out + residual

# 多尺度卷积层
class MultiScaleConv2d(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv2d, self).__init__()
        self.conv1x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 2), padding=(0, 0))
        self.attn1x2 = Conv_Attention(out_channels) # 添加注意力机制
        self.conv3x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 2), padding=(1, 0))
        self.attn3x2 = Conv_Attention(out_channels) # 添加注意力机制
        self.conv9x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(9, 2), padding=(4, 0))
        self.attn9x2 = Conv_Attention(out_channels) # 添加注意力机制
        conv_num = 3    
        self.attn_cat = ChannelAttention(conv_num * out_channels)
        
        # 一个额外的卷积层来将输出通道数调整为你需要的通道数
        self.adjust_channels = nn.Conv2d(conv_num * out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        # 分别通过不同尺度的卷积层
        out1x2 = self.conv1x2(x)
        out1x2 = self.attn1x2(out1x2)
        out3x2 = self.conv3x2(x)
        out3x2 = self.attn3x2(out3x2)
        out9x2 = self.conv9x2(x)
        out9x2 = self.attn9x2(out9x2)
        
        # 拼接后调整通道数
        concat_out = torch.cat([out1x2, out3x2, out9x2], dim=1)
        concat_out = self.attn_cat(concat_out)
        return self.adjust_channels(concat_out)

# =================================================================================
# PrimeNet 메인 모델 (DNABERT-2 입력에 맞게 수정됨)
# =================================================================================
class PrimeNet(nn.Module):
    def __init__(self):
        super(PrimeNet, self).__init__()
        
        # --- 채널 흐름 재설계: 772 -> 512 -> 256 -> 256 ---
        # 입력 채널 수가 크게 늘었으므로, 내부 채널 수를 합리적으로 재설계합니다.
        INPUT_CHANNELS = 772  # <--- 변경: DNABERT(768) + 부가정보(4)
        CHANNELS_1 = 512
        CHANNELS_2 = 256
        CHANNELS_3 = 256
        
        # 첫 번째 레이어들의 in_channels를 772로 변경
        self.attn0 = Conv_Attention(INPUT_CHANNELS)                  # <--- 변경: 8 -> 772
        self.conv1 = MultiScaleConv2d(INPUT_CHANNELS, CHANNELS_1)     # <--- 변경: in=8, out=112  -> in=772, out=512

        # 두 번째 블록의 채널 수 변경
        self.conv2 = ResidualConvBlock(CHANNELS_1, CHANNELS_2)        # <--- 변경: in=112, out=144 -> in=512, out=256

        # 세 번째 블록의 채널 수 변경
        self.conv3 = ResidualConvBlock(CHANNELS_2, CHANNELS_3)        # <--- 변경: in=144, out=144 -> in=256, out=256

        # LayerNorm의 차원 수정 (채널, 높이, 너비)
        self.norm1 = nn.LayerNorm([CHANNELS_1, 128, 1])              # <--- 변경: 112 -> 512
        self.norm2 = nn.LayerNorm([CHANNELS_2, 64, 1])               # <--- 변경: 144 -> 256
        self.norm3 = nn.LayerNorm([CHANNELS_3, 32, 1])               # <--- 변경: 144 -> 256

        # Attention 모듈의 채널 수 수정
        self.attn1 = Conv_Attention(CHANNELS_1)                      # <--- 변경: 112 -> 512
        self.attn2 = Conv_Attention(CHANNELS_2)                      # <--- 변경: 144 -> 256
        self.attn3 = Conv_Attention(CHANNELS_3)                      # <--- 변경: 144 -> 256
        self.attn4 = ChannelAttention(CHANNELS_3)                    # <--- 변경: 144 -> 256

        # Dropout 및 Pooling 레이어는 수정 필요 없음
        self.dropout1 = nn.Dropout(0.3)
        self.dropout2 = nn.Dropout(0.002)
        self.dropout3 = nn.Dropout(0.2)
        self.pool = nn.MaxPool2d(kernel_size=(2, 1))

        # FC 레이어의 입력 크기 재계산 및 수정 (매우 중요)
        # 최종 피처맵 크기: (Batch, 채널, 높이, 너비) = (B, 256, 32, 1)
        # Flatten 후 크기: B * (256 * 32 * 1) = B * 8192
        final_conv_output_size = CHANNELS_3 * 32 # 256 * 32 = 8192
        
        self.fc1_shared = nn.Sequential(
            nn.Linear(final_conv_output_size, 800),                  # <--- 변경: 18*8*32 -> 8192
            nn.ReLU(),
            nn.Dropout(0.15)
        )

        # 독립적인 브랜치들은 수정 필요 없음
        self.fc1_branch1 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))
        self.fc1_branch2 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))
        self.fc1_branch3 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))

    def forward(self, x):
        # forward 패스의 로직 자체는 변경할 필요가 없습니다.
        x = self.attn0(x)
        x = self.conv1(x)
        x = nn.ReLU(inplace=False)(x)
        x = self.norm1(x)
        x = self.dropout1(x)
        x = self.attn1(x)

        x = self.conv2(x)
        x = nn.ReLU(inplace=False)(x)
        x = self.pool(x)
        x = self.norm2(x)
        x = self.dropout2(x)
        x = self.attn2(x)

        x = self.conv3(x)
        x = nn.ReLU(inplace=False)(x)
        x = self.pool(x)
        x = self.norm3(x)
        x = self.dropout3(x)
        x = self.attn3(x)
        x = self.attn4(x)

        x = x.view(x.size(0), -1)
        
        x = self.fc1_shared(x)
        
        out1 = self.fc1_branch1(x)
        out2 = self.fc1_branch2(x)
        out3 = self.fc1_branch3(x)

        return torch.cat([out1, out2, out3], dim=1)