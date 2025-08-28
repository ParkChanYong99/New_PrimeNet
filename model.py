import torch
import torch.nn as nn
import math

# =================================================================================
# 1. 기존 PrimeNet의 구성 요소 (Attention 모듈은 정의만 해두고 사용하지 않음)
# =================================================================================

class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        # ... (이전과 동일한 코드)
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
        # ... (이전과 동일한 코드)
        self.conv1 = nn.Conv2d(in_channels, in_channels, kernel_size=kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return x * self.sigmoid(self.conv1(x))

class ResidualConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=(3, 1), stride=(1, 1)):
        super(ResidualConvBlock, self).__init__()
        # ... (이전과 동일한 코드)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=(1, 0))
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=(1, 1), stride=(1, 1))
        self.residual = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 1)) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.residual(x)
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        return out + residual

# MultiScaleConv2d에서 내부 어텐션 제거
class MultiScaleConv2d_NoAttn(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiScaleConv2d_NoAttn, self).__init__()

        # 최종 출력 채널(out_channels)을 3개의 브랜치가 나누어 갖도록 설정
        # out_channels가 3의 배수가 아닐 경우를 대비하여 나머지를 첫 번째 브랜치에 더해줌
        if out_channels % 3 != 0:
            print(f"Warning: out_channels ({out_channels}) is not divisible by 3. Distributing remainder.")
        branch_channels = out_channels // 3
        branch_channels_rem = out_channels % 3

        self.conv1x2 = nn.Conv2d(in_channels, branch_channels + branch_channels_rem, kernel_size=(1, 2), padding=(0, 0))
        self.conv3x2 = nn.Conv2d(in_channels, branch_channels, kernel_size=(3, 2), padding=(1, 0))
        self.conv9x2 = nn.Conv2d(in_channels, branch_channels, kernel_size=(9, 2), padding=(4, 0))
        
        # 이제 adjust_channels 레이어가 필요 없어졌습니다. concat 결과가 바로 out_channels가 됩니다.
        # self.adjust_channels = nn.Conv2d(conv_num * out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        out1x2 = self.conv1x2(x)
        out3x2 = self.conv3x2(x)
        out9x2 = self.conv9x2(x)
        # 3개 브랜치의 출력을 합치면, 그 채널 수가 바로 이 모듈의 최종 out_channels가 됩니다.
        return torch.cat([out1x2, out3x2, out9x2], dim=1)


# =================================================================================
# 2. 새로 추가된 모듈: PositionalEncoding
# =================================================================================

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, dropout=0.1, max_len=5000):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # pe shape: (1, max_len, d_model) for batch_first=True
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # --- !!! 수정된 부분 !!! ---
        # .transpose(0, 1)을 제거하여 shape을 (1, 5000, 256)으로 유지합니다.
        pe = pe.unsqueeze(0) 
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        # self.pe의 seq_len 차원을 x의 seq_len에 맞게 슬라이싱하여 더합니다.
        # [1, 5000, 256] -> [1, 33, 256] + [32, 33, 256] -> 브로드캐스팅으로 덧셈 가능
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# =================================================================================
# 3. 모델 아키텍처 재구성: PrimeNet_Transformer_V2
# =================================================================================

class PrimeNet(nn.Module):
    def __init__(self,
                 # CNN 파라미터
                 cnn_input_channels=104, # dna2vec(100) + 부가정보(4)
                 cnn_channels_1=128, 
                 cnn_channels_2=256, 
                 cnn_channels_3=256, 
                 
                 # Transformer 파라미터 (조정 가능한 하이퍼파라미터)
                 d_model=256,
                 nhead=8,
                 num_encoder_layers=4,
                 dim_feedforward=1024,
                 dropout=0.1,
                 
                 # MLP 파라미터
                 mlp_input_size=256,
                 mlp_hidden_size=800,
                 mlp_branch_hidden_size=192):
                 
        super(PrimeNet, self).__init__()

        # --- 1. CNN Backbone (내부 어텐션 제거 버전) ---
        self.cnn_backbone = nn.Sequential(
            MultiScaleConv2d_NoAttn(cnn_input_channels, cnn_channels_1),
            nn.ReLU(inplace=False),
            nn.LayerNorm([cnn_channels_1, 128, 1]),
            nn.Dropout(0.3),
            
            ResidualConvBlock(cnn_channels_1, cnn_channels_2),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=(2, 1)), # 128 -> 64
            nn.LayerNorm([cnn_channels_2, 64, 1]),
            nn.Dropout(0.002),

            ResidualConvBlock(cnn_channels_2, cnn_channels_3),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(kernel_size=(2, 1)), # 64 -> 32
            nn.LayerNorm([cnn_channels_3, 32, 1]),
            nn.Dropout(0.2),
        )
        
        # --- 2. CNN-Transformer Interface ---
        self.input_projection = nn.Linear(cnn_channels_3, d_model)
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # --- 3. Transformer Encoder ---
        encoder_layers = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layers, num_encoder_layers)

        # --- 4. Prediction Head ---
        self.fc1_shared = nn.Sequential(
            nn.Linear(mlp_input_size, mlp_hidden_size),
            nn.ReLU(),
            nn.Dropout(0.15)
        )
        self.fc1_branch1 = nn.Sequential(
            nn.Linear(mlp_hidden_size, mlp_branch_hidden_size),
            nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(mlp_branch_hidden_size, 1)
        )
        self.fc1_branch2 = nn.Sequential(
            nn.Linear(mlp_hidden_size, mlp_branch_hidden_size),
            nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(mlp_branch_hidden_size, 1)
        )
        self.fc1_branch3 = nn.Sequential(
            nn.Linear(mlp_hidden_size, mlp_branch_hidden_size),
            nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(mlp_branch_hidden_size, 1)
        )


    def forward(self, x):
        # 1. CNN Backbone
        # 입력 x: (Batch_size, 8, 128, 1) 로 가정
        x = self.cnn_backbone(x)  # 출력: (Batch_size, cnn_channels_3, 32, 1)
        
        # 2. CNN-Transformer Interface
        x = x.squeeze(-1)              # (Batch_size, cnn_channels_3, 32)
        x = x.permute(0, 2, 1)         # (Batch_size, 32, cnn_channels_3)
        
        x = self.input_projection(x)   # (Batch_size, 32, d_model)

        # PyTorch Transformer는 (seq_len, batch_size, d_model) 입력을 기본으로 함
        # batch_first=True로 설정했으므로 (batch_size, seq_len, d_model) 유지
        
        cls_tokens = self.cls_token.expand(x.shape[0], -1, -1)
        x = torch.cat((cls_tokens, x), dim=1) # (Batch_size, 33, d_model)
        
        x = self.pos_encoder(x)
        
        # 3. Transformer Encoder
        x = self.transformer_encoder(x) # (Batch_size, 33, d_model)
        
        # 4. Prediction Head
        cls_output = x[:, 0, :] # (Batch_size, d_model)
        
        shared_output = self.fc1_shared(cls_output)
        
        out1 = self.fc1_branch1(shared_output)
        out2 = self.fc1_branch2(shared_output)
        out3 = self.fc1_branch3(shared_output)

        return torch.cat([out1, out2, out3], dim=1)
