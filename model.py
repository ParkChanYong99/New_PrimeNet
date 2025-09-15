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
        self.conv1x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 2), padding=(0, 0))
        self.conv3x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(3, 2), padding=(1, 0))
        self.conv9x2 = nn.Conv2d(in_channels, out_channels, kernel_size=(9, 2), padding=(4, 0))
        conv_num = 3
        # 채널 어텐션은 남겨두어 채널간 중요도를 조절하게 할 수 있으나,
        # 실험의 명확성을 위해 이 역시 제거하거나 단순한 1x1 conv로 대체 가능
        # 여기서는 ChannelAttention을 제거하고 1x1 Conv로 채널을 합치는 역할만 수행
        self.adjust_channels = nn.Conv2d(conv_num * out_channels, out_channels, kernel_size=1)

    def forward(self, x):
        out1x2 = self.conv1x2(x)
        out3x2 = self.conv3x2(x)
        out9x2 = self.conv9x2(x)
        concat_out = torch.cat([out1x2, out3x2, out9x2], dim=1)
        return self.adjust_channels(concat_out)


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
# 최종 제안 모델: PrimeNet_DualStream
# - 서열 정보와 부가 정보를 분리하여 처리한 후 결합하는 구조
# =================================================================================

class PrimeNet_DualStream(nn.Module):
    def __init__(self,
                 dnabert_embedding_dim=768, transformer_d_model=256, transformer_nhead=8,
                 num_encoder_layers=2, dim_feedforward=512, meta_input_channels=4,
                 meta_cnn_channels_1=64, meta_cnn_channels_2=128, fusion_mlp_hidden_size=800,
                 branch_mlp_hidden_size=192, dropout_rate=0.5):
                 
        super(PrimeNet_DualStream, self).__init__()

        # --- 스트림 1: 서열 정보 처리부 (Transformer) ---
        self.seq_input_projection = nn.Linear(dnabert_embedding_dim, transformer_d_model)
        self.seq_pos_encoder = PositionalEncoding(transformer_d_model, dropout_rate)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, transformer_d_model))
        encoder_layers = nn.TransformerEncoderLayer(transformer_d_model, transformer_nhead, dim_feedforward, dropout_rate, batch_first=True)
        self.sequence_transformer = nn.TransformerEncoder(encoder_layers, num_encoder_layers)

        # --- 스트림 2: 부가 정보 처리부 (Small CNN) ---
        self.meta_cnn = nn.Sequential(
            nn.Conv2d(meta_input_channels, meta_cnn_channels_1, kernel_size=(3, 1), padding=(1, 0)),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
            nn.LayerNorm([meta_cnn_channels_1, 64, 1]),
            nn.Dropout(dropout_rate),
            ResidualConvBlock(meta_cnn_channels_1, meta_cnn_channels_2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=(2,1)),
            nn.AdaptiveAvgPool2d((1, 1))
        )
        
        # --- 결합 및 예측 헤드 ---
        fusion_input_dim = transformer_d_model + meta_cnn_channels_2
        self.fc1_shared = nn.Sequential(
            nn.Linear(fusion_input_dim, fusion_mlp_hidden_size),
            nn.ReLU(),
            nn.Dropout(dropout_rate)
        )
        self.fc1_branch1 = nn.Sequential(
            nn.Linear(fusion_mlp_hidden_size, branch_mlp_hidden_size),
            nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(branch_mlp_hidden_size, 1)
        )
        self.fc1_branch2 = nn.Sequential(
            nn.Linear(fusion_mlp_hidden_size, branch_mlp_hidden_size),
            nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(branch_mlp_hidden_size, 1)
        )
        self.fc1_branch3 = nn.Sequential(
            nn.Linear(fusion_mlp_hidden_size, branch_mlp_hidden_size),
            nn.ReLU(), nn.Dropout(dropout_rate),
            nn.Linear(branch_mlp_hidden_size, 1)
        )

    # --- 두 개의 스트림을 처리하는 공유 모듈 ---
    def process_stream(self, seq_embedding, meta_info):
        seq_x = self.seq_input_projection(seq_embedding)
        cls_tokens = self.cls_token.expand(seq_x.shape[0], -1, -1)
        seq_x = torch.cat((cls_tokens, seq_x), dim=1)
        seq_x = self.seq_pos_encoder(seq_x)
        seq_output = self.sequence_transformer(seq_x)
        seq_vector = seq_output[:, 0, :]
        meta_vector = self.meta_cnn(meta_info).flatten(start_dim=1)
        return seq_vector, meta_vector

    # ★★★ 4개의 입력을 받는 수정된 forward 함수 ★★★
    def forward(self, initial_seq_emb, initial_meta, mutated_seq_emb, mutated_meta):
        initial_seq_vec, initial_meta_vec = self.process_stream(initial_seq_emb, initial_meta)
        mutated_seq_vec, mutated_meta_vec = self.process_stream(mutated_seq_emb, mutated_meta)

        seq_diff = initial_seq_vec - mutated_seq_vec
        meta_diff = initial_meta_vec - mutated_meta_vec
        
        fusion_vector = torch.cat([seq_diff, meta_diff], dim=1)
        
        shared_output = self.fc1_shared(fusion_vector)
        out1 = self.fc1_branch1(shared_output)
        out2 = self.fc1_branch2(shared_output)
        out3 = self.fc1_branch3(shared_output)

        return torch.cat([out1, out2, out3], dim=1)
