import torch
import torch.nn as nn
import math

# --------------------------------------------------------------------------------
# 1. Transformer를 위한 위치 인코딩(Positional Encoding) 모듈
# --------------------------------------------------------------------------------
class PositionalEncoding(nn.Module):
    """
    Adds positional information to the input embeddings.
    입력 임베딩에 위치 정보를 더해줍니다.
    """
    def __init__(self, d_model, dropout=0.1, max_len=512):
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Create a positional encoding matrix of shape (max_len, d_model)
        # (max_len, d_model) 모양의 위치 인코딩 행렬 생성
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0) # Shape: (1, max_len, d_model) for batch_first=True
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x shape: (batch_size, seq_len, d_model)
        # Add positional encoding to the input tensor x.
        # 입력 텐서 x에 위치 인코딩 값을 더합니다.
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

# --------------------------------------------------------------------------------
# 2. 새로운 Transformer+dnabert2 기반 PrimeNet 모델
# --------------------------------------------------------------------------------
class PrimeNet(nn.Module): # 클래스 이름을 PrimeNet으로 유지하여 train.py와 호환
    def __init__(self, 
                 # 모델 하이퍼파라미터
                 input_dim=772,             # DNABERT(768) + 부가정보(4)
                 d_model=256,               # Transformer의 메인 차원
                 nhead=8,                   # Transformer 어텐션 헤드 수
                 num_encoder_layers=6,      # Transformer 인코더 레이어 수
                 dim_feedforward=1024,      # Transformer 내부 FC 레이어 차원
                 dropout=0.1):
        super().__init__()
        
        # --- 1. 입력 프로젝션 레이어 ---
        # 772차원의 입력 벡터를 Transformer의 메인 차원(d_model)으로 변환
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # --- 2. Transformer 구성 요소 ---
        self.pos_encoder = PositionalEncoding(d_model, dropout)
        encoder_layer = nn.TransformerEncoderLayer(d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_encoder_layers)
        
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        self.sep_token = nn.Parameter(torch.zeros(1, 1, d_model))

        # --- 3. 최종 예측을 위한 MLP 헤드 ---
        self.fc1_shared = nn.Sequential(
            nn.Linear(d_model, 800),
            nn.ReLU(),
            nn.Dropout(0.15)
        )
        self.fc1_branch1 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))
        self.fc1_branch2 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))
        self.fc1_branch3 = nn.Sequential(nn.Linear(800, 192), nn.ReLU(), nn.Dropout(0.15), nn.Linear(192, 1))

    def forward(self, initial_features, mutated_features):
        # 입력 shape: (Batch, SeqLen, 772)
        
        # 1. Transformer 입력 차원(d_model)으로 변환
        initial_projected = self.input_projection(initial_features)
        mutated_projected = self.input_projection(mutated_features)
        
        # 2. [CLS], initial, [SEP], mutated 순서로 하나의 시퀀스 생성
        batch_size = initial_features.shape[0]
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)
        sep_tokens = self.sep_token.expand(batch_size, -1, -1)
        
        full_sequence = torch.cat([cls_tokens, initial_projected, sep_tokens, mutated_projected], dim=1)
        
        # 3. 위치 인코딩 추가
        full_sequence_with_pos = self.pos_encoder(full_sequence)
        
        # 4. Transformer 인코더 통과
        transformer_output = self.transformer_encoder(full_sequence_with_pos)
        
        # 5. [CLS] 토큰의 출력만 사용하여 최종 예측 수행
        cls_output = transformer_output[:, 0, :]
        
        shared_output = self.fc1_shared(cls_output)
        out1 = self.fc1_branch1(shared_output)
        out2 = self.fc1_branch2(shared_output)
        out3 = self.fc1_branch3(shared_output)
        
        return torch.cat([out1, out2, out3], dim=1)