'''
This code uses bilingual comments, with English comments followed by their Chinese counterparts. 
The meaning expressed in both languages is identical, ensuring clarity for a wider audience.
本代码采用双语注释，英文注释在前，中文注释在后。
两种语言表达的意思完全一致，以确保更广泛的读者能够理解。
'''

# Import required libraries
# 导入必要的库
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
from model import PrimeNet # <--- 중요: DNABERT 입력에 맞게 수정된 model.py를 임포트해야 합니다.
import ast
from tqdm import tqdm
import os

# --------------------------------------------------------------------------------
# DNABERT-2 임베딩을 로드하여 하이브리드 이미지를 생성하는 새로운 Dataset 클래스
# --------------------------------------------------------------------------------
class SequenceDataset(Dataset):
    """
    Loads pre-computed DNABERT-2 embeddings and combines them with other features.
    미리 계산된 DNABERT-2 임베딩을 로드하고 다른 특징들과 결합합니다.
    """
    def __init__(self, data, data_name, embedding_dir="data/dnabert2_embeddings", target_length=128, embedding_dim=768):
        self.data = data
        self.data_name = data_name  # 'train', 'val', or 'test'
        self.embedding_dir = embedding_dir
        self.target_length = target_length
        self.embedding_dim = embedding_dim

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # --- 1. 미리 계산된 DNABERT 임베딩 로드 ---
        initial_emb_path = os.path.join(self.embedding_dir, f"{self.data_name}_{idx}_initial.npy")
        mutated_emb_path = os.path.join(self.embedding_dir, f"{self.data_name}_{idx}_mutated.npy")

        try:
            initial_embedding = np.load(initial_emb_path)
            mutated_embedding = np.load(mutated_emb_path)
        except FileNotFoundError:
            # 만약 파일이 없다면 0으로 채운 임시 배열을 반환 (에러 방지)
            print(f"Warning: Embedding file not found for index {idx}. Returning zeros.")
            initial_embedding = np.zeros((self.target_length, self.embedding_dim))
            mutated_embedding = np.zeros((self.target_length, self.embedding_dim))

        # --- 2. 임베딩 길이를 target_length에 맞게 패딩/절삭 ---
        # (preprocess.py에서 이미 처리되었을 수 있지만, 안전을 위해 추가)
        def pad_or_truncate(emb, length, dim):
            if emb.shape[0] >= length:
                return emb[:length, :]
            else:
                padding = np.zeros((length - emb.shape[0], dim))
                return np.concatenate([emb, padding], axis=0)

        initial_embedding = pad_or_truncate(initial_embedding, self.target_length, self.embedding_dim)
        mutated_embedding = pad_or_truncate(mutated_embedding, self.target_length, self.embedding_dim)

        # --- 3. 다른 부가 정보(4채널)를 이미지 형태로 생성 ---
        num_other_channels = 4
        initial_other = np.zeros((self.target_length, num_other_channels))
        mutated_other = np.zeros((self.target_length, num_other_channels))

        # (부가 정보 인코딩 로직은 generate_synthetic_image에서 가져옴)
        for i, state in enumerate(row['initial_dnase']):
            if i < self.target_length: initial_other[i, 0] = 1 if state == 'Y' else 0
        for i, state in enumerate(row['initial_methylation']):
            if i < self.target_length: initial_other[i, 1] = 1 if state == 'Y' else 0
        # ... (Location 정보도 동일한 방식으로 initial_other와 mutated_other에 채워넣어야 함) ...

        # --- 4. DNABERT 임베딩과 부가 정보를 결합하여 최종 이미지 생성 ---
        image1 = np.concatenate([initial_embedding, initial_other], axis=1).reshape(self.target_length, -1, 1)
        image2 = np.concatenate([mutated_embedding, mutated_other], axis=1).reshape(self.target_length, -1, 1)
        
        # 이미지 결합 및 텐서 변환
        combined_image = np.concatenate((image1, image2), axis=2)
        combined_image = torch.tensor(combined_image, dtype=torch.float32).permute(1, 0, 2)

        # Target 값
        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)
        return combined_image, target

# --------------------------------------------------------------------------------
# 데이터 로딩 및 DataLoader 생성
# --------------------------------------------------------------------------------
print("--- Loading Training & Validation Data ---")
train_data = pd.read_csv("data/merged_all_train.csv")
val_files = ["data/merged_pridict1_mutated_val.csv", "data/merged_pridict2_HEK293_mutated_val.csv", "data/merged_pridict2_K562_mutated_val.csv"]
val_data = pd.concat([pd.read_csv(f) for f in val_files], ignore_index=True)
print(f"Training samples: {len(train_data)}, Validation samples: {len(val_data)}")

# 데이터 로더 생성
BATCH_SIZE = 32
NUM_WORKERS = 2 # 디스크 I/O가 주 작업이므로 0보다 큰 값 사용 가능
train_dataset = SequenceDataset(train_data, data_name="train")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_dataset = SequenceDataset(val_data, data_name="val")
validation_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
print("\nDataLoaders are ready for training.")

# --------------------------------------------------------------------------------
# 모델, 옵티마이저 등 설정
# --------------------------------------------------------------------------------
# ... (orthogonal_init, Lookahead 클래스 정의는 기존과 동일) ...

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PrimeNet().to(device)
model.apply(orthogonal_init)

# DNABERT와 같은 복잡한 특징을 사용하는 모델은 더 낮은 학습률이 안정적입니다.
base_optimizer = optim.Adam(model.parameters(), lr=0.0001) # 학습률 조정
optimizer = Lookahead(base_optimizer, k=5, alpha=0.666)
criterion = nn.MSELoss()

# --------------------------------------------------------------------------------
# 학습 및 검증 루프 (tqdm, 체크포인팅 포함)
# --------------------------------------------------------------------------------
epochs = 200
best_val_loss = float('inf') 
save_dir = "trained_model"
os.makedirs(save_dir, exist_ok=True)
print("\n--- Starting Training with DNABERT-2 Embeddings ---")

for epoch in range(epochs):
    model.train()
    train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    for image, target in train_progress_bar:
        image, target = image.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(image)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_progress_bar.set_postfix(loss=loss.item())

    avg_train_loss = # (running_loss 계산 로직 필요)

    model.eval()
    running_val_loss = 0.0
    val_progress_bar = tqdm(validation_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
    with torch.no_grad():
        for image, target in val_progress_bar:
            image, target = image.to(device), target.to(device)
            output = model(image)
            loss = criterion(output, target)
            running_val_loss += loss.item()
            val_progress_bar.set_postfix(loss=loss.item())
    
    avg_val_loss = running_val_loss / len(validation_loader)
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        save_path = os.path.join(save_dir, "dnabert2_model.pth")
        torch.save(model.state_dict(), save_path)
        print(f"\nEpoch {epoch + 1}: Val loss improved to {avg_val_loss:.4f}. Model saved to {save_path}")

print("\nTraining finished.")
print(f"Best validation loss achieved: {best_val_loss:.4f}")