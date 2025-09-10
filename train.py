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
from model import PrimeNet # <--- 중요: DNABERT 입력(in_channels=772)에 맞게 수정된 model.py를 임포트해야 합니다.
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
    def __init__(self, data, data_name, embedding_dir="data/dnabert2_embeddings_final", target_length=128, embedding_dim=768):
        self.data = data
        self.data_name = data_name  # 'train' 또는 'val'
        self.embedding_dir = embedding_dir
        self.target_length = target_length
        self.embedding_dim = embedding_dim
        self.num_other_features = 4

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
            # 크기 불일치 시 에러 대신 경고 및 0으로 채움 (안전장치)
            if initial_embedding.shape != (self.target_length, self.embedding_dim):
                print(f"Warning: Shape mismatch for {initial_emb_path}. Using zeros.")
                initial_embedding = np.zeros((self.target_length, self.embedding_dim))
            if mutated_embedding.shape != (self.target_length, self.embedding_dim):
                print(f"Warning: Shape mismatch for {mutated_emb_path}. Using zeros.")
                mutated_embedding = np.zeros((self.target_length, self.embedding_dim))
        except FileNotFoundError:
            print(f"Warning: Embedding file not found for index {idx} in {self.data_name}. Returning zeros.")
            initial_embedding = np.zeros((self.target_length, self.embedding_dim))
            mutated_embedding = np.zeros((self.target_length, self.embedding_dim))

        # --- 2. 임베딩 길이 통일 ---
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

        # Initial 이미지의 부가 정보
        for i, state in enumerate(str(row['initial_dnase'])):
            if i < self.target_length: initial_other[i, 0] = 1 if state == 'Y' else 0
        for i, state in enumerate(str(row['initial_methylation'])):
            if i < self.target_length: initial_other[i, 1] = 1 if state == 'Y' else 0
        
        if isinstance(row['protospacerlocation_only_initial'], str):
            try:
                loc_info = ast.literal_eval(row['protospacerlocation_only_initial'])
                for i in range(loc_info[0], loc_info[1] + 4):
                    if i-1 >= 0 and i-1 < self.target_length: initial_other[i-1, 2] = 1
            except (ValueError, SyntaxError): pass
        if isinstance(row['RT_initial_location'], str):
            try:
                loc_info = ast.literal_eval(row['RT_initial_location'])
                for i in range(loc_info[0], loc_info[1] + 1):
                    if i-1 >= 0 and i-1 < self.target_length: initial_other[i-1, 3] = 1
            except (ValueError, SyntaxError): pass

        # Mutated 이미지의 부가 정보
        for i, state in enumerate(str(row['mutated_dnase'])):
            if i < self.target_length: mutated_other[i, 0] = 1 if state == 'Y' else 0
        for i, state in enumerate(str(row['mutated_methylation'])):
            if i < self.target_length: mutated_other[i, 1] = 1 if state == 'Y' else 0

        if isinstance(row['PBSlocation'], str):
            try:
                loc_info = ast.literal_eval(row['PBSlocation'])
                for i in range(loc_info[0], loc_info[1] + 1):
                    if i-1 >= 0 and i-1 < self.target_length: mutated_other[i-1, 2] = 1
            except (ValueError, SyntaxError): pass
        if isinstance(row['RT_mutated_location'], str):
            try:
                loc_info = ast.literal_eval(row['RT_mutated_location'])
                for i in range(loc_info[0], loc_info[1] + 1):
                    if i-1 >= 0 and i-1 < self.target_length: mutated_other[i-1, 3] = 1
            except (ValueError, SyntaxError): pass

        # --- 4. 최종 이미지 생성 ---
        image1 = np.concatenate([initial_embedding, initial_other], axis=1).reshape(self.target_length, -1, 1)
        image2 = np.concatenate([mutated_embedding, mutated_other], axis=1).reshape(self.target_length, -1, 1)
        
        combined_image = np.concatenate((image1, image2), axis=2)
        combined_image = torch.tensor(combined_image, dtype=torch.float32).permute(1, 0, 2)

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

BATCH_SIZE = 32
NUM_WORKERS = 2 
train_dataset = SequenceDataset(train_data, data_name="train")
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_dataset = SequenceDataset(val_data, data_name="val")
validation_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
print("\nDataLoaders are ready for training.")

# --------------------------------------------------------------------------------
# 모델, 옵티마이저 등 설정
# --------------------------------------------------------------------------------
def orthogonal_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        torch.nn.init.orthogonal_(layer.weight)
        if layer.bias is not None:
            torch.nn.init.constant_(layer.bias, 0)

class Lookahead(optim.Optimizer):
    # ... (내용 생략 - 기존 코드와 동일) ...
    def __init__(self, base_optimizer, k=5, alpha=0.5):
        if not 0.0 <= alpha <= 1.0: raise ValueError(f'Invalid alpha: {alpha}')
        if not k >= 1: raise ValueError(f'Invalid k: {k}')
        self.optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.state = {}
        self.slow_weights = [[p.clone().detach() for p in group['params']] for group in self.param_groups]
        for w in self.slow_weights:
            for p in w: p.requires_grad = False
        self.counter = 0
    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        self.counter += 1
        if self.counter % self.k == 0:
            for group, slow_weights in zip(self.param_groups, self.slow_weights):
                for p, q in zip(group['params'], slow_weights):
                    q.data.add_(p.data - q.data, alpha=self.alpha)
                    p.data.copy_(q.data)
        return loss
    def zero_grad(self): self.optimizer.zero_grad()


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PrimeNet().to(device)
model.apply(orthogonal_init)

base_optimizer = optim.Adam(model.parameters(), lr=0.0001) # DNABERT에 맞는 낮은 학습률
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
    running_train_loss = 0.0
    train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    for image, target in train_progress_bar:
        image, target = image.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(image)
        loss = criterion(output, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        running_train_loss += loss.item()
        train_progress_bar.set_postfix(loss=loss.item())

    avg_train_loss = running_train_loss / len(train_loader)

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
    
    print(f"Epoch {epoch + 1}/{epochs} Summary | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        save_path = os.path.join(save_dir, "dnabert2_hybrid_model_highdropout.pth")
        torch.save(model.state_dict(), save_path)
        print(f"---> Validation loss improved to {avg_val_loss:.4f}. Model saved to {save_path}")

print("\nTraining finished.")
print(f"Best validation loss achieved: {best_val_loss:.4f}")