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
from model import TransformerPrimeNet # <--- 중요: 새로운 Transformer 모델을 임포트합니다.
import ast
from tqdm import tqdm
import os

# --------------------------------------------------------------------------------
# Transformer 모델 입력을 위한 새로운 Dataset 클래스
# --------------------------------------------------------------------------------
class SequenceDataset(Dataset):
    """
    Prepares data for the TransformerPrimeNet model.
    - Converts DNA sequences to integer tensors.
    - Encodes other features into a separate tensor.
    TransformerPrimeNet 모델을 위한 데이터를 준비합니다.
    - DNA 서열을 정수 텐서로 변환합니다.
    - 다른 부가 정보들을 별도의 텐서로 인코딩합니다.
    """
    def __init__(self, data, target_length=128):
        self.data = data
        self.target_length = target_length
        # DNA 염기를 정수로 변환하는 사전 (0은 패딩(padding)용)
        self.dna_map = {'N': 0, 'A': 1, 'C': 2, 'G': 3, 'T': 4}

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]

        # --- 1. DNA 서열을 정수(integer) 시퀀스로 변환 ---
        def dna_to_tensor(seq_str):
            seq = [self.dna_map.get(base, 0) for base in str(seq_str)]
            seq += [0] * (self.target_length - len(seq))
            return torch.tensor(seq[:self.target_length], dtype=torch.long)
        
        initial_dna = dna_to_tensor(row['wide_initial_target'])
        mutated_dna = dna_to_tensor(row['wide_mutated_target'])

        # --- 2. 부가 정보(4채널)를 텐서로 변환 ---
        def other_features_to_tensor(row, type_prefix):
            other = np.zeros((self.target_length, 4), dtype=np.float32)
            
            # 컬럼 이름에 맞게 부가 정보 인코딩
            if type_prefix == 'initial':
                for i, state in enumerate(str(row['initial_dnase'])):
                    if i < self.target_length: other[i, 0] = 1 if state == 'Y' else 0
                for i, state in enumerate(str(row['initial_methylation'])):
                    if i < self.target_length: other[i, 1] = 1 if state == 'Y' else 0
                if isinstance(row['protospacerlocation_only_initial'], str):
                    try:
                        loc = ast.literal_eval(row['protospacerlocation_only_initial'])
                        for i in range(loc[0], loc[1] + 4):
                            if i-1 >= 0 and i-1 < self.target_length: other[i-1, 2] = 1
                    except (ValueError, SyntaxError): pass
                if isinstance(row['RT_initial_location'], str):
                    try:
                        loc = ast.literal_eval(row['RT_initial_location'])
                        for i in range(loc[0], loc[1] + 1):
                            if i-1 >= 0 and i-1 < self.target_length: other[i-1, 3] = 1
                    except (ValueError, SyntaxError): pass
            else: # mutated
                for i, state in enumerate(str(row['mutated_dnase'])):
                    if i < self.target_length: other[i, 0] = 1 if state == 'Y' else 0
                for i, state in enumerate(str(row['mutated_methylation'])):
                    if i < self.target_length: other[i, 1] = 1 if state == 'Y' else 0
                if isinstance(row['PBSlocation'], str):
                    try:
                        loc = ast.literal_eval(row['PBSlocation'])
                        for i in range(loc[0], loc[1] + 1):
                            if i-1 >= 0 and i-1 < self.target_length: other[i-1, 2] = 1
                    except (ValueError, SyntaxError): pass
                if isinstance(row['RT_mutated_location'], str):
                    try:
                        loc = ast.literal_eval(row['RT_mutated_location'])
                        for i in range(loc[0], loc[1] + 1):
                            if i-1 >= 0 and i-1 < self.target_length: other[i-1, 3] = 1
                    except (ValueError, SyntaxError): pass
            
            return torch.tensor(other, dtype=torch.float)

        initial_other = other_features_to_tensor(row, 'initial')
        mutated_other = other_features_to_tensor(row, 'mutated')

        # --- 3. Target 값 ---
        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)

        return {
            'initial_dna': initial_dna, 'initial_other': initial_other,
            'mutated_dna': mutated_dna, 'mutated_other': mutated_other,
            'target': target
        }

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
train_dataset = SequenceDataset(train_data)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS)
val_dataset = SequenceDataset(val_data)
validation_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS)
print("\nDataLoaders are ready for training.")

# --------------------------------------------------------------------------------
# 모델, 옵티마이저 등 설정
# --------------------------------------------------------------------------------
def orthogonal_init(layer):
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        torch.nn.init.orthogonal_(layer.weight)
        if layer.bias is not None: torch.nn.init.constant_(layer.bias, 0)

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
        super().__init__(self.param_groups, {})
    def step(self, closure=None):
        loss = self.optimizer.step(closure)
        if not hasattr(self, 'counter'):
            self.counter = 0
            self.slow_weights = [[p.clone().detach() for p in group['params']] for group in self.param_groups]
            for w in self.slow_weights:
                for p in w: p.requires_grad = False
        self.counter += 1
        if self.counter % self.k == 0:
            for group, slow_weights in zip(self.param_groups, self.slow_weights):
                for p, q in zip(group['params'], slow_weights):
                    q.data.add_(p.data - q.data, alpha=self.alpha)
                    p.data.copy_(q.data)
        return loss
    def zero_grad(self): self.optimizer.zero_grad()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# --- 모델 생성 부분을 새로운 Transformer 모델로 변경 ---
model = TransformerPrimeNet().to(device)
model.apply(orthogonal_init)

# Transformer 모델에 맞는 낮은 학습률로 시작
base_optimizer = optim.Adam(model.parameters(), lr=0.0001) # 0.0001
optimizer = Lookahead(base_optimizer, k=5, alpha=0.5)
criterion = nn.MSELoss()

# --------------------------------------------------------------------------------
# 학습 및 검증 루프 (새로운 모델 입력 방식에 맞게 수정)
# --------------------------------------------------------------------------------
epochs = 200
best_val_loss = float('inf') 
save_dir = "trained_model"
os.makedirs(save_dir, exist_ok=True)
print("\n--- Starting Training for TransformerPrimeNet ---")

for epoch in range(epochs):
    model.train()
    running_train_loss = 0.0
    train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    for batch in train_progress_bar:
        # 딕셔너리에서 각 텐서를 꺼내 GPU로 이동
        initial_dna = batch['initial_dna'].to(device)
        initial_other = batch['initial_other'].to(device)
        mutated_dna = batch['mutated_dna'].to(device)
        mutated_other = batch['mutated_other'].to(device)
        target = batch['target'].to(device)
        
        optimizer.zero_grad()
        # 모델에 키워드 인자로 데이터 전달
        output = model(
            initial_dna=initial_dna, initial_other=initial_other,
            mutated_dna=mutated_dna, mutated_other=mutated_other
        )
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
        for batch in val_progress_bar:
            initial_dna = batch['initial_dna'].to(device)
            initial_other = batch['initial_other'].to(device)
            mutated_dna = batch['mutated_dna'].to(device)
            mutated_other = batch['mutated_other'].to(device)
            target = batch['target'].to(device)
            
            output = model(
                initial_dna=initial_dna, initial_other=initial_other,
                mutated_dna=mutated_dna, mutated_other=mutated_other
            )
            loss = criterion(output, target)
            running_val_loss += loss.item()
            val_progress_bar.set_postfix(loss=loss.item())
            
    avg_val_loss = running_val_loss / len(validation_loader)
    
    print(f"Epoch {epoch + 1}/{epochs} Summary | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")
    
    if avg_val_loss < best_val_loss:
        best_val_loss = avg_val_loss
        save_path = os.path.join(save_dir, "transformer_model.pth")
        torch.save(model.state_dict(), save_path)
        print(f"---> Validation loss improved to {avg_val_loss:.4f}. Model saved to {save_path}")

print("\nTraining finished.")
print(f"Best validation loss achieved: {best_val_loss:.4f}")