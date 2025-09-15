'''
This is the final training script for the PrimeNet_DualStream model.
It loads pre-extracted DNABERT-2 embeddings and 4-channel metadata,
processes them through two separate streams, and trains the model.
The model saving logic includes the epoch number for the best performing model.

본 스크립트는 PrimeNet_DualStream 모델을 위한 최종 훈련 스크립트입니다.
미리 추출된 DNABERT-2 임베딩과 4채널 메타데이터를 로드하여
별도의 스트림으로 처리하고 모델을 학습시킵니다.
최고 성능 모델 저장 시 파일명에 에포크 번호가 포함됩니다.
'''

# Import required libraries
# 导入必要的库
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
from model import PrimeNet_DualStream # <--- ★★★ 중요: 4개 입력을 받는 수정된 Dual Stream 모델을 임포트해야 합니다.
import ast
from tqdm import tqdm
import os
import glob

# --------------------------------------------------------------------------------
# 듀얼 스트림 쌍(Paired) 입력을 생성하는 최종 Dataset 클래스
# --------------------------------------------------------------------------------
class DualStreamPairedDataset(Dataset):
    """
    Loads pre-computed DNABERT-2 embeddings and 4-channel metadata for the dual-stream model.
    It returns a pair of (initial_sequence, initial_meta) and (mutated_sequence, mutated_meta) for Siamese-like training.
    """
    def __init__(self, data, data_name, embedding_dir="data/dnabert2_embeddings_final", target_length=128):
        self.data = data
        self.data_name = data_name
        self.embedding_dir = embedding_dir
        self.target_length = target_length
        self.embedding_dim = 768
        self.num_meta_channels = 4

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # --- 1. DNABERT2 임베딩 로드 ---
        try:
            initial_seq_emb = np.load(os.path.join(self.embedding_dir, f"{self.data_name}_{idx}_initial.npy")).astype(np.float32)
        except (FileNotFoundError, ValueError):
            initial_seq_emb = np.zeros((self.target_length, self.embedding_dim), dtype=np.float32)

        try:
            mutated_seq_emb = np.load(os.path.join(self.embedding_dir, f"{self.data_name}_{idx}_mutated.npy")).astype(np.float32)
        except (FileNotFoundError, ValueError):
            mutated_seq_emb = np.zeros((self.target_length, self.embedding_dim), dtype=np.float32)

        # --- 2. 4채널 부가 정보 생성 ---
        initial_meta = np.zeros((self.target_length, self.num_meta_channels), dtype=np.float32)
        mutated_meta = np.zeros((self.target_length, self.num_meta_channels), dtype=np.float32)

        def process_meta_features(target_array, dnase_str, methylation_str, loc1_str, loc2_str, loc1_offset=4, loc2_offset=1):
            if isinstance(dnase_str, str):
                for i, state in enumerate(dnase_str):
                    if i < self.target_length: target_array[i, 0] = 1 if state == 'Y' else 0
            if isinstance(methylation_str, str):
                for i, state in enumerate(methylation_str):
                    if i < self.target_length: target_array[i, 1] = 1 if state == 'Y' else 0
            if isinstance(loc1_str, str):
                try:
                    loc_info = ast.literal_eval(loc1_str)
                    for i in range(loc_info[0], loc_info[1] + loc1_offset):
                        if i-1 >= 0 and i-1 < self.target_length: target_array[i-1, 2] = 1
                except (ValueError, SyntaxError, TypeError): pass
            if isinstance(loc2_str, str):
                try:
                    loc_info = ast.literal_eval(loc2_str)
                    for i in range(loc_info[0], loc_info[1] + loc2_offset):
                        if i-1 >= 0 and i-1 < self.target_length: target_array[i-1, 3] = 1
                except (ValueError, SyntaxError, TypeError): pass
        
        process_meta_features(initial_meta, row.get('initial_dnase'), row.get('initial_methylation'), 
                         row.get('protospacerlocation_only_initial'), row.get('RT_initial_location'))
        process_meta_features(mutated_meta, row.get('mutated_dnase'), row.get('mutated_methylation'),
                         row.get('PBSlocation'), row.get('RT_mutated_location'), loc1_offset=1)

        # CNN 입력을 위해 (Height, Channels) -> (Channels, Height, 1) 형태로 변환
        initial_meta_tensor = torch.from_numpy(initial_meta).permute(1, 0).unsqueeze(-1)
        mutated_meta_tensor = torch.from_numpy(mutated_meta).permute(1, 0).unsqueeze(-1)
        
        # --- 3. 최종 출력 ---
        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)
        
        return (torch.from_numpy(initial_seq_emb), initial_meta_tensor,
                torch.from_numpy(mutated_seq_emb), mutated_meta_tensor,
                target)

# Lookahead Optimizer
class Lookahead(optim.Optimizer):
    def __init__(self, base_optimizer, k=5, alpha=0.5):
        if not 0.0 <= alpha <= 1.0: raise ValueError(f'Invalid alpha: {alpha}')
        if not k >= 1: raise ValueError(f'Invalid k: {k}')
        self.optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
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

# --------------------------------------------------------------------------------
# Main 실행부
# --------------------------------------------------------------------------------
def main():
    print("--- Initializing Dual Stream Training ---")
    
    # 데이터 로딩
    print("Loading data...")
    train_data = pd.read_csv("data/merged_all_train.csv")
    val_files = ["data/merged_pridict1_mutated_val.csv", "data/merged_pridict2_HEK293_mutated_val.csv", "data/merged_pridict2_K562_mutated_val.csv"]
    val_data = pd.concat([pd.read_csv(f, low_memory=False) for f in val_files], ignore_index=True)
    
    # 데이터셋 및 데이터로더 생성
    BATCH_SIZE = 32
    NUM_WORKERS = 2
    train_dataset = DualStreamPairedDataset(train_data, data_name="train")
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=True)
    val_dataset = DualStreamPairedDataset(val_data, data_name="val")
    validation_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=True)
    print("DataLoaders are ready.")
    
    # 모델, 옵티마이저 등 설정
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = PrimeNet_DualStream().to(device)
    
    base_optimizer = optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.1)
    optimizer = Lookahead(base_optimizer, k=5, alpha=0.5)
    criterion = nn.MSELoss()

    # 학습 및 검증 루프
    epochs = 200
    best_val_loss = float('inf') 
    save_dir = "trained_model_dual_stream"
    os.makedirs(save_dir, exist_ok=True)
    last_saved_model_path = None

    print("\n--- Starting Training ---")
    for epoch in range(epochs):
        model.train()
        total_train_loss = 0
        train_pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
        
        for initial_seq, initial_meta, mutated_seq, mutated_meta, target in train_pbar:
            initial_seq, initial_meta = initial_seq.to(device), initial_meta.to(device)
            mutated_seq, mutated_meta = mutated_seq.to(device), mutated_meta.to(device)
            target = target.to(device)

            optimizer.zero_grad()
            output = model(initial_seq, initial_meta, mutated_seq, mutated_meta)
            loss = criterion(output, target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_train_loss += loss.item()
            train_pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_train_loss / len(train_loader)

        # 검증
        model.eval()
        total_val_loss = 0.0
        val_pbar = tqdm(validation_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
        with torch.no_grad():
            for initial_seq, initial_meta, mutated_seq, mutated_meta, target in val_pbar:
                initial_seq, initial_meta = initial_seq.to(device), initial_meta.to(device)
                mutated_seq, mutated_meta = mutated_seq.to(device), mutated_meta.to(device)
                target = target.to(device)
                
                output = model(initial_seq, initial_meta, mutated_seq, mutated_meta)
                loss = criterion(output, target)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(validation_loader)
        print(f"Epoch {epoch+1} Summary | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

        # ★★★ 수정된 모델 저장 로직 ★★★
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            
            # 이전에 저장된 최고 성능 모델이 있다면 삭제
            if last_saved_model_path and os.path.exists(last_saved_model_path):
                os.remove(last_saved_model_path)

            # 새로운 최고 성능 모델 저장 (에포크 번호 포함)
            save_path = os.path.join(save_dir, f"primenet_dual_stream_epoch_{epoch+1}.pth")
            torch.save(model.state_dict(), save_path)
            last_saved_model_path = save_path # 새로 저장된 모델 경로 업데이트
            print(f"---> Best model saved at Epoch {epoch+1} with Val Loss {avg_val_loss:.4f}")

    print(f"\nTraining finished. Best validation loss achieved: {best_val_loss:.4f}")
    if last_saved_model_path:
        print(f"The best model is saved at: {last_saved_model_path}")

if __name__ == "__main__":
    main()