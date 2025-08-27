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
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from model import PrimeNet # <--- 중요: DNABERT 입력(in_channels=772)에 맞게 수정된 model.py를 임포트해야 합니다.
import ast
from tqdm import tqdm
import os

# --------------------------------------------------------------------------------
# DNABERT-2 임베딩을 로드하여 하이브리드 이미지를 생성하는 Dataset 클래스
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
        self.num_other_features = 4

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
       # --- 1. 미리 계산된 DNABERT 임베딩 로드 및 길이 통일 ---
        def load_and_pad_embedding(emb_type):
            emb_path = os.path.join(self.embedding_dir, f"{self.data_name}_{idx}_{emb_type}.npy")
            try:
                emb = np.load(emb_path)
            except FileNotFoundError:
                print(f"Warning: Embedding file not found for index {idx} in {self.data_name}, type {emb_type}. Returning zeros.")
                return np.zeros((self.target_length, self.embedding_dim))
            
            if emb.shape[0] >= self.target_length:
                return emb[:self.target_length, :]
            else:
                padding = np.zeros((self.target_length - emb.shape[0], self.embedding_dim))
                return np.concatenate([emb, padding], axis=0)

        initial_embedding = load_and_pad_embedding('initial')
        mutated_embedding = load_and_pad_embedding('mutated')

        # --- 2. 다른 부가 정보(4채널) 텐서 생성 ---
        def get_other_features(row, type_prefix):
            other = np.zeros((self.target_length, self.num_other_features), dtype=np.float32)
            # (부가 정보 인코딩 로직)
            return other

        initial_other = get_other_features(row, 'initial')
        mutated_other = get_other_features(row, 'mutated')

        # --- 3. 최종 특징 텐서 생성 (DNABERT 임베딩 + 부가 정보) ---
        initial_features = np.concatenate([initial_embedding, initial_other], axis=1)
        mutated_features = np.concatenate([mutated_embedding, mutated_other], axis=1)
        
        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)

        return {
            'initial_features': torch.tensor(initial_features, dtype=torch.float),
            'mutated_features': torch.tensor(mutated_features, dtype=torch.float),
            'target': target
        }

# --------------------------------------------------------------------------------
# Load combined test data and create DataLoader.
# --------------------------------------------------------------------------------
print("--- Loading Combined Test Data ---")
test_files = [
    "data/merged_pridict1_mutated_test.csv",
    "data/merged_pridict2_HEK293_mutated_test.csv",
    "data/merged_pridict2_K562_mutated_test.csv"
]
test_df_list = [pd.read_csv(f) for f in test_files]
test_data = pd.concat(test_df_list, ignore_index=True)
print(f"Total test data samples: {len(test_data)}")

test_dataset = SequenceDataset(test_data, data_name="test")
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

# --------------------------------------------------------------------------------
# Set device, initialize model, and load the NEWLY TRAINED DNABERT-2 model weights.
# --------------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = PrimeNet().to(device)

model_path = "trained_model/transformer_with_dnabert2_model.pth" 
print(f"Loading trained model weights from: {model_path}")
state_dict = torch.load(model_path, map_location=device)

if list(state_dict.keys())[0].startswith('module.'):
    state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
model.load_state_dict(state_dict)

# --------------------------------------------------------------------------------
# Define evaluation metrics function.
# --------------------------------------------------------------------------------
def evaluate_metrics(true_labels, pred_labels):
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    metrics = {}
    labels = ["Validly_Edited", "Unedited", "Erroneously_Edited"]
    for i, label in enumerate(labels):
        # 배열에 nan이나 inf가 있는지 확인하는 안전장치 추가
        if np.any(np.isnan(true_labels[:, i])) or np.any(np.isnan(pred_labels[:, i])) or \
           np.any(np.isinf(true_labels[:, i])) or np.any(np.isinf(pred_labels[:, i])):
            pearson_corr, spearman_corr = np.nan, np.nan
        else:
            pearson_corr, _ = pearsonr(true_labels[:, i], pred_labels[:, i])
            spearman_corr, _ = spearmanr(true_labels[:, i], pred_labels[:, i])
        metrics[label] = {'Pearson': pearson_corr, 'Spearman': spearman_corr}
    return metrics

# --------------------------------------------------------------------------------
# Model evaluation on test data.
# --------------------------------------------------------------------------------
model.eval()
true_labels, pred_labels = [], []
test_loss = 0.0
criterion = nn.MSELoss()

with torch.no_grad():
    for batch in tqdm(test_loader, desc="Testing with Transformer + DNABERT-2 model"):
        # 딕셔너리에서 각 텐서를 꺼내 GPU로 이동
        initial_features = batch['initial_features'].to(device)
        mutated_features = batch['mutated_features'].to(device)
        target = batch['target'].to(device)
        
        # 모델에 키워드 인자로 데이터 전달
        output = model(
            initial_features=initial_features,
            mutated_features=mutated_features
        ).squeeze()

        loss = criterion(output, target)
        test_loss += loss.item()
        true_labels.extend(target.cpu().numpy())
        pred_labels.extend(output.cpu().numpy())

avg_test_loss = test_loss / len(test_loader)
test_metrics = evaluate_metrics(true_labels, pred_labels)

print(f"\n--- Final Test Results (Transformer + DNABERT-2 Model) ---")
print(f"Test Loss: {avg_test_loss:.4f}")
for key, metric in test_metrics.items():
    print(f"{key} - Pearson: {metric['Pearson']:.4f}, Spearman: {metric['Spearman']:.4f}")
