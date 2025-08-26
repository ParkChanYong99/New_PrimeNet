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
from model import TransformerPrimeNet # <--- 중요: 새로운 Transformer 모델을 임포트합니다.
import ast
from tqdm import tqdm
import os

# --------------------------------------------------------------------------------
# Transformer 모델 입력을 위한 Dataset 클래스 (train.py와 동일)
# --------------------------------------------------------------------------------
class SequenceDataset(Dataset):
    """
    Prepares data for the TransformerPrimeNet model.
    TransformerPrimeNet 모델을 위한 데이터를 준비합니다.
    """
    def __init__(self, data, target_length=128):
        self.data = data
        self.target_length = target_length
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

test_dataset = SequenceDataset(test_data)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2)

# --------------------------------------------------------------------------------
# Set device, initialize model, and load the NEWLY TRAINED Transformer model weights.
# --------------------------------------------------------------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = TransformerPrimeNet().to(device) # <--- 새로운 Transformer 모델 클래스 사용

# --- !!! 가장 중요한 수정 부분 !!! ---
# train.py에서 학습하고 저장한 새로운 Transformer 모델의 경로를 지정합니다.
model_path = "trained_model/transformer_model.pth" 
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
    # tqdm을 추가하여 테스트 진행 상황을 시각적으로 확인
    for batch in tqdm(test_loader, desc="Testing with Transformer model"):
        # 딕셔너리에서 각 텐서를 꺼내 GPU로 이동
        initial_dna = batch['initial_dna'].to(device)
        initial_other = batch['initial_other'].to(device)
        mutated_dna = batch['mutated_dna'].to(device)
        mutated_other = batch['mutated_other'].to(device)
        target = batch['target'].to(device)
        
        # 모델에 키워드 인자로 데이터 전달
        output = model(
            initial_dna=initial_dna, initial_other=initial_other,
            mutated_dna=mutated_dna, mutated_other=mutated_other
        ).squeeze()

        loss = criterion(output, target)
        test_loss += loss.item()
        true_labels.extend(target.cpu().numpy())
        pred_labels.extend(output.cpu().numpy())

avg_test_loss = test_loss / len(test_loader)
test_metrics = evaluate_metrics(true_labels, pred_labels)

print(f"\n--- Final Test Results (Transformer Model) ---")
print(f"Test Loss: {avg_test_loss:.4f}")
for key, metric in test_metrics.items():
    print(f"{key} - Pearson: {metric['Pearson']:.4f}, Spearman: {metric['Spearman']:.4f}")