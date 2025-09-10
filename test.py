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
    def __init__(self, data, data_name, embedding_dir="data/dnabert2_embeddings_final", target_length=128, embedding_dim=768):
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

        # --- !!! 완성된 부가 정보 인코딩 로직 !!! ---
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

model_path = "trained_model/dnabert2_hybrid_model_highdropout.pth" 
print(f"Loading trained model weights from: {model_path}")
state_dict = torch.load(model_path, map_location=device)

if list(state_dict.keys())[0].startswith('module.'):
    state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
model.load_state_dict(state_dict)

# --------------------------------------------------------------------------------
# --- !!! 수정된 부분: evaluate_metrics 함수 정의 추가 !!! ---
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
    for image, target in tqdm(test_loader, desc="Testing with DNABERT-2 model"):
        image, target = image.to(device), target.to(device)
        output = model(image).squeeze()
        loss = criterion(output, target)
        test_loss += loss.item()
        true_labels.extend(target.cpu().numpy())
        pred_labels.extend(output.cpu().numpy())

avg_test_loss = test_loss / len(test_loader)
test_metrics = evaluate_metrics(true_labels, pred_labels)

print(f"\n--- Final Test Results (DNABERT-2 Model) ---")
print(f"Test Loss: {avg_test_loss:.4f}")
for key, metric in test_metrics.items():
    print(f"{key} - Pearson: {metric['Pearson']:.4f}, Spearman: {metric['Spearman']:.4f}")