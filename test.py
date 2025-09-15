'''
This is the final testing script for the PrimeNet_DualStream model.
It loads pre-computed DNABERT-2 embeddings and 4-channel metadata,
processes them through the trained dual-stream model, and evaluates performance.

본 스크립트는 PrimeNet_DualStream 모델을 위한 최종 테스트 스크립트입니다.
미리 추출된 DNABERT-2 임베딩과 4채널 메타데이터를 로드하여
훈련된 듀얼 스트림 모델로 처리하고 성능을 평가합니다.
'''

# Import required libraries
# 导入必要的库
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from scipy.stats import spearmanr, pearsonr
from model import PrimeNet_DualStream # <--- ★★★ 중요: 듀얼 스트림 모델을 임포트합니다.
import ast
from tqdm import tqdm
import os

# --------------------------------------------------------------------------------
# 듀얼 스트림 입력을 생성하는 최종 Dataset 클래스
# (train.py와 동일한 Dataset 클래스를 사용합니다)
# --------------------------------------------------------------------------------
class DualStreamPairedDataset(Dataset):
    """
    Loads pre-computed DNABERT-2 embeddings and 4-channel metadata for the dual-stream model.
    It returns a pair of (initial_sequence, initial_meta) and (mutated_sequence, mutated_meta) for Siamese-like evaluation.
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

# --------------------------------------------------------------------------------
# 평가 지표 계산 함수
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
# Main 실행부
# --------------------------------------------------------------------------------
def main():
    # 데이터 로딩
    print("--- Loading Combined Test Data ---")
    test_files = [
        "data/merged_pridict1_mutated_test.csv",
        "data/merged_pridict2_HEK293_mutated_test.csv",
        "data/merged_pridict2_K562_mutated_test.csv"
    ]
    test_df_list = [pd.read_csv(f, low_memory=False) for f in test_files]
    test_data = pd.concat(test_df_list, ignore_index=True)
    print(f"Total test data samples: {len(test_data)}")

    # 데이터셋 및 데이터로더 생성
    test_dataset = DualStreamPairedDataset(test_data, data_name="test")
    test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=2, pin_memory=True)

    # 장치 설정, 모델 초기화 및 학습된 가중치 로드
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = PrimeNet_DualStream().to(device)

    # ★★★ 중요: 훈련된 듀얼 스트림 모델의 경로를 정확히 지정해야 합니다 ★★★
    # train.py에서 저장한 가장 좋은 성능의 모델 파일 경로를 여기에 입력하세요.
    # 예: "trained_model_dual_stream/primenet_dual_stream_epoch_15.pth"
    model_path = "trained_model_dual_stream/primenet_dual_stream_epoch_4.pth" # <--- 경로를 확인하고 수정하세요
    print(f"Loading trained model weights from: {model_path}")

    try:
        state_dict = torch.load(model_path, map_location=device)
        if list(state_dict.keys())[0].startswith('module.'):
            state_dict = {k[len('module.'):]: v for k, v in state_dict.items()}
        model.load_state_dict(state_dict)
    except FileNotFoundError:
        print(f"Error: Model file not found at {model_path}. Please check the path.")
        return # 모델 파일이 없으면 테스트를 중단합니다.

    # 모델 평가
    model.eval()
    true_labels, pred_labels = [], []
    total_test_loss = 0.0
    criterion = nn.MSELoss()

    with torch.no_grad():
        test_pbar = tqdm(test_loader, desc="Testing with Dual-Stream model")
        # ★★★ 수정된 테스트 루프 ★★★
        for initial_seq, initial_meta, mutated_seq, mutated_meta, target in test_pbar:
            initial_seq, initial_meta = initial_seq.to(device), initial_meta.to(device)
            mutated_seq, mutated_meta = mutated_seq.to(device), mutated_meta.to(device)
            target = target.to(device)

            # 모델에 4개의 인자를 전달
            output = model(initial_seq, initial_meta, mutated_seq, mutated_meta)
            
            loss = criterion(output, target)
            total_test_loss += loss.item()
            true_labels.extend(target.cpu().numpy())
            pred_labels.extend(output.cpu().numpy())

    # 결과 계산 및 출력
    avg_test_loss = total_test_loss / len(test_loader)
    test_metrics = evaluate_metrics(true_labels, pred_labels)

    print(f"\n--- Final Test Results (PrimeNet_DualStream Model) ---")
    print(f"Test Loss: {avg_test_loss:.4f}")
    for key, metric in test_metrics.items():
        print(f"{key} - Pearson: {metric['Pearson']:.4f}, Spearman: {metric['Spearman']:.4f}")

if __name__ == "__main__":
    main()