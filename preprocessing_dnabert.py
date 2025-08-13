'''
DNABERT-2를 사용하여 train, validation, test 데이터셋의 모든 DNA 서열에 대한
문맥적 임베딩(contextual embedding)을 추출하고,
각 샘플별로 .npy 파일로 저장하는 전처리 스크립트입니다.
(val, test 파일은 먼저 하나로 합친 후 처리합니다.)
'''

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os
from tqdm import tqdm

def process_and_save_embeddings(df, data_name, output_dir, tokenizer, model, device):
    """지정된 데이터프레임의 임베딩을 추출하고 저장하는 함수"""
    print(f"\nProcessing {data_name} data with {len(df)} samples...")
    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {data_name}"):
        dna_seqs_to_process = {
            'initial': row['wide_initial_target'],
            'mutated': row['wide_mutated_target']
        }
        for seq_type, dna_seq in dna_seqs_to_process.items():
            save_path = os.path.join(output_dir, f"{data_name}_{idx}_{seq_type}.npy")
            if os.path.exists(save_path):
                continue
            if not isinstance(dna_seq, str) or len(dna_seq) == 0:
                print(f"Warning: Invalid DNA sequence at {data_name}, index {idx}, type {seq_type}. Skipping.")
                continue
            with torch.no_grad():
                inputs = tokenizer(dna_seq, return_tensors='pt')["input_ids"].to(device)
                # 모델의 출력을 먼저 받습니다. (이것은 튜플일 것입니다)
                outputs = model(inputs)               
                # 튜플의 첫 번째 요소가 last_hidden_state입니다.
                last_hidden_state = outputs[0]
                contextual_embeddings = last_hidden_state[0, 1:-1, :]
                np.save(save_path, contextual_embeddings.cpu().numpy())

def main():
    # --- 1. 모델 및 장치 설정 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading pre-trained DNABERT-2 model...")
    tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True).to(device)
    model.eval()
    
    # --- 2. 저장할 디렉토리 생성 ---
    output_dir = "data/dnabert2_embeddings"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Embeddings will be saved to: {output_dir}")

    # --- 3. 데이터 처리 ---
    # a) Train 데이터 처리 (하나의 파일이므로 바로 처리)
    train_df = pd.read_csv("data/merged_all_train.csv")
    process_and_save_embeddings(train_df, "train", output_dir, tokenizer, model, device)

    # b) Validation 데이터 처리 (파일들을 먼저 합친 후 처리)
    val_files = [
        "data/merged_pridict1_mutated_val.csv",
        "data/merged_pridict2_HEK293_mutated_val.csv",
        "data/merged_pridict2_K562_mutated_val.csv"
    ]
    combined_val_df = pd.concat([pd.read_csv(f) for f in val_files], ignore_index=True)
    process_and_save_embeddings(combined_val_df, "val", output_dir, tokenizer, model, device)
    
    # c) Test 데이터 처리 (파일들을 먼저 합친 후 처리)
    test_files = [
        "data/merged_pridict1_mutated_test.csv",
        "data/merged_pridict2_HEK293_mutated_test.csv",
        "data/merged_pridict2_K562_mutated_test.csv"
    ]
    combined_test_df = pd.concat([pd.read_csv(f) for f in test_files], ignore_index=True)
    process_and_save_embeddings(combined_test_df, "test", output_dir, tokenizer, model, device)

    print("\nAll preprocessing finished.")

if __name__ == "__main__":
    main()