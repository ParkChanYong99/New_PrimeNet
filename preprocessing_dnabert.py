'''
DNABERT-2를 사용하여 DNA 서열의 문맥적 임베딩을 추출합니다.
추출된 '토큰' 단위 임베딩을 원본 서열의 '염기' 단위로 업샘플링하여
길이가 128로 고정된 .npy 파일을 저장하는 최종 전처리 스크립트입니다.
'''
import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModel
import numpy as np
import os
from tqdm import tqdm

def process_and_save_embeddings(df, data_name, output_dir, tokenizer, model, device, target_length=128):
    """지정된 데이터프레임의 임베딩을 업샘플링하여 추출하고 저장하는 함수"""
    print(f"\nProcessing {data_name} data with {len(df)} samples...")
    
    # 모델의 임베딩 차원 확인
    embedding_dim = model.config.hidden_size

    for idx, row in tqdm(df.iterrows(), total=len(df), desc=f"Extracting {data_name}"):
        for seq_type, dna_seq_str in [('initial', row['wide_initial_target']), ('mutated', row['wide_mutated_target'])]:
            save_path = os.path.join(output_dir, f"{data_name}_{idx}_{seq_type}.npy")
            
            if os.path.exists(save_path):
                continue
            if not isinstance(dna_seq_str, str) or len(dna_seq_str) == 0:
                continue

            with torch.no_grad():
                # --- !!! 수정된 부분: 업샘플링을 위한 로직 추가 !!! ---

                # 1. 토큰의 원본 서열 위치(offset) 정보와 함께 토큰화
                inputs = tokenizer(dna_seq_str, return_offsets_mapping=True, return_tensors='pt')
                offset_mapping = inputs.pop("offset_mapping")[0, 1:-1].cpu().numpy() # [CLS], [SEP] 제외
                inputs = {k: v.to(device) for k, v in inputs.items()}
                
                # 2. 토큰별 임베딩 추출 (튜플 출력 형식에 맞게 수정)
                outputs = model(**inputs)
                token_embeddings = outputs[0][0, 1:-1] # 튜플의 첫 요소([0])가 last_hidden_state

                # 3. 업샘플링을 위한 빈 행렬 생성 (원본 서열 길이 기준)
                upsampled_embeddings = np.zeros((len(dna_seq_str), embedding_dim))
                
                # 4. 각 토큰의 임베딩을 원본 염기 위치에 복사하여 채워넣기
                for i, (start, end) in enumerate(offset_mapping):
                    # 토큰이 차지하는 모든 염기 위치에 동일한 임베딩 벡터를 할당
                    upsampled_embeddings[start:end] = token_embeddings[i].cpu().numpy()
                
                # 5. 최종 길이에 맞게 패딩/절삭
                if upsampled_embeddings.shape[0] >= target_length:
                    final_embeddings = upsampled_embeddings[:target_length, :]
                else:
                    padding = np.zeros((target_length - upsampled_embeddings.shape[0], embedding_dim))
                    final_embeddings = np.concatenate([upsampled_embeddings, padding], axis=0)

                # 6. 최종적으로 (128, 768) 모양의 배열을 저장
                np.save(save_path, final_embeddings.astype(np.float16))

def main():
    # --- 1. 모델 및 장치 설정 ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print("Loading pre-trained DNABERT-2 model...")
    tokenizer = AutoTokenizer.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True)
    model = AutoModel.from_pretrained("zhihan1996/DNABERT-2-117M", trust_remote_code=True).to(device)
    model.eval()
    
    # --- 2. 저장할 디렉토리 생성 ---
    output_dir = "data/dnabert2_embeddings_final"
    os.makedirs(output_dir, exist_ok=True)
    print(f"Embeddings will be saved to: {output_dir}")

    # --- 3. 데이터 처리 ---
    # a) Train 데이터 처리
    train_df = pd.read_csv("data/merged_all_train.csv")
    process_and_save_embeddings(train_df, "train", output_dir, tokenizer, model, device)

    # b) Validation 데이터 처리 (파일들을 먼저 합친 후 처리)
    val_files = [
        "data/merged_pridict1_mutated_val.csv",
        "data/merged_pridict2_HEK293_mutated_val.csv",
        "data/merged_pridict2_K562_mutated_val.csv"
    ]
    combined_val_df = pd.concat([pd.read_csv(f, low_memory=False) for f in val_files], ignore_index=True)
    process_and_save_embeddings(combined_val_df, "val", output_dir, tokenizer, model, device)
    
    # c) Test 데이터 처리 (파일들을 먼저 합친 후 처리)
    test_files = [
        "data/merged_pridict1_mutated_test.csv",
        "data/merged_pridict2_HEK293_mutated_test.csv",
        "data/merged_pridict2_K562_mutated_test.csv"
    ]
    combined_test_df = pd.concat([pd.read_csv(f, low_memory=False) for f in test_files], ignore_index=True)
    process_and_save_embeddings(combined_test_df, "test", output_dir, tokenizer, model, device)

    print("\nAll preprocessing finished.")

if __name__ == "__main__":
    main()