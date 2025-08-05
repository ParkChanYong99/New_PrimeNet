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
from model import PrimeNet
import ast
from gensim.models import KeyedVectors
from tqdm import tqdm

# Define function to generate 8-channel synthetic image
# 定义生成8通道伪图像的函数
def generate_synthetic_image(dna_seq, dnase_seq, methylation_seq, protospacerlocation=None, RT_initial_location=None, PBSlocation=None, RT_mutated_location=None, target_length=128):
    """
    Generate 8-channel synthetic image for deep learning model input
    生成8通道伪图像，用于深度学习模型输入
    
    Args/参数:
        dna_seq: DNA sequence (A/G/T/C) / DNA序列 (A/G/T/C)
        dnase_seq: DNase accessibility states (Y/N) / DNase可及性状态 (Y/N)
        methylation_seq: Methylation states (Y/N) / 甲基化状态 (Y/N)
        protospacerlocation: Protospacer location range / Protospacer位置范围
        RT_initial_location: Reverse transcriptase initial location range / 逆转录酶初始位置范围
        PBSlocation: PBS location range / PBS位置范围
        RT_mutated_location: Reverse transcriptase mutated location range / 逆转录酶突变位置范围
        target_length: Target sequence length (default 128) / 目标序列长度 (默认128)
    """
    synthetic_image = np.zeros((target_length, 8, 1))  # 8 channels for different features/8个通道表示不同特征

    # Encode DNA sequence (Channels 0-3)
    # 编码DNA序列（通道0-3）
    for i, base in enumerate(dna_seq):
        if base == 'A':
            synthetic_image[i, 0, 0] = 1
        elif base == 'G':
            synthetic_image[i, 1, 0] = 1
        elif base == 'T':
            synthetic_image[i, 2, 0] = 1
        elif base == 'C':
            synthetic_image[i, 3, 0] = 1

    # Encode DNase accessibility (Channel 4)
    # 编码DNase可及性（通道4）
    for i, state in enumerate(dnase_seq):
        synthetic_image[i, 4, 0] = 1 if state == 'Y' else 0

    # Encode methylation status (Channel 5)
    # 编码甲基化状态（通道5）
    for i, state in enumerate(methylation_seq):
        synthetic_image[i, 5, 0] = 1 if state == 'Y' else 0

    # Encode location ranges (Channels 6-7)
    # 编码位置区间信息（通道6-7）
    if protospacerlocation:
        protospacerlocation = ast.literal_eval(protospacerlocation)
        for i in range(protospacerlocation[0], protospacerlocation[1] + 1):
            if i < target_length:
                synthetic_image[i-1, 6, 0] = 1
        for i in range(protospacerlocation[1]+1, protospacerlocation[1] + 4):
            if i < target_length:
                synthetic_image[i-1, 6, 0] = 1
    
    if RT_initial_location:
        RT_initial_location = ast.literal_eval(RT_initial_location)
        for i in range(RT_initial_location[0], RT_initial_location[1] + 1):
            if i < target_length:
                synthetic_image[i-1, 7, 0] = 1

    if PBSlocation:
        PBSlocation = ast.literal_eval(PBSlocation)
        for i in range(PBSlocation[0], PBSlocation[1] + 1):
            if i < target_length:
                synthetic_image[i-1, 6, 0] = 1

    if RT_mutated_location:
        RT_mutated_location = ast.literal_eval(RT_mutated_location)
        for i in range(RT_mutated_location[0], RT_mutated_location[1] + 1):
            if i < target_length:
                synthetic_image[i-1, 7, 0] = 1
                
    return synthetic_image

# DNA 염기를 pretrained model 사용하여 임베딩하는 코드
def generate_hybrid_image_from_pretrained(dna_seq, other_features_dict, kmer_model, k, embedding_dim, target_length=128):
    """
    사전 학습된 k-mer 벡터와 다른 바이너리 특징을 결합하여 하이브리드 이미지를 생성합니다.
    """
    # 부가 정보 채널 수 (DNase, Methylation, Location1, Location2)
    num_other_channels = 4
    total_channels = embedding_dim + num_other_channels
    
    # 최종 이미지를 담을 빈 행렬 생성
    output_image = np.zeros((target_length, total_channels, 1))

    # --- 1. DNA 서열을 임베딩 벡터로 변환 (채널 0 ~ embedding_dim-1) ---
    for i in range(target_length):
        # 시퀀스 길이를 벗어나거나 k-mer를 만들 수 없는 경우 스킵
        if i > len(dna_seq) - k:
            continue
        
        kmer = dna_seq[i:i+k].upper() # k-mer 추출
        
        # 모델의 어휘집(vocabulary)에 k-mer가 있는지 확인
        if kmer_model is not None and kmer in kmer_model:
            vector = kmer_model[kmer] # 벡터 조회
            # 조회된 벡터를 이미지의 해당 위치, 앞부분 채널에 채워넣음
            output_image[i, :embedding_dim, 0] = vector

    # --- 2. 다른 부가 정보들을 나머지 채널에 추가 ---
    # DNase (첫 번째 부가 정보 채널)
    for i, state in enumerate(other_features_dict['dnase']):
        if i < target_length:
            output_image[i, embedding_dim, 0] = 1 if state == 'Y' else 0
            
    # Methylation (두 번째 부가 정보 채널)
    for i, state in enumerate(other_features_dict['methylation']):
        if i < target_length:
            output_image[i, embedding_dim + 1, 0] = 1 if state == 'Y' else 0

    # Location 1 (세 번째 부가 정보 채널)
    if other_features_dict['loc1']:
        loc_info = ast.literal_eval(other_features_dict['loc1'])
        start, end = loc_info[0], loc_info[1]
        for i in range(start, end + 1):
             if i-1 < target_length: output_image[i-1, embedding_dim + 2, 0] = 1

    # Location 2 (네 번째 부가 정보 채널)
    if other_features_dict['loc2']:
        loc_info = ast.literal_eval(other_features_dict['loc2'])
        start, end = loc_info[0], loc_info[1]
        for i in range(start, end + 1):
             if i-1 < target_length: output_image[i-1, embedding_dim + 3, 0] = 1

    return output_image

# --- 사전 학습된 k-mer 모델 로드 ---
# 이 부분은 스크립트 실행 시 단 한 번만 실행됩니다.
print("Loading pre-trained dna2vec model...")
try:
    # KeyedVectors.load_word2vec_format은 .vec 또는 .bin 형식의 모델을 로드합니다.
    # 다운로드한 파일 경로를 정확하게 지정해주세요.
    pretrained_kmer_path = "/home/bioyong/PrimeNet/dna2vec-20161219-0153-k3to8-100d-10c-29320Mbp-sliding-Xat.w2v" 
    kmer_model = KeyedVectors.load_word2vec_format(pretrained_kmer_path, binary=False)
    EMBEDDING_DIM = kmer_model.vector_size
    KMER_K = 3 # 이 모델은 3-mer 모델입니다.
    print(f"Model loaded successfully. Vector size: {EMBEDDING_DIM}, K-mer size: {KMER_K}")
except FileNotFoundError:
    print(f"Error: Pre-trained model not found at {pretrained_kmer_path}")
    print("Please download the model and place it in the correct directory.")
    kmer_model = None
    EMBEDDING_DIM = 100 # 임시 값
    KMER_K = 3
# SequenceDataset 클래스를 아래 코드로 교체합니다.
class SequenceDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Initial 이미지 생성
        initial_other_features = {
            'dnase': row['initial_dnase'], 'methylation': row['initial_methylation'],
            'loc1': row['protospacerlocation_only_initial'], 'loc2': row['RT_initial_location']
        }
        image1 = generate_hybrid_image_from_pretrained(
            row['wide_initial_target'], initial_other_features, kmer_model, KMER_K, EMBEDDING_DIM
        )
        
        # Mutated 이미지 생성
        mutated_other_features = {
            'dnase': row['mutated_dnase'], 'methylation': row['mutated_methylation'],
            'loc1': row['PBSlocation'], 'loc2': row['RT_mutated_location']
        }
        image2 = generate_hybrid_image_from_pretrained(
            row['wide_mutated_target'], mutated_other_features, kmer_model, KMER_K, EMBEDDING_DIM
        )

        # 이미지 결합 및 텐서 변환
        combined_image = np.concatenate((image1, image2), axis=2) # Shape: (128, 104, 2)
        combined_image = torch.tensor(combined_image, dtype=torch.float32).permute(1, 0, 2) # Shape: (104, 128, 2)

        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)
        return combined_image, target
'''
# Custom Dataset class for sequence data
# 自定义序列数据集类
class SequenceDataset(Dataset):
    """
    Custom dataset for loading and processing sequence data
    自定义数据集类，用于加载和处理序列数据
    """
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        
        # Generate synthetic images for initial and mutated sequences
        # 生成初始和突变序列的合成图像
        image1 = generate_synthetic_image(
            dna_seq=row['wide_initial_target'],
            dnase_seq=row['initial_dnase'],
            methylation_seq=row['initial_methylation'],
            protospacerlocation=row['protospacerlocation_only_initial'],
            RT_initial_location=row['RT_initial_location']
        )
        image2 = generate_synthetic_image(
            dna_seq=row['wide_mutated_target'],
            dnase_seq=row['mutated_dnase'],
            methylation_seq=row['mutated_methylation'],
            PBSlocation=row['PBSlocation'],
            RT_mutated_location=row['RT_mutated_location']
        )

        # Combine images and convert to tensor
        # 合并图像并转换为张量
        combined_image = np.concatenate((image1, image2), axis=2)
        combined_image = torch.tensor(combined_image, dtype=torch.float32).permute(1, 0, 2)

        # Target values (three editing metrics)
        # 目标值（三个编辑指标）
        target = torch.tensor([row['Validly_Edited'], row['Unedited'], row['Erroneously_Edited']], dtype=torch.float32)
        return combined_image, target
'''

# Load datasets
# 加载数据集
train_data = pd.read_csv("data/merged_all_train.csv")

# Create data loaders
# 创建数据加载器
train_dataset = SequenceDataset(train_data)

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=2)

# Load and combine validation datasets
val_files = [
    "data/merged_pridict1_mutated_val.csv",
    "data/merged_pridict2_HEK293_mutated_val.csv",
    "data/merged_pridict2_K562_mutated_val.csv"
]
val_df_list = [pd.read_csv(file) for file in val_files]
val_data = pd.concat(val_df_list, ignore_index=True)
val_dataset = SequenceDataset(val_data)
validation_loader = DataLoader(val_dataset, batch_size=32, shuffle=False, num_workers=2)

# Initialize model with orthogonal initialization
# 使用正交初始化初始化模型
def orthogonal_init(layer):
    """Apply orthogonal initialization to linear/conv layers/对线性/卷积层应用正交初始化"""
    if isinstance(layer, nn.Linear) or isinstance(layer, nn.Conv2d):
        torch.nn.init.orthogonal_(layer.weight)
        if layer.bias is not None:
            torch.nn.init.constant_(layer.bias, 0)

# Detect available device
# 检测可用设备
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

# Initialize model and apply initialization
# 初始化模型并应用初始化
model = PrimeNet().to(device)
model.apply(orthogonal_init)


# Lookahead optimizer implementation
# Lookahead优化器实现
class Lookahead(torch.optim.Optimizer):
    """
Implements Lookahead Optimizer Algorithm with dual-weight update mechanism
实现具有双权重更新机制的Lookahead优化器算法

Key Characteristics/核心特性:
1. Maintains both fast weights (base optimizer) and slow weights (lookahead)
   同时维护快速权重（基础优化器）和慢速权重（lookahead）
2. Performs periodic synchronization between two weight sets
   定期执行两个权重集的同步
3. Reduces optimization variance and stabilizes training
   降低优化方差并稳定训练过程

Args/参数:
    base_optimizer: Inner optimizer for fast updates (e.g. Adam, SGD)
                    基础优化器，负责快速权重更新（如Adam, SGD）
    k (int): Number of fast steps between slow updates 
             慢速权重更新间隔步数（默认5步）
    alpha (float): Linear interpolation coefficient (slow_weights = slow_weights + alpha * (fast_weights - slow_weights))
                  慢速权重更新时的线性插值系数（默认0.5）
    """
    def __init__(self, base_optimizer, k=5, alpha=0.5):
        if not 0.0 <= alpha <= 1.0:
            raise ValueError("alpha must be in [0, 1]")
        if not k >= 1:
            raise ValueError("k must be at least 1")

        self.optimizer = base_optimizer
        self.k = k
        self.alpha = alpha
        self.param_groups = self.optimizer.param_groups
        self.slow_weights = [[p.clone().detach() for p in group['params']] for group in self.param_groups]
        for w in self.slow_weights:
            for p in w:
                p.requires_grad = False
        self.counter = 0

        # Initialize base optimizer
        # 初始化基础优化器
        defaults = {"k": k, "alpha": alpha}
        super().__init__(self.param_groups, defaults)

    def step(self, closure=None):
        """Perform optimization step/执行优化步骤"""
        loss = self.optimizer.step(closure)
        self.counter += 1

        if self.counter % self.k == 0:
            # Save base optimizer state
            # 保存基础优化器状态
            base_state = {
                p: (self.optimizer.state[p]['exp_avg'], 
                    self.optimizer.state[p]['exp_avg_sq'])
                for p in self.optimizer.param_groups[0]['params']
            }

            # Update slow weights
            # 更新慢权重
            for group, slow_weights in zip(self.param_groups, self.slow_weights):
                for p, q in zip(group['params'], slow_weights):
                    q.data.add_(p.data - q.data, alpha=self.alpha)
                    p.data.copy_(q.data)
            
            # Restore base optimizer state
            # 恢复基础优化器状态
            for p in self.optimizer.param_groups[0]['params']:
                self.optimizer.state[p]['exp_avg'], self.optimizer.state[p]['exp_avg_sq'] = base_state[p]
        
        return loss

    def zero_grad(self, set_to_none=False):
        """Clear gradients/清空梯度"""
        self.optimizer.zero_grad(set_to_none=set_to_none)


# Initialize optimizer and loss function
# 初始化优化器和损失函数
base_optimizer = optim.Adam(model.parameters(), lr=0.0008)
optimizer = Lookahead(base_optimizer, k=5, alpha=0.666)
criterion = nn.MSELoss()


# Define evaluation metrics function
# 定义评估指标函数
def evaluate_metrics(true_labels, pred_labels):
    """
    Calculate evaluation metrics for each target
    计算每个预测目标的评估指标
    
    Returns/返回:
        Dictionary containing metrics for each target
        包含每个目标指标的结果字典
    """
    true_labels = np.array(true_labels)
    pred_labels = np.array(pred_labels)
    
    metrics = {}
    for i, label in enumerate(["Validly_Edited", "Unedited", "Erroneously_Edited"]):
        mse = mean_squared_error(true_labels[:, i], pred_labels[:, i])
        mae = mean_absolute_error(true_labels[:, i], pred_labels[:, i])
        r2 = r2_score(true_labels[:, i], pred_labels[:, i])
        spearman_corr = spearmanr(true_labels[:, i], pred_labels[:, i]).correlation
        
        metrics[label] = {
            'MSE': mse,
            'MAE': mae,
            'R2': r2,
            'Spearman': spearman_corr
        }
    
    return metrics


# Training loop
# 训练循环
epochs = 200
results = []  # Store training results/存储训练结果
# 가장 좋았던 검증 손실(validation loss)을 기록하기 위한 변수.
# 무한대(inf)로 초기화하여 첫 번째 에포크의 결과가 항상 더 좋게 만듭니다.
best_val_loss = float('inf') 

for epoch in range(epochs):
    # Training phase
    # 训练阶段
    model.train()
    running_loss = 0.0
    train_progress_bar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs} [Train]")
    for image, target in train_progress_bar:
        image, target = image.to(device), target.to(device)
        
        optimizer.zero_grad()
        output = model(image)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()
        train_progress_bar.set_postfix(loss=loss.item())

    avg_train_loss = running_loss / len(train_loader)
    #avg_loss = running_loss / len(train_loader)
    #print(f"Epoch {epoch + 1}/{epochs}, Loss: {avg_loss:.4f}")

    #Validation Phase
    model.eval()
    running_val_loss = 0.0
    val_progress_bar = tqdm(validation_loader, desc=f"Epoch {epoch+1}/{epochs} [Val]")
    # with torch.no_grad() 블록 안에서는 기울기 계산을 하지 않아 메모리 사용량이 줄고 속도가 빨라집니다.
    with torch.no_grad():
        for image, target in val_progress_bar:
            # 데이터를 GPU로 이동
            image, target = image.to(device), target.to(device)
            
            # 모델 순전파 및 손실 계산
            output = model(image)
            loss = criterion(output, target)
            
            # 배치 손실 누적
            running_val_loss += loss.item()
            
    # 현재 에포크의 평균 검증 손실 계산
    avg_val_loss = running_val_loss / len(validation_loader)
    
    # 에포크 결과 출력 (학습 손실과 검증 손실 모두 출력)
    print(f"Epoch {epoch + 1}/{epochs}, Train Loss: {avg_train_loss:.4f}, Validation Loss: {avg_val_loss:.4f}")
    

     # --- 3. 최고 성능 모델 저장 (Checkpointing) ---
    # 현재 검증 손실이 이전에 기록된 최고 성능(가장 낮은 손실)보다 좋으면
    if avg_val_loss < best_val_loss:
        # 최고 성능 갱신
        best_val_loss = avg_val_loss
        
        # 모델의 state_dict 저장
        save_path = "trained_model/PrimeNet_with_dna2vec.pth"
        torch.save(model.state_dict(), save_path)
        
        print(f"Validation loss improved to {avg_val_loss:.4f}. Model saved to {save_path}")

print("Training finished.")
print(f"Best validation loss achieved: {best_val_loss:.4f}")
    
# Save trained model
# 保存训练好的模型
#torch.save(model.state_dict(), "PrimeNet/PrimeNet_with_dna2vec.pth")
print(f"Model saved to trained_model/PrimeNet_with_dna2vec.pth")