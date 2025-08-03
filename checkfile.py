import torch

# 확인할 파일 경로를 정확히 입력하세요.
file_path = 'PrimeNet.pth'

try:
    # torch.load()로 파일을 직접 열어봅니다.
    # map_location='cpu'는 GPU 없이도 안전하게 로드하기 위한 옵션입니다.
    data = torch.load(file_path, map_location='cpu')

    print("✅ 파일이 성공적으로 로드되었습니다. 파일은 정상입니다.")
    # print("로드된 데이터 타입:", type(data)) # OrderedDict 또는 dict 타입이어야 합니다.

except Exception as e:
    print(f"❌ 파일 로드 실패. 파일이 손상되었거나 유효한 PyTorch 파일이 아닙니다.")
    print(f"에러 메시지: {e}")