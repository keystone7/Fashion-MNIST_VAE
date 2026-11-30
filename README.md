# Fashion-MNIST_VAE

Fashion-MNIST의 28×28 흑백 의류와 신발 이미지로 직접 구현한 변분 오토인코더(VAE)를 학습했습니다. 인코더와 디코더는 완전연결층으로 구성했고, 잠재 벡터의 크기는 16차원입니다. CPU에서 배치 크기 64로 5에폭을 학습했습니다.

## 사용법

프로젝트 루트에서 Python 3.14 가상환경을 만들고 CPU용 PyTorch와 TorchVision을 설치합니다.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch==2.15.0+cpu torchvision==0.29.2+cpu --index-url https://download.pytorch.org/whl/cpu
```

첫 학습을 실행하면 Fashion-MNIST를 `data/`에 내려받습니다. 생성과 평가에는 `train.py`에서 저장한 가중치가 필요합니다.

| 명령 | 동작 |
| --- | --- |
| `python train.py` | VAE를 5에폭 학습하고 에폭별 이미지당 평균 손실을 출력합니다. 가중치는 `outputs/vae.pt`에 저장합니다. |
| `python generate.py` | 표준정규분포에서 잠재 벡터를 뽑아 새 이미지 16장을 생성하고, 4×4 격자로 `outputs/generated.png`에 저장합니다. |
| `python evaluate.py` | 테스트 이미지 8장을 복원합니다. 원본은 위쪽에, 대응하는 복원 이미지는 아래쪽에 놓아 `outputs/reconstructed.png`에 저장합니다. |

## 실험 결과

- **테스트 이미지 복원** — 신발, 바지, 상의의 전체 윤곽과 밝기 분포가 대체로 유지됐습니다. 상의에 있는 글자와 체크무늬 같은 세부 특징은 흐려졌습니다.
- **새 이미지 생성** — 일부 샘플에서 신발과 상의의 윤곽이 나타났습니다. 경계가 흐려 어떤 품목인지 구분하기 어려운 샘플도 있었습니다.
