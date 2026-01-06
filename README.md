# 강화학습 BC→PPO 파이프라인

RLlib을 사용한 Behavioral Cloning(BC)과 PPO(Proximal Policy Optimization) 파인튜닝 파이프라인 구현 프로젝트입니다.

## 📋 프로젝트 개요

이 프로젝트는 두 가지 환경에서 BC→PPO 학습 파이프라인을 구현합니다:

1. **Atari Breakout**: Minari 데이터셋을 활용한 오프라인 BC 학습 후 PPO 파인튜닝
2. **HalfCheetah-v5**: Expert 정책 생성 → 데이터 수집 → BC 학습 → PPO 파인튜닝

### 주요 특징

- ✅ RLlib의 최신 API 스택 사용 (RLModule, Learner)
- ✅ 커스텀 모델 아키텍처 구현
- ✅ WandB 통합으로 실험 추적
- ✅ GPU 가속 학습 지원
- ✅ 체크포인트 자동 관리

## 🛠️ 설치

### 필수 요구사항

- Python 3.8+
- CUDA 11.x+ (GPU 사용 시)

### 의존성 설치

```bash
pip install ray[rllib] torch gymnasium minari opencv-python
pip install envpool msgpack msgpack-numpy wandb
```

## 🚀 사용법

### 1️⃣ Breakout (Atari) 파이프라인

#### Step 1: Minari 데이터셋 변환

Minari Atari Breakout 데이터셋을 RLlib 형식으로 변환합니다.

```bash
python minari_to_rllib.py
```

**출력**: `docs_rllib_offline_breakout_stacked/breakout-v5/`

**기능**:
- 4-프레임 스태킹
- 84×84 그레이스케일 전처리
- RLlib `SingleAgentEpisode` 형식으로 변환

#### Step 2: BC → PPO 파이프라인 실행

```bash
python breakout.py \
  --dataset-dir docs_rllib_offline_breakout_stacked/breakout-v5 \
  --bc-target 10 \
  --ppo-target 20 \
  --seed 1 \
  --num-env-runners 1 \
  --num-learners 1 \
  --max-bc-time 1800 \
  --max-ppo-time 1800 \
  --wandb-project breakout-bc-ppo
```

**주요 파라미터**:
- `--bc-target`: BC 목표 보상
- `--ppo-target`: PPO 목표 보상
- `--max-bc-time`: BC 최대 학습 시간(초)
- `--max-ppo-time`: PPO 최대 학습 시간(초)
- `--disable-wandb`: WandB 로깅 비활성화

**모델 아키텍처**:
- **BC 모델**: CNN 인코더 (32→64→64) + FC(512) + Policy Head
- **PPO 모델**: BC 모델 + Value Head

### 2️⃣ HalfCheetah 파이프라인

#### Step 1: Expert 정책 학습

```bash
python halfcheetah_1_expert.py
```

**출력**: `checkpoints/expert_ppo/halfcheetah_expert_ppo/`

**하이퍼파라미터**:
- 8 env runners × 32 envs = 256 병렬 환경
- 4 learners (GPU)
- 목표 보상: 2000.0
- 최대 학습 시간: 90분

#### Step 2: Expert 데이터 수집

Expert 정책을 사용하여 고품질 데이터를 수집합니다.

```bash
python halfcheetah_2_record.py \
  --checkpoint <EXPERT_CHECKPOINT_PATH> \
  --reward-threshold 1000.0 \
  --num-iterations 10 \
  --episodes-per-iteration 50
```

**출력**: `docs_rllib_offline_halfcheetah/halfcheetah-v5/`

**주요 파라미터**:
- `--reward-threshold`: 수집할 에피소드의 최소 보상 (기본값: 1000.0)
- `--num-iterations`: 평가 반복 횟수
- `--episodes-per-iteration`: 반복당 에피소드 수

⚠️ **중요**: Step 1에서 생성된 체크포인트 경로를 파일 내 `best_checkpoint` 변수에 설정하세요.

#### Step 3: BC 학습 (선택사항)

수집된 오프라인 데이터로 BC를 학습합니다.

```bash
python halfcheetah_3_bc.py
```

**출력**: `checkpoints/bc_halfcheetah/`

**하이퍼파라미터**:
- 학습 배치 크기: 2048
- Learning rate: 0.001
- 목표 보상: 2000.0
- 최대 timesteps: 500,000

#### Step 4: BC → PPO 파인튜닝

BC로 학습된 정책을 PPO로 파인튜닝합니다.

```bash
# BC 단계 포함 (자동 실행)
python halfcheetah_4_finetune.py

# 기존 BC 체크포인트 사용
python halfcheetah_4_finetune.py \
  --bc-checkpoint-root <BC_CHECKPOINT_PATH>

# 특정 RLModule 경로 지정
python halfcheetah_4_finetune.py \
  --bc-checkpoint <BC_RLMODULE_PATH>
```

**출력**: `checkpoints/ppo_finetune/`

**주요 옵션**:
- `--bc-checkpoint`: BC RLModule 전체 경로
- `--bc-checkpoint-root`: BC 체크포인트 루트 (자동으로 RLModule 경로 찾기)
- `--skip-bc`: BC 단계 건너뛰기 (기존 체크포인트 필요)

## 📁 프로젝트 구조

```
.
├── breakout.py                    # Breakout BC→PPO 통합 파이프라인
├── minari_to_rllib.py            # Minari 데이터셋 변환 도구
├── halfcheetah_1_expert.py       # HalfCheetah Expert PPO 학습
├── halfcheetah_2_record.py       # Expert 데이터 수집
├── halfcheetah_3_bc.py           # HalfCheetah BC 학습
├── halfcheetah_4_finetune.py     # HalfCheetah BC→PPO 파인튜닝
├── checkpoints/                   # 체크포인트 저장 디렉토리
│   ├── breakout_bc/
│   ├── breakout_ppo/
│   ├── expert_ppo/
│   ├── bc_halfcheetah/
│   └── ppo_finetune/
└── docs_rllib_offline_*/         # 오프라인 데이터셋 저장
```

## 🔧 커스텀 모델 아키텍처

### Breakout

**BreakoutBCModel** (정책 전용):
```
Input: (4, 84, 84) stacked frames
  ↓
Conv2D(4→32, 8×8, stride=4) + ReLU
  ↓
Conv2D(32→64, 4×4, stride=2) + ReLU
  ↓
Conv2D(64→64, 3×3, stride=1) + ReLU
  ↓
Flatten → FC(512) + ReLU
  ↓
Policy Head → Action logits
```

**BreakoutPPOModel** (정책 + 가치):
```
(동일한 인코더)
  ↓
Policy Head → Action logits
Value Head  → State value
```

### HalfCheetah

**MyBCModel** (정책 전용):
```
Input: (17,) continuous observations
  ↓
MLP Encoder: [256, 256] (tanh)
  ↓
MLP Mean Head: [256] → action_dim
Log Std: learnable parameter
  ↓
Gaussian Distribution
```

**MyPPOModel** (정책 + 가치):
```
(동일한 인코더)
  ↓
Mean Head  → action mean
Log Std    → action std
Value Head → state value
```

## 📊 실험 추적 (WandB)

모든 스크립트는 WandB 통합을 지원합니다:

- 학습 곡선 자동 로깅
- 하이퍼파라미터 추적
- 체크포인트 저장
- 평가 메트릭 기록

**WandB 비활성화**:
```bash
python breakout.py --disable-wandb
```

## ⚙️ 하이퍼파라미터

### Breakout PPO (GTX 1080 Ti 최적화)

```python
lr=0.00025
gamma=0.99
lambda_=0.95
num_epochs=4
minibatch_size=512        # OOM 방지를 위해 감소
train_batch_size=2048
clip_param=0.1
entropy_coeff=0.01
```

### HalfCheetah PPO

```python
lr=0.0003
gamma=0.99
lambda_=0.95
kl_coeff=1.0
num_epochs=32
minibatch_size=4096
train_batch_size=65536
clip_param=0.2
```

## 🐛 문제 해결

### CUDA Out of Memory

Breakout에서 GPU 메모리 부족 시:
```python
# breakout.py 수정
minibatch_size=256          # 512에서 감소
train_batch_size=1024       # 2048에서 감소
num_envs_per_env_runner=4   # 8에서 감소
```

### 데이터셋을 찾을 수 없음

오프라인 데이터 경로가 올바른지 확인:
```bash
ls docs_rllib_offline_breakout_stacked/breakout-v5/
ls docs_rllib_offline_halfcheetah/halfcheetah-v5/
```

### 체크포인트 경로 오류

RLModule 경로 구조:
```
<checkpoint_path>/
  learner_group/
    learner/
      rl_module/
        default_policy/  ← 이 경로를 사용
```

## 📈 성능 벤치마크

### Breakout
- **BC 성능**: ~10점 (expert 데이터 의존)
- **PPO 파인튜닝**: ~20점 목표
- **학습 시간**: BC 30분 + PPO 30분 (GTX 1080 Ti)

### HalfCheetah
- **Expert 성능**: ~2000점
- **BC 성능**: ~1500-1800점
- **PPO 파인튜닝**: ~2000점+
- **학습 시간**: Expert 90분 + BC 30분 + PPO 30분

## 📚 참고 자료

- [RLlib Documentation](https://docs.ray.io/en/latest/rllib/)
- [Minari Dataset](https://minari.farama.org/)
- [PPO Paper](https://arxiv.org/abs/1707.06347)
- [Behavioral Cloning](https://arxiv.org/abs/1011.0686)

## 🙏 감사의 말

이 프로젝트는 다음을 사용합니다:
- Ray RLlib
- PyTorch
- Gymnasium
- Minari
- EnvPool
- WandB

## 📝 라이선스

이 프로젝트는 교육 목적으로 제공됩니다.

---

**Made with ❤️ for Reinforcement Learning**

