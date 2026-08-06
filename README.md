# Offline-to-Online RL: BC 사전학습 → PPO 파인튜닝

**RLlib의 새 API stack(RLModule / Learner) 위에 offline-to-online 강화학습 파이프라인 전체를 구현하고,
MuJoCo HalfCheetah-v5와 Atari Breakout-v5에서 측정했다.**

세 가지 전략을 구현해 비교한다. online PPO, offline behavioural cloning, 그리고 BC 정책에서 출발해
파인튜닝한 PPO다.

강화학습 수업의 팀 프로젝트로 진행했다. 이 저장소의 구현, 실험, 보고서는 저자 본인의 작업이다.
전체 보고서: [`docs/bc2ppo.pdf`](docs/bc2ppo.pdf) (한국어).

---

## 세 전략의 측정 결과

HalfCheetah-v5, 지표는 `evaluation/env_runners/episode_return_mean`이다.

| 전략 | 초기화 | 데이터 | 최종 return | 강점 | 비용 |
|---|---|---|---:|---|---|
| **PPO only** | random | online | **≈ 1800** | 최종 return이 가장 높다 | 샘플과 연산 예산이 크다 |
| **Offline BC** | expert 데이터 | offline | ≈ −50 … +100 | 빠르고 안정적이며 예측 가능하다 | 여기서는 expert 수준에 접근하지 못했다 |
| **BC → PPO** | BC 정책 | offline + online | **≈ 500–520** | online 학습 30분만으로 유의미한 return | 여기서는 순수 PPO에 못 미친다 |

BC→PPO 곡선은 BC 수준에서 거의 선형으로 상승하다 완만해진다. BC 초기화가 초기 탐색 비용을 낮춘다는
해석으로 이어진다.

### 다른 축: iteration당 시간

| | iteration당 시간 | 양상 |
|---|---|---|
| PPO | **7–14초** | 톱니 형태. 환경 수집과 학습이 번갈아 일어나므로 샘플 수와 CPU/GPU 스케줄링이 매번 달라진다 |
| BC | **7–8초** | 거의 평평하다. offline 데이터만 쓰고 환경과 상호작용하지 않는다 |

wall-clock이나 자원 예산이 제약인 상황에서는 offline 사전학습에 짧은 online 파인튜닝을 붙이는 구성이
현실적이다. 이 비교는 그 결론을 확인하려고 수행했다.

---

## BC → PPO는 어떻게 동작하는가

전이는 weight를 수동으로 복사하는 방식이 아니라 구조로 처리한다. PPO 모듈이 **BC 모듈을 상속**하고
value head만 덧붙인다.

```python
class MyPPOModel(MyBCModel, ValueFunctionAPI):
    def setup(self):
        super().setup()                       # BC에서 encoder + policy head
        self.vf = nn.Sequential(...)          # value 분기만 새로 추가
```

그다음 RLlib이 학습된 BC state를 여기에 직접 로드한다.

```python
rl_module_spec=RLModuleSpec(
    module_class=MyPPOModel,
    load_state_path=str(bc_module_path),      # policy 파라미터가 그대로 넘어온다
)
```

클래스 계층 덕분에 encoder와 policy head의 파라미터 이름이 동일하게 유지되므로 해당 텐서들이 그대로
로드되고, value function만 처음부터 학습을 시작한다. RLlib 공식 예제의 구조를 따르되 HalfCheetah에 맞게
재구성했다. Breakout에도 같은 패턴을 사용했으며
(`BreakoutPPOModel(BreakoutBCModel, ValueFunctionAPI)`), 여기서 공유되는 부분은 3층 CNN encoder와
`FC(512)`다.

---

## HalfCheetah-v5

### 1. Expert 정책 — `halfcheetah_1_expert.py`

PPO를 처음부터 학습한다. `tanh`를 쓰는 MLP `[256, 256]`, `vf_share_layers=True`.

| | |
|---|---|
| 분산 구성 | 8 EnvRunner × 32 env = **256개 병렬 env**, 4 Learner × 1 GPU |
| 하이퍼파라미터 | `lr=3e-4`, `gamma=0.99`, `lambda=0.95`, `kl_coeff=1.0`, `num_epochs=32`, `clip_param=0.2`, `vf_loss_coeff=0.5`, `grad_clip=0.5` |
| Batching | `minibatch_size=4096`, `train_batch_size=65536` |
| Obs filter | `MeanStdFilter` |
| 종료 조건 | return ≥ 2000 또는 5400초 |

결과: 90분 안에 **≈ 1800**에 도달했고, 초반에 빠르게 오른 뒤 정체했다. 목표치 2000에는 닿지 못했다.

### 2. Expert 데이터 수집 — `halfcheetah_2_record.py`

expert checkpoint를 실행해 평가 에피소드를 Parquet `SingleAgentEpisode` 행으로 기록한다.

에피소드는 return 기준으로 필터링한다(`REWARD_THRESHOLD = 1000.0`). 기준에 못 미친 iteration은 skip으로
로그에 남기고 wandb에 표시하므로, 기록된 데이터셋은 성공한 trajectory 쪽으로 편향되어 있다. 다만 이후
BC의 성능을 보면 준최적 trajectory가 일부 통과한 것으로 보인다.

### 3. Behavioural cloning — `halfcheetah_3_bc.py`

`BCConfig`, 동일한 `[256, 256]` tanh 네트워크, `input_read_episodes=True`,
`train_batch_size_per_learner=2048`, `lr=1e-3`.

결과: **−400** 근처에서 시작해 −200 정도까지 빠르게 개선된 뒤 0 부근에서 진동하며, 최고치는 대략
**+100**이다. expert의 ≈1800에는 크게 못 미치지만 random보다는 확실히 낫다.

BC가 정체하는 이유는 이렇다. BC는 장기 return이 아니라 action 일치를 최적화한다. 그래서 데이터의 약점을
그대로 물려받고, 환경으로부터 교정 피드백을 전혀 받지 못한다. 또한 17차원 관측에 대한 평범한 MLP로는
6차원 연속 action 공간의 세밀한 구조를 담아내지 못했을 수 있다.

### 4. BC → PPO 파인튜닝 — `halfcheetah_4_finetune.py`

BC 정책을 `MyPPOModel`에 로드한 뒤, expert 실행과 *동일한* PPO 하이퍼파라미터로 학습을 이어간다.
종료 조건은 return ≥ 2000 또는 1800초다.

결과: BC 수준(~0)에서 시작해 30분 안에 **≈ 500–520**까지 올라간다.

스크립트는 BC를 직접 학습하거나 기존 checkpoint를 받아 쓸 수 있다.

```bash
python halfcheetah_4_finetune.py                                  # BC 학습 후 파인튜닝
python halfcheetah_4_finetune.py --bc-checkpoint-root <path>      # 기존 BC checkpoint 재사용
python halfcheetah_4_finetune.py --skip-bc --bc-checkpoint <path> # 파인튜닝만
```

---

## Minari → RLlib 변환

`minari_to_rllib.py`는 `atari/breakout/expert-v0`를 RLlib의 offline 포맷으로 변환한다. Minari의 원본
프레임은 RGB `LazyFrame`이라, CNN 정책이 그대로 받을 수 있는 형태가 아니다.

```
Minari episode
  → np.array(LazyFrame)            # OpenCV에 넘기기 전에 LazyFrame을 실체화해야 한다
  → RGB → grayscale, 84×84 리사이즈 (INTER_AREA), [0, 1]로 스케일
  → deque(maxlen=4)로 4프레임 스택   → (4, 84, 84) float32
  → SingleAgentEpisode
  → msgpack.packb(ep.get_state(), default=msgpack_numpy.encode)
  → ray.data → Parquet, 파일당 100 에피소드
```

짚어둘 결정이 세 가지다.

- **RLlib의 `(84, 84, 4)`가 아니라 channel-first `(4, 84, 84)`를 썼다.** RLlib의 관례가 PyTorch CNN의
  레이아웃과 다른데 여기 정책들은 PyTorch 기반이다. 그래서 매 forward마다 transpose하는 대신 변환
  시점에 한 번만 처리했다.
- **reward clipping은 구현해두되 기본은 꺼두었다.** Atari PPO에서 `[-1, 1]` clipping이 표준이긴 하지만,
  변환 시점에 clipping하면 데이터셋에 그 결정이 박제된다. 원본 reward 분포를 보존하고 clipping은 학습
  쪽에 맡겼다.
- **Parquet 파일당 100 에피소드.** 이렇게 하면 Ray Data가 데이터셋 전체가 아니라 일부만 로드할 수 있다.

---

## Breakout-v5: 현재 상태

환경은 **envpool**을 통한 `Breakout-v5`에 Gymnasium wrapper를 씌운 구성이다. 모델은
`BreakoutBCModel`(Conv 32→64→64, `FC(512)`, policy head)과 `BreakoutPPOModel`(같은 encoder + value head)이다.

Offline BC(`lr=5e-4`, `train_batch_size_per_learner=2048`)는 에피소드 return **≈ 0.2 – 0.4**에
도달하는데, 이 환경에는 부족한 수치다. 초기 정책 품질은 0.00–0.02다.

PPO 파인튜닝 단계(`lr=2.5e-4`, `num_epochs=4`, `entropy_coeff=0.01`)는 구현되어 있고 실행도 되지만,
**해당 실험은 아직 진행 중이며 수치와 곡선, 분석을 의도적으로 비워두었다.** 파인튜닝 결과는 주장하지
않는다.

이 설정이 고전할 것으로 예상되는 이유는 다음과 같다.

1. **BC 정책이 reward가 발생하는 상태에 거의 도달하지 못할 수 있다.** 시작 품질이 0.00–0.02라 PPO가
   탐색을 시작할 발판이 거의 없다.
2. **Sparse reward.** 초기 정책이 약한 상태에서는 PPO가 reward 신호를 거의 찾지 못해 탐색이 비효율적이
   되고, 정책이 붕괴할 수 있다.
3. **CNN 용량 불일치.** 범용 CNN으로는 Atari expert 데이터의 시각적 분포를 표현하지 못할 수 있다.
4. **Atari 표준 설정이 빠져 있다.** reward clipping과 episodic life 둘 다 적용하지 않았는데, 둘 다
   Atari PPO의 표준 설정이다.

다음으로 계획한 것들이다.

- `[-1, 1]` reward clipping 활성화, PPO `lr`을 2.5e-4에서 1e-4 – 5e-5로 인하.
- 범용 CNN을 **Nature-CNN**(Mnih et al., 2015) 또는 **IMPALA-CNN**(Espeholt et al., 2018)으로 교체.
- Atari 표준 전처리 추가: frame skip, no-op start, grayscale 정규화 수정.
- 단순 BC를 넘어 value 기반 offline RL로 이동. **IQL** 또는 **CQL**은 분포 밖 action을 보수적으로 다루고,
  sparse reward 상황에서 expert 데이터를 더 효과적으로 활용한다.
- **BC 초기화와 random 초기화를 비교**하고, sample efficiency 관점에서 수렴 속도와 최종 성능을 분석.
- reward clipping, 데이터 augmentation(frame skip, no-op start), 에피소드 길이 truncation을 각각 별도
  요인으로 탐색.

Breakout은 HalfCheetah의 연속 제어 환경과 근본적으로 다르므로, 두 결과는 그 점을 감안하고 읽어야 한다.

---

## 실행 환경

| | |
|---|---|
| Python | 3.10.19 |
| Ray / RLlib | 2.50.1 |
| Gymnasium / MuJoCo | 1.2.1 / 3.3.7 |
| PyTorch / NumPy | 2.4.1 / 2.2.6 |
| envpool / ale-py / Minari | 0.8.4 / 0.8.1 / 0.5.3 |
| msgpack / msgpack-numpy / OpenCV | 1.1.2 / 0.4.8 / 4.11.0.86 |
| CUDA / cuDNN | 12.1 / 9.1.0.70 |
| GPU | multi-GPU (HalfCheetah는 4 learner × 1 GPU 사용) |

```bash
pip install "ray[rllib]" torch gymnasium minari opencv-python
pip install envpool msgpack msgpack-numpy wandb
```

---

## 사용법

```bash
# ---- HalfCheetah ----
python halfcheetah_1_expert.py                       # → checkpoints/expert_ppo/
python halfcheetah_2_record.py \
  --checkpoint <EXPERT_CHECKPOINT> \
  --reward-threshold 1000.0 --num-iterations 10 --episodes-per-iteration 50
python halfcheetah_3_bc.py                           # → checkpoints/bc_halfcheetah/
python halfcheetah_4_finetune.py                     # → checkpoints/ppo_finetune/

# ---- Breakout ----
python minari_to_rllib.py                            # → docs_rllib_offline_breakout_stacked/
python breakout.py \
  --dataset-dir docs_rllib_offline_breakout_stacked/breakout-v5 \
  --bc-target 10 --ppo-target 20 --seed 1 \
  --max-bc-time 1800 --max-ppo-time 1800 \
  --wandb-project breakout-bc-ppo
```

어느 스크립트든 `--disable-wandb`를 붙이면 로깅을 끈다.

Breakout의 PPO batch size는 11GB GPU에 맞춰 낮춰두었다(`minibatch_size=512`,
`train_batch_size=2048`, 2 EnvRunner × 8 env). 더 작은 카드에서는 추가로 줄여야 한다.

RLModule checkpoint는 중첩 구조다. BC→PPO 전이에 필요한 경로는 다음과 같다.

```
<checkpoint>/learner_group/learner/rl_module/default_policy/
```

---

## 한계

- **이번 실행에서 BC는 expert 성능에 접근하지 못했다**(≈−50…+100 대 ≈1800). BC가 장기 reward 구조를
  직접 최적화하지 않기 때문으로 본다.
- **BC→PPO는 ≈500에 도달했고 순수 PPO는 ≈1800이었다.** expert 수준을 목표로 하려면 더 긴 학습 시간과
  하이퍼파라미터 탐색이 필요하다.
- **expert는 목표치 2000에 못 미친 ≈1800에서 멈췄다.**
- **기록된 데이터셋에 준최적 trajectory가 남아 있을 수 있다.** return ≥ 1000으로 필터링했지만, BC
  결과를 보면 일부가 통과한 것으로 보인다.
- **Breakout의 BC return 0.2–0.4는 이 환경에 부족하며**, 하이퍼파라미터 튜닝이 더 필요하다.
- **Breakout PPO 파인튜닝 실험은 미완료 상태이며**, 그래서 해당 결과 절을 의도적으로 비워두었다.
- **Breakout의 모델과 학습 설정이 CleanRL 레퍼런스와 다를 수 있다.** CNN 구조, learning rate,
  batch size, frame stacking 방식이 모두 후보이며, 어느 것도 검증하지 않았다.
- **대체 모델 architecture는 시험하지 않았다.** 위에 적은 CNN 교체안은 계획이지 평가 결과가 아니다.

---

## 저장소 구조

```
.
├── halfcheetah_1_expert.py     # PPO expert 정책 (256 병렬 env, 4 learner)
├── halfcheetah_2_record.py     # expert rollout → Parquet, return ≥ 1000으로 필터링
├── halfcheetah_3_bc.py         # 기록된 데이터에 대한 offline BC
├── halfcheetah_4_finetune.py   # MyBCModel / MyPPOModel, BC → PPO 파인튜닝
├── minari_to_rllib.py          # Minari Atari → SingleAgentEpisode Parquet
├── breakout.py                 # BreakoutBCModel / BreakoutPPOModel, BC → PPO를 한 번에
├── docs/bc2ppo.pdf             # 전체 프로젝트 보고서 (한국어)
├── checkpoints/                # expert_ppo, bc_halfcheetah, ppo_finetune, breakout_bc, breakout_ppo
└── docs_rllib_offline_*/       # 변환된 offline 데이터셋
```

---

## 참고 문헌

- [Ray RLlib](https://github.com/ray-project/ray/tree/master/rllib) — 새 API stack (RLModule, Learner, EnvRunner)
- [Minari](https://minari.farama.org/datasets/atari/breakout/expert-v0/) — `atari/breakout/expert-v0`
- [envpool](https://github.com/sail-sg/envpool) — Atari 병렬 실행
- [CleanRL](https://github.com/vwxyzjn/cleanrl) — Breakout PPO 레퍼런스 구현
- Schulman et al., *Proximal Policy Optimization Algorithms*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 — Nature-CNN
- Espeholt et al., *IMPALA*, [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) — IMPALA-CNN
