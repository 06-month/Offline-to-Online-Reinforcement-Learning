# Offline-to-Online RL: BC Pretraining → PPO Fine-tuning

**A full offline-to-online reinforcement learning pipeline on RLlib's new API stack (RLModule /
Learner), built and measured on MuJoCo HalfCheetah-v5 and Atari Breakout-v5.**

Three strategies are implemented and compared: online PPO, offline behavioural cloning, and PPO
fine-tuned from a BC policy.

Developed as a team project for a reinforcement learning course. This repository contains the
implementation and the experiments described below.
Full report: [`docs/bc2ppo.pdf`](docs/bc2ppo.pdf) (in Korean).

---

## Three Strategies, Measured

HalfCheetah-v5, metric `evaluation/env_runners/episode_return_mean`:

| Strategy | Init | Data | Final return | Strength | Cost |
|---|---|---|---:|---|---|
| **PPO only** | random | online | **≈ 1800** | highest final return | large sample & compute budget |
| **Offline BC** | expert data | offline | ≈ −50 … +100 | fast, stable, predictable | did not approach the expert here |
| **BC → PPO** | BC policy | offline + online | **≈ 500–520** | meaningful return from ~30 min of online training | below pure PPO here |

The BC→PPO curve rises almost linearly from the BC level before flattening, which the report
reads as BC initialisation lowering the early exploration cost.

### The other axis: time per iteration

| | per-iteration time | behaviour |
|---|---|---|
| PPO | **7–14 s** | sawtooth — environment collection and learning are interleaved, so sample count and CPU/GPU scheduling vary |
| BC | **7–8 s** | nearly flat — offline data only, no environment interaction |

Under a wall-clock or resource budget, offline pretraining plus a short online fine-tune is the
practical configuration — the conclusion the report draws from this comparison.

---

## How BC → PPO Works

The transfer is structural rather than a manual weight copy. The PPO module **subclasses the BC
module** and adds only a value head:

```python
class MyPPOModel(MyBCModel, ValueFunctionAPI):
    def setup(self):
        super().setup()                       # encoder + policy head from BC
        self.vf = nn.Sequential(...)          # value branch is the only new part
```

RLlib then loads the trained BC state directly into it:

```python
rl_module_spec=RLModuleSpec(
    module_class=MyPPOModel,
    load_state_path=str(bc_module_path),      # policy parameters carry over
)
```

The class hierarchy keeps the encoder and policy-head parameter names identical, so those tensors
load and only the value function starts from scratch. The report notes this follows the structure
of RLlib's official example, reconstructed for HalfCheetah. The same pattern is
used for Breakout (`BreakoutPPOModel(BreakoutBCModel, ValueFunctionAPI)`), where the shared part
is a 3-layer CNN encoder plus `FC(512)`.

---

## HalfCheetah-v5

### 1. Expert policy — `halfcheetah_1_expert.py`

PPO from scratch. MLP `[256, 256]` with `tanh`, `vf_share_layers=True`.

| | |
|---|---|
| Distribution | 8 EnvRunners × 32 envs = **256 parallel envs**, 4 Learners × 1 GPU |
| Hyperparameters | `lr=3e-4`, `gamma=0.99`, `lambda=0.95`, `kl_coeff=1.0`, `num_epochs=32`, `clip_param=0.2`, `vf_loss_coeff=0.5`, `grad_clip=0.5` |
| Batching | `minibatch_size=4096`, `train_batch_size=65536` |
| Obs filter | `MeanStdFilter` |
| Stop | return ≥ 2000 or 5400 s |

Result: **≈ 1800** within 90 minutes, plateauing after a fast initial rise. The 2000 target was
not reached.

### 2. Expert data collection — `halfcheetah_2_record.py`

Runs the expert checkpoint and writes evaluation episodes as Parquet `SingleAgentEpisode` rows.

Episodes are filtered by return: `REWARD_THRESHOLD = 1000.0`. Iterations that fall short are
logged as skipped and flagged in wandb, so the recorded dataset is biased toward successful
trajectories. BC's later performance suggests some sub-optimal trajectories still made it through.

### 3. Behavioural cloning — `halfcheetah_3_bc.py`

`BCConfig`, same `[256, 256]` tanh network, `input_read_episodes=True`,
`train_batch_size_per_learner=2048`, `lr=1e-3`.

Result: starts near **−400**, improves quickly to about −200, then oscillates around 0 with a best
of roughly **+100**. Far below the ≈1800 expert, but clearly better than random.

Why BC stalls: it optimises action matching, not long-term return, so it inherits every weakness
of the data and none of the environment's corrective feedback. A plain MLP over a 17-dim
observation also may not capture the fine structure of the 6-dim continuous action space.

### 4. BC → PPO fine-tuning — `halfcheetah_4_finetune.py`

Loads the BC policy into `MyPPOModel` and continues with the *same* PPO hyperparameters as the
expert run, stopping at return ≥ 2000 or 1800 s.

Result: begins at the BC level (~0) and climbs to **≈ 500–520** within 30 minutes.

The script runs BC itself or accepts an existing checkpoint:

```bash
python halfcheetah_4_finetune.py                                  # train BC, then fine-tune
python halfcheetah_4_finetune.py --bc-checkpoint-root <path>      # reuse a BC checkpoint
python halfcheetah_4_finetune.py --skip-bc --bc-checkpoint <path> # fine-tune only
```

---

## Minari → RLlib Conversion

`minari_to_rllib.py` converts `atari/breakout/expert-v0` into RLlib's offline format. Raw Minari
frames are RGB `LazyFrame`s, which is not the form the CNN policy consumes.

```
Minari episode
  → np.array(LazyFrame)            # LazyFrame must be materialised before OpenCV touches it
  → RGB → grayscale, resize 84×84 (INTER_AREA), scale to [0, 1]
  → 4-frame stack via deque(maxlen=4)   → (4, 84, 84) float32
  → SingleAgentEpisode
  → msgpack.packb(ep.get_state(), default=msgpack_numpy.encode)
  → ray.data → Parquet, 100 episodes per file
```

Three decisions worth naming:

- **Channel-first `(4, 84, 84)`, not RLlib's `(84, 84, 4)`.** The convention differs from the
  PyTorch CNN layout, and the policies here are PyTorch, so the transpose happens once during
  conversion rather than on every forward pass.
- **Reward clipping is available but off by default.** `[-1, 1]` clipping is standard for Atari
  PPO, but clipping at conversion time would bake it into the dataset; the original reward
  distribution is preserved and clipping left to the training side.
- **100 episodes per Parquet file.** Ray Data can then load a subset instead of the whole dataset.

---

## Breakout-v5: Current Status

Environment is `Breakout-v5` through **envpool** with a Gymnasium wrapper. Models are
`BreakoutBCModel` (Conv 32→64→64, `FC(512)`, policy head) and `BreakoutPPOModel` (same encoder +
value head).

Offline BC (`lr=5e-4`, `train_batch_size_per_learner=2048`) reaches an episode return of
**≈ 0.2 – 0.4**, which the report judges insufficient for the environment. The initial policy
quality is 0.00–0.02.

The PPO fine-tuning stage (`lr=2.5e-4`, `num_epochs=4`, `entropy_coeff=0.01`) is implemented and
runs, but **the report describes that experiment as still in progress and deliberately leaves its
numbers, curves and analysis unfilled.** No fine-tuning result is claimed here.

What the report does record is why the setup is expected to struggle:

1. **The BC policy may rarely reach reward-triggering states.** Starting quality is 0.00–0.02,
   leaving PPO little to explore from.
2. **Sparse reward.** With a weak initial policy, PPO finds almost no reward signal, exploration
   becomes inefficient, and the policy can collapse.
3. **CNN capacity mismatch.** The generic CNN may not represent the visual distribution of Atari
   expert data.
4. **Missing Atari-standard configuration.** Neither reward clipping nor episodic life is applied,
   both standard settings for Atari PPO.

Planned next steps:

- Enable `[-1, 1]` reward clipping; lower PPO `lr` from 2.5e-4 to 1e-4 – 5e-5.
- Replace the generic CNN with **Nature-CNN** (Mnih et al., 2015) or **IMPALA-CNN**
  (Espeholt et al., 2018).
- Add standard Atari preprocessing: frame skip, no-op start, revised grayscale normalisation.
- Move beyond plain BC to value-based offline RL — **IQL** or **CQL** — which handle
  out-of-distribution actions conservatively and use expert data more effectively under sparse
  reward.
- Compare **BC initialisation against random initialisation** and analyse convergence speed and
  final performance from a sample-efficiency standpoint.
- Explore reward clipping, data augmentation (frame skip, no-op start) and episode-length
  truncation as separate factors.

The report notes that Breakout differs fundamentally from the continuous-control setting of
HalfCheetah, and that the two results should be read in that light.

---

## Environment

| | |
|---|---|
| Python | 3.10.19 |
| Ray / RLlib | 2.50.1 |
| Gymnasium / MuJoCo | 1.2.1 / 3.3.7 |
| PyTorch / NumPy | 2.4.1 / 2.2.6 |
| envpool / ale-py / Minari | 0.8.4 / 0.8.1 / 0.5.3 |
| msgpack / msgpack-numpy / OpenCV | 1.1.2 / 0.4.8 / 4.11.0.86 |
| CUDA / cuDNN | 12.1 / 9.1.0.70 |
| GPUs | multi-GPU (HalfCheetah used 4 learners × 1 GPU) |

```bash
pip install "ray[rllib]" torch gymnasium minari opencv-python
pip install envpool msgpack msgpack-numpy wandb
```

---

## Usage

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

Add `--disable-wandb` to any script to turn off logging.

Breakout PPO batch sizes are tuned down for an 11 GB GPU (`minibatch_size=512`,
`train_batch_size=2048`, 2 EnvRunners × 8 envs). Reduce further on smaller cards.

RLModule checkpoints are nested; the path BC→PPO transfer needs is:

```
<checkpoint>/learner_group/learner/rl_module/default_policy/
```

---

## Limitations

- **BC did not approach expert performance in these runs** (≈−50…+100 against ≈1800). The report
  attributes this to BC not optimising the long-term reward structure directly.
- **BC→PPO reached ≈500 against pure PPO's ≈1800.** The report notes that targeting expert-level
  performance would require more training time and hyperparameter search.
- **The expert stopped at ≈1800, short of its 2000 target.**
- **The recorded dataset may still contain sub-optimal trajectories.** It was filtered at return
  ≥ 1000, but the report infers from the BC results that some passed through.
- **Breakout BC returns of 0.2–0.4 were judged insufficient** for the environment, with further
  hyperparameter tuning noted as needed.
- **The Breakout PPO fine-tuning experiment was unfinished** at the time of the report, which
  leaves its results section intentionally blank.
- **Breakout model and training settings may differ from the CleanRL reference** — CNN structure,
  learning rate, batch size and frame-stacking method are all listed as candidates.
- **No alternative model architectures were tested.** The CNN replacements listed above are
  planned, not evaluated.

---

## Repository Structure

```
.
├── halfcheetah_1_expert.py     # PPO expert policy (256 parallel envs, 4 learners)
├── halfcheetah_2_record.py     # expert rollouts → Parquet, filtered by return ≥ 1000
├── halfcheetah_3_bc.py         # offline BC on the recorded data
├── halfcheetah_4_finetune.py   # MyBCModel / MyPPOModel, BC → PPO fine-tuning
├── minari_to_rllib.py          # Minari Atari → SingleAgentEpisode Parquet
├── breakout.py                 # BreakoutBCModel / BreakoutPPOModel, BC → PPO in one run
├── docs/bc2ppo.pdf             # full project report (Korean)
├── checkpoints/                # expert_ppo, bc_halfcheetah, ppo_finetune, breakout_bc, breakout_ppo
└── docs_rllib_offline_*/       # converted offline datasets
```

---

## References

- [Ray RLlib](https://github.com/ray-project/ray/tree/master/rllib) — new API stack (RLModule, Learner, EnvRunner)
- [Minari](https://minari.farama.org/datasets/atari/breakout/expert-v0/) — `atari/breakout/expert-v0`
- [envpool](https://github.com/sail-sg/envpool) — parallel Atari execution
- [CleanRL](https://github.com/vwxyzjn/cleanrl) — reference Breakout PPO implementation
- Schulman et al., *Proximal Policy Optimization Algorithms*, [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Mnih et al., *Human-level control through deep reinforcement learning*, Nature 2015 — Nature-CNN
- Espeholt et al., *IMPALA*, [arXiv:1802.01561](https://arxiv.org/abs/1802.01561) — IMPALA-CNN
