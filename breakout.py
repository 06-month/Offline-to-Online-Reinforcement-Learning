"""Breakout BC→PPO unified pipeline using envpool."""

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn

from ray import tune
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.rllib.algorithms.bc import BCConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.columns import Columns
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_RL_MODULE,
)
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EPISODE_RETURN_MEAN,
    EVALUATION_RESULTS,
)
import gymnasium as gym


def set_global_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def env_creator(env_config):
    import envpool

    seed = env_config.get("seed", 42)
    env = envpool.make(
        "Breakout-v5",
        env_type="gymnasium",
        num_envs=1,
        episodic_life=True,
        reward_clip=True,
        seed=seed,
    )

    class EnvWrapper(gym.Env):
        metadata = {}

        def __init__(self, env):
            super().__init__()
            self.env = env
            self.observation_space = env.observation_space
            self.action_space = env.action_space

        def reset(self, *, seed=None, options=None):
            obs, info = self.env.reset()
            if isinstance(obs, np.ndarray) and obs.ndim >= 4 and obs.shape[0] == 1:
                obs = obs[0]
            return obs, info

        def step(self, action):
            if isinstance(action, (int, np.integer)):
                action_arr = np.array([np.int32(action)])
            elif isinstance(action, np.ndarray):
                if action.ndim == 0:
                    action_arr = np.array([np.int32(action.item())])
                else:
                    a0 = int(action.ravel()[0])
                    action_arr = np.array([np.int32(a0)])
            else:
                action_arr = np.array([np.int32(int(action))])

            obs, rew, term, trunc, info = self.env.step(action_arr)

            if isinstance(obs, np.ndarray) and obs.ndim >= 4 and obs.shape[0] == 1:
                obs = obs[0]
            if isinstance(rew, (list, np.ndarray)):
                rew = float(rew[0])
            if isinstance(term, (list, np.ndarray)):
                term = bool(term[0])
            if isinstance(trunc, (list, np.ndarray)):
                trunc = bool(trunc[0])

            return obs, rew, term, trunc, info

        def close(self):
            self.env.close()

    return EnvWrapper(env)


tune.register_env("Breakout-v5-envpool", env_creator)


class BreakoutBCModel(TorchRLModule):

    def setup(self):
        act_n = self.config.action_space.n
        self.action_dim = act_n
        c, h, w = 4, 84, 84

        self.conv = nn.Sequential(
            nn.Conv2d(c, 32, 8, stride=4), nn.ReLU(),
            nn.Conv2d(32, 64, 4, stride=2), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=1), nn.ReLU(),
        )

        with torch.no_grad():
            dummy = torch.zeros(1, c, h, w)
            out = self.conv(dummy)
        self.flat = out.view(1, -1).shape[1]

        self.fc = nn.Sequential(
            nn.Linear(self.flat, 512),
            nn.ReLU(),
        )
        self.pi = nn.Linear(512, self.action_dim)

    def _prepare_obs(self, obs):
        obs = obs.float()
        if obs.dim() == 4:
            if obs.shape[1] != 4 and obs.shape[-1] == 4:
                obs = obs.permute(0, 3, 1, 2)
        elif obs.dim() == 3:
            if obs.shape[0] != 4 and obs.shape[-1] == 4:
                obs = obs.permute(2, 0, 1)
            obs = obs.unsqueeze(0)
        return obs / 255.0

    def _forward_policy_logits(self, batch):
        x = self._prepare_obs(batch[Columns.OBS])
        z = self.conv(x)
        z = z.view(z.size(0), -1)
        z = self.fc(z)
        return self.pi(z)

    def _forward_inference(self, batch, **kw):
        return {Columns.ACTION_DIST_INPUTS: self._forward_policy_logits(batch)}

    _forward_train = _forward_inference
    _forward_exploration = _forward_inference


class BreakoutPPOModel(BreakoutBCModel, ValueFunctionAPI):

    def setup(self):
        super().setup()
        self.vf = nn.Linear(512, 1)

    def _forward_train(self, batch, **kw):
        x = self._prepare_obs(batch[Columns.OBS])
        z = self.conv(x)
        z = z.view(z.size(0), -1)
        z = self.fc(z)
        logits = self.pi(z)
        values = self.vf(z).squeeze(-1)
        return {
            Columns.ACTION_DIST_INPUTS: logits,
            Columns.VF_PREDS: values,
        }

    def compute_values(self, batch, embeddings=None):
        x = self._prepare_obs(batch[Columns.OBS])
        z = self.conv(x)
        z = z.view(z.size(0), -1)
        z = self.fc(z)
        return self.vf(z).squeeze(-1)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-dir", type=str,
                   default="docs_rllib_offline_breakout_stacked/breakout-v5")
    p.add_argument("--bc-target", type=float, default=10)
    p.add_argument("--ppo-target", type=float, default=20)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--num-env-runners", type=int, default=1)
    p.add_argument("--num-envs-per-runner", type=int, default=1)
    p.add_argument("--num-learners", type=int, default=1)
    p.add_argument("--max-bc-time", type=int, default=1800)
    p.add_argument("--max-ppo-time", type=int, default=1800)
    p.add_argument("--disable-wandb", action="store_true")
    p.add_argument("--wandb-project", type=str, default="breakout-bc-ppo")
    return p.parse_args()


def main():
    args = parse_args()
    set_global_seeds(args.seed)
    tune.register_env("Breakout-v5-envpool", env_creator)

    data_path = Path(args.dataset_dir)
    if not data_path.exists():
        raise FileNotFoundError(str(data_path))

    script_dir = Path(__file__).parent
    bc_ckpt = script_dir / "checkpoints" / "breakout_bc"
    ppo_ckpt = script_dir / "checkpoints" / "breakout_ppo"

    metric_bc = f"{EVALUATION_RESULTS}/{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"
    metric_ppo = f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"

    bc = (
        BCConfig()
        .api_stack(enable_rl_module_and_learner=True,
                enable_env_runner_and_connector_v2=True)
        .environment("Breakout-v5-envpool", env_config={"seed": args.seed})
        .debugging(seed=args.seed)
        .offline_data(
            input_=[str(data_path.absolute())],
            input_read_episodes=True,
            input_read_batch_size=512,
            map_batches_kwargs={"concurrency": 2, "num_cpus": 2},
            iter_batches_kwargs={"prefetch_batches": 1, "local_shuffle_buffer_size": None},
            dataset_num_iters_per_learner=1,
        )
        .training(train_batch_size_per_learner=2048, lr=0.0005)
        .env_runners(
            num_env_runners=args.num_env_runners,
            num_envs_per_env_runner=args.num_envs_per_runner,
            create_env_on_local_worker=True,
        )
        .learners(num_learners=args.num_learners, num_gpus_per_learner=1)
        .evaluation(
            evaluation_interval=1,
            evaluation_num_env_runners=1,
            evaluation_duration=5,
            evaluation_parallel_to_training=True,
        )
        .rl_module(rl_module_spec=RLModuleSpec(module_class=BreakoutBCModel))
    )

    bc_callback = []
    if not args.disable_wandb:
        bc_callback.append(
            WandbLoggerCallback(
                project=args.wandb_project,
                name="bc_run",
                log_config=True,
            )
        )

    bc_tuner = tune.Tuner(
        "BC",
        param_space=bc,
        run_config=tune.RunConfig(
            name="breakout_bc",
            storage_path=bc_ckpt.as_posix(),
            stop={metric_bc: args.bc_target, "time_total_s": args.max_bc_time},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=1,
                num_to_keep=3,
                checkpoint_score_attribute=metric_bc,
                checkpoint_score_order="max",
            ),
            callbacks=bc_callback,
            verbose=2,
        ),
    )

    print("=== Running BC ===")
    bc_results = bc_tuner.fit()
    best = bc_results.get_best_result(metric=metric_bc, mode="max")
    if best is None or best.checkpoint is None:
        print("BC failed: no checkpoint.")
        return

    bc_module_path = (
        Path(best.checkpoint.path)
        / COMPONENT_LEARNER_GROUP / COMPONENT_LEARNER
        / COMPONENT_RL_MODULE / "default_policy"
    )

    print("BC checkpoint:", bc_module_path)

    # Reduced settings for GTX 1080 Ti (11GB) - avoid OOM
    ppo = (
        PPOConfig()
        .api_stack(enable_rl_module_and_learner=True,
                   enable_env_runner_and_connector_v2=True)
        .environment("Breakout-v5-envpool", env_config={"seed": args.seed})
        .debugging(seed=args.seed)
        .training(
            # CleanBA hyperparameters (reduced for 11GB GPU)
            lr=0.00025,
            gamma=0.99,
            lambda_=0.95,
            kl_coeff=0.0,
            num_epochs=4,
            vf_loss_coeff=0.5,
            entropy_coeff=0.01,
            clip_param=0.1,
            # Reduced batch sizes for 11GB GPU
            minibatch_size=512,
            train_batch_size=2048,
            grad_clip=0.5,
            grad_clip_by="global_norm",
        )
        .env_runners(
            # Reduced: 2 runners × 8 envs = 16 envs
            num_env_runners=2,
            num_envs_per_env_runner=8,
            rollout_fragment_length=128,
            batch_mode="truncate_episodes",
            create_env_on_local_worker=True,
        )
        .learners(num_learners=1, num_gpus_per_learner=1)
        .evaluation(
            evaluation_interval=5,
            evaluation_num_env_runners=1,
            evaluation_duration=5,
            evaluation_duration_unit="episodes",
            evaluation_parallel_to_training=True,
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=BreakoutPPOModel,
                load_state_path=str(bc_module_path),
            )
        )
    )

    ppo_callback = []
    if not args.disable_wandb:
        ppo_callback.append(
            WandbLoggerCallback(
                project=args.wandb_project,
                name="ppo_run",
                log_config=True,
            )
        )

    ppo_tuner = tune.Tuner(
        "PPO",
        param_space=ppo,
        run_config=tune.RunConfig(
            name="breakout_ppo",
            storage_path=ppo_ckpt.as_posix(),
            stop={metric_ppo: args.ppo_target, "time_total_s": args.max_ppo_time},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_at_end=True,
                checkpoint_frequency=5,
                num_to_keep=3,
                checkpoint_score_attribute=metric_ppo,
                checkpoint_score_order="max",
            ),
            callbacks=ppo_callback,
            verbose=2,
        ),
    )

    print("=== Running PPO Fine-Tuning ===")
    ppo_results = ppo_tuner.fit()
    best_ppo = ppo_results.get_best_result(metric=metric_ppo, mode="max")
    if best_ppo and best_ppo.checkpoint:
        print("PPO best return:", best_ppo.metrics.get(metric_ppo))
        print("PPO checkpoint:", best_ppo.checkpoint.path)
    else:
        print("PPO finished without a best checkpoint.")


if __name__ == "__main__":
    main()
