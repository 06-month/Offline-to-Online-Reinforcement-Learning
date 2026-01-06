"""HalfCheetah-v5 Offline BC → PPO Finetune Pipeline."""

import argparse
from pathlib import Path
from ray import tune
import torch.nn as nn
import torch
from ray.rllib.algorithms.bc import BCConfig
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.torch import TorchRLModule
from ray.rllib.core.rl_module.rl_module import RLModuleSpec
from ray.rllib.core.columns import Columns
from ray.rllib.core.models.base import ENCODER_OUT
from ray.rllib.core.models.configs import MLPEncoderConfig, MLPHeadConfig
from ray.rllib.core.models.catalog import Catalog
from ray.rllib.core import (
    COMPONENT_LEARNER,
    COMPONENT_LEARNER_GROUP,
    COMPONENT_RL_MODULE,
)
from ray.rllib.core.rl_module.apis.value_function_api import ValueFunctionAPI
from ray.air.integrations.wandb import WandbLoggerCallback
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EVALUATION_RESULTS,
    EPISODE_RETURN_MEAN,
)


class MyBCModel(TorchRLModule):
    """Continuous-action policy-only model for BC."""

    def setup(self):
        import numpy as np

        action_space = self.config.action_space
        if action_space is None:
            self.action_dim = 6
        else:
            self.action_dim = int(np.prod(action_space.shape))

        obs_space = self.config.observation_space
        if obs_space is None:
            self.obs_dim = 17
        else:
            self.obs_dim = int(np.prod(obs_space.shape))

        self.encoder = MLPEncoderConfig(
            input_dims=[self.obs_dim],
            hidden_layer_dims=[256, 256],
            hidden_layer_activation="tanh",
            output_layer_dim=None,
        ).build(framework="torch")

        self.mean_head = MLPHeadConfig(
            input_dims=[256],
            hidden_layer_dims=[256],
            hidden_layer_activation="tanh",
            output_layer_dim=self.action_dim,
            output_layer_activation="linear",
        ).build(framework="torch")

        self.log_std = nn.Parameter(torch.zeros(self.action_dim))

    def _forward_inference(self, batch, **kwargs):
        x = self.encoder(batch)[ENCODER_OUT]
        mean = self.mean_head(x)
        log_std = self.log_std.expand_as(mean)
        dist_inputs = torch.cat([mean, log_std], dim=-1)
        return {Columns.ACTION_DIST_INPUTS: dist_inputs}

    def _forward_exploration(self, batch, **kwargs):
        return self._forward_inference(batch)

    def _forward_train(self, batch, **kwargs):
        return self._forward_inference(batch)


class MyPPOModel(MyBCModel, ValueFunctionAPI):
    """BC policy + value function for PPO."""

    def setup(self):
        super().setup()

        self.value_head = MLPHeadConfig(
            input_dims=[256],
            hidden_layer_dims=[256],
            hidden_layer_activation="tanh",
            output_layer_dim=1,
            output_layer_activation="linear",
        ).build(framework="torch")

    def _forward_train(self, batch, **kwargs):
        x = self.encoder(batch)[ENCODER_OUT]
        mean = self.mean_head(x)
        log_std = self.log_std.expand_as(mean)
        dist_inputs = torch.cat([mean, log_std], dim=-1)
        values = self.value_head(x).squeeze(-1)
        return {
            Columns.ACTION_DIST_INPUTS: dist_inputs,
            Columns.VF_PREDS: values,
        }

    def compute_values(self, batch, embeddings=None):
        if embeddings is None:
            embeddings = self.encoder(batch)[ENCODER_OUT]
        return self.value_head(embeddings).squeeze(-1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="HalfCheetah BC → PPO Fine-tuning Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--bc-checkpoint",
        type=str,
        default=None,
        help="BC checkpoint RLModule path",
    )
    parser.add_argument(
        "--bc-checkpoint-root",
        type=str,
        default=None,
        help="BC checkpoint root path",
    )
    parser.add_argument(
        "--skip-bc",
        action="store_true",
        help="Skip BC step and run PPO only",
    )
    
    args = parser.parse_args()
    script_dir = Path(__file__).parent

    data_path = (script_dir / "docs_rllib_offline_halfcheetah" / "halfcheetah-v5").as_posix()
    bc_checkpoint_dir = (script_dir / "checkpoints" / "bc_halfcheetah").as_posix()
    ppo_checkpoint_dir = (script_dir / "checkpoints" / "ppo_finetune").as_posix()

    print(f"\n[DATA] Offline data: {data_path}")
    print(f"[BC] Checkpoint storage: {bc_checkpoint_dir}")
    print(f"[PPO] Checkpoint storage: {ppo_checkpoint_dir}\n")

    bc_module_path = None
    
    if args.bc_checkpoint:
        bc_module_path = Path(args.bc_checkpoint)
        if not bc_module_path.exists():
            print(f"❌ BC checkpoint path not found: {bc_module_path}")
            exit(1)
        print(f"✅ Using existing BC checkpoint: {bc_module_path}\n")
    elif args.bc_checkpoint_root:
        checkpoint_root = Path(args.bc_checkpoint_root)
        bc_module_path = (
            checkpoint_root
            / COMPONENT_LEARNER_GROUP
            / COMPONENT_LEARNER
            / COMPONENT_RL_MODULE
            / "default_policy"
        )
        if not bc_module_path.exists():
            print(f"❌ BC checkpoint path not found: {bc_module_path}")
            print(f"   Checkpoint root: {checkpoint_root}")
            exit(1)
        print(f"✅ Using existing BC checkpoint: {bc_module_path}\n")
    
    if bc_module_path is None:
        metric = f"{EVALUATION_RESULTS}/{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"

        bc_config = (
            BCConfig()
            .environment("HalfCheetah-v5")
            .debugging(seed=42)
            .env_runners(
                num_env_runners=8,
                num_envs_per_env_runner=16,
            )
            .learners(
                num_learners=4,
                num_gpus_per_learner=1,
            )
            .training(
                train_batch_size_per_learner=2048,
                lr=0.001,
            )
            .offline_data(
                input_=[data_path],
                input_read_episodes=True,
                input_read_batch_size=512,
                map_batches_kwargs={"concurrency": 2, "num_cpus": 1},
                iter_batches_kwargs={"prefetch_batches": 2, "local_shuffle_buffer_size": None},
                dataset_num_iters_per_learner=1,
            )
            .evaluation(
                evaluation_interval=1,
                evaluation_num_env_runners=1,
                evaluation_duration=5,
                evaluation_parallel_to_training=True,
            )
            .rl_module(
                rl_module_spec=RLModuleSpec(
                    module_class=MyBCModel,
                    catalog_class=Catalog,
                )
            )
        )

        bc_tuner = tune.Tuner(
            "BC",
            param_space=bc_config,
            run_config=tune.RunConfig(
                name="halfcheetah_offline_bc",
                storage_path=bc_checkpoint_dir,
                stop={
                    metric: 2000.0,
                    "timesteps_total": 500000,
                    "time_total_s": 1800,
                },
                checkpoint_config=tune.CheckpointConfig(
                    checkpoint_frequency=10,
                    checkpoint_at_end=True,
                    num_to_keep=5,
                    checkpoint_score_attribute=metric,
                    checkpoint_score_order="max",
                ),
                callbacks=[WandbLoggerCallback(
                    project="halfcheetah-bc",
                    log_config=True,
                    save_checkpoints=True,
                )],
                verbose=2,
            ),
        )

        bc_results = bc_tuner.fit()
        best_bc = bc_results.get_best_result(metric, mode="max")
        
        if best_bc is None or best_bc.checkpoint is None:
            print("❌ BC training failed or no checkpoint available!")
            exit(1)
        
        bc_module_path = (
            Path(best_bc.checkpoint.path)
            / COMPONENT_LEARNER_GROUP
            / COMPONENT_LEARNER
            / COMPONENT_RL_MODULE
            / "default_policy"
        )

        print(f"\n🔥 BC Completed! Best checkpoint:\n{bc_module_path}\n")
    else:
        print("⏭️  Skipping BC step and using existing checkpoint.\n")

    train_metric = f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"

    ppo_config = (
        PPOConfig()
        .environment("HalfCheetah-v5")
        .debugging(seed=42)
        .training(
            lr=0.0003,
            gamma=0.99,
            lambda_=0.95,
            kl_coeff=1.0,
            num_epochs=32,
            vf_loss_coeff=0.5,
            clip_param=0.2,
            minibatch_size=4096,
            train_batch_size=65536,
            grad_clip=0.5,
        )
        .env_runners(
            num_env_runners=8,
            num_envs_per_env_runner=32,
            batch_mode="truncate_episodes",
            observation_filter="MeanStdFilter",
            create_env_on_local_worker=True,
        )
        .learners(num_learners=4, num_gpus_per_learner=1)
        .evaluation(
            evaluation_interval=5,
            evaluation_num_env_runners=1,
            evaluation_duration=10,
            evaluation_duration_unit="episodes",
            evaluation_parallel_to_training=True,
        )
        .rl_module(
            rl_module_spec=RLModuleSpec(
                module_class=MyPPOModel,
                catalog_class=Catalog,
                load_state_path=str(bc_module_path),
            )
        )
    )

    ppo_tuner = tune.Tuner(
        "PPO",
        param_space=ppo_config,
        run_config=tune.RunConfig(
            name="halfcheetah_ppo_finetune",
            storage_path=ppo_checkpoint_dir,
            stop={train_metric: 2000.0, "time_total_s": 1800},
            checkpoint_config=tune.CheckpointConfig(
                checkpoint_frequency=5,
                checkpoint_at_end=True,
                num_to_keep=5,
                checkpoint_score_attribute=train_metric,
                checkpoint_score_order="max",
            ),
            callbacks=[WandbLoggerCallback(project="halfcheetah-ppo-finetune", log_config=True)],
            verbose=2,
        ),
    )

    ppo_results = ppo_tuner.fit()
    best_ppo = ppo_results.get_best_result(train_metric, mode="max")

    print("\n===================================================")
    print("🔥 PPO Fine-tuning Complete!")
    print("Best checkpoint:", best_ppo.checkpoint.path)
    print("Best Reward:", best_ppo.metrics.get(train_metric, "N/A"))
    print("===================================================\n")
