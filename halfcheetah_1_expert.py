from pathlib import Path
from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EVALUATION_RESULTS,
    EPISODE_RETURN_MEAN,
)
from ray import tune
from ray.air.integrations.wandb import WandbLoggerCallback

script_dir = Path(__file__).parent
checkpoint_storage_path = (script_dir / "checkpoints" / "expert_ppo" / "halfcheetah_expert_ppo").as_posix()

config = (
    PPOConfig()
    .environment("HalfCheetah-v5")
    .debugging(seed=42)
    .env_runners(
        num_env_runners=8,
        num_envs_per_env_runner=32,
        batch_mode="truncate_episodes",
        observation_filter="MeanStdFilter",
        create_env_on_local_worker=True,
    )
    .learners(
        num_learners=4,
        num_gpus_per_learner=1,
    )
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
    .evaluation(
        evaluation_interval=5,
        evaluation_num_env_runners=1,
        evaluation_duration=10,
        evaluation_duration_unit="episodes",
    )
    .rl_module(
        model_config=DefaultModelConfig(
            fcnet_hiddens=[256, 256],
            fcnet_activation="tanh",
            vf_share_layers=True,
        ),
    )
)

train_metric = f"{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"
eval_metric = f"{EVALUATION_RESULTS}/{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"

tuner = tune.Tuner(
    "PPO",
    param_space=config,
    run_config=tune.RunConfig(
        storage_path=(script_dir / "checkpoints" / "expert_ppo").as_posix(),
        stop={
            train_metric: 2000.0,
            "time_total_s": 5400,
        },
        name="halfcheetah_expert_ppo",
        verbose=2,
        checkpoint_config=tune.CheckpointConfig(
            checkpoint_frequency=10,
            checkpoint_at_end=True,
            num_to_keep=5,
            checkpoint_score_attribute=train_metric,
            checkpoint_score_order="max",
        ),
        callbacks=[
            WandbLoggerCallback(
                project="halfcheetah-expert-ppo",
                log_config=True,
                save_checkpoints=True,
            )
        ],
    ),
)

results = tuner.fit()

try:
    best_result = results.get_best_result(metric=train_metric, mode="max")
    if best_result.checkpoint is None:
        raise ValueError("Best result has no checkpoint")
    best_checkpoint = best_result.checkpoint.path
    best_reward = best_result.metrics.get(train_metric, 'N/A')
    
    print(f"\n{'='*60}")
    print(f"✅ HalfCheetah Expert PPO Training Complete!")
    print(f"{'='*60}")
    print(f"🏆 Best Checkpoint: {best_checkpoint}")
    print(f"🏆 Best Reward: {best_reward}")
    print(f"{'='*60}")
    print("\n💡 다음 단계: halfcheetah_2_record.py 실행")
    print(f"   python halfcheetah_2_record.py")
    print(f"   (체크포인트 경로를 파일 내 best_checkpoint 변수에 설정)")
except Exception as e:
    print(f"\n❌ ERROR: Failed to get best checkpoint")
    print(f"   Error: {e}")
    print("\n⚠️  Using latest checkpoint instead...")
    try:
        latest_result = results.get_dataframe().iloc[-1]
        print(f"   Latest iteration: {latest_result.get('training_iteration', 'N/A')}")
        print(f"   Latest reward: {latest_result.get(train_metric, 'N/A')}")
    except:
        print("   Could not retrieve checkpoint information.")
