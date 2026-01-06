from ray import tune
from ray.rllib.algorithms.bc import BCConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
from ray.rllib.utils.metrics import (
    ENV_RUNNER_RESULTS,
    EVALUATION_RESULTS,
    EPISODE_RETURN_MEAN,
)
from ray.air.integrations.wandb import WandbLoggerCallback
from pathlib import Path
import os

script_dir = Path(__file__).parent
data_path = (script_dir / "docs_rllib_offline_halfcheetah" / "halfcheetah-v5").resolve().as_posix()
checkpoint_storage_path = (script_dir / "checkpoints" / "bc_halfcheetah").resolve().as_posix()

print(f"Using offline data from: {data_path}")
print(f"Data exists: {os.path.exists(data_path)}")
print(f"Checkpoint storage: {checkpoint_storage_path}")

config = (
    BCConfig()
    .environment(env="HalfCheetah-v5")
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
    .rl_module(
        model_config=DefaultModelConfig(
            fcnet_hiddens=[256, 256],
            fcnet_activation="tanh",
        )
    )
    .offline_data(
        input_=[data_path],
        input_read_episodes=True,
        input_read_batch_size=512,
        map_batches_kwargs={
            "concurrency": 2,
            "num_cpus": 1,
        },
        iter_batches_kwargs={
            "prefetch_batches": 2,
            "local_shuffle_buffer_size": None,
        },
        dataset_num_iters_per_learner=1,
    )
    .evaluation(
        evaluation_interval=1,
        evaluation_num_env_runners=1,
        evaluation_duration=5,
        evaluation_parallel_to_training=True,
    )
)

metric = f"{EVALUATION_RESULTS}/{ENV_RUNNER_RESULTS}/{EPISODE_RETURN_MEAN}"

tuner = tune.Tuner(
    "BC",
    param_space=config,
    run_config=tune.RunConfig(
        name="halfcheetah_offline_bc",
        storage_path=checkpoint_storage_path,
        stop={
            metric: 2000.0,
            "timesteps_total": 500000,
            "time_total_s": 10800,
        },
        checkpoint_config=tune.CheckpointConfig(
            checkpoint_frequency=10,
            checkpoint_at_end=True,
            num_to_keep=5,
            checkpoint_score_attribute=metric,
            checkpoint_score_order="max",
        ),
        verbose=2,
        callbacks=[
            WandbLoggerCallback(
                project="halfcheetah-bc",
                log_config=True,
                save_checkpoints=True,
            )
        ],
    ),
)

results = tuner.fit()

try:
    best_result = results.get_best_result(metric=metric, mode="max")
    
    if best_result.checkpoint is None:
        raise ValueError("Best result has no checkpoint")
    best_checkpoint = best_result.checkpoint.path
    
    best_reward = 'N/A'
    if hasattr(best_result, 'metrics'):
        best_reward = best_result.metrics.get(metric, 'N/A')
        
        if best_reward == 'N/A':
            available_metrics = list(best_result.metrics.keys())
            print(f"   Available metrics: {available_metrics[:10]}...")
            
            for metric_key in available_metrics:
                if 'episode_return_mean' in metric_key.lower() or 'reward' in metric_key.lower():
                    best_reward = best_result.metrics.get(metric_key, 'N/A')
                    if best_reward != 'N/A':
                        print(f"   Found reward metric: {metric_key} = {best_reward}")
                        break
    
    if best_reward == 'N/A' and hasattr(best_result, 'metrics_dataframe'):
        try:
            df = best_result.metrics_dataframe
            if metric in df.columns:
                best_reward = df[metric].max()
                print(f"   Found reward from metrics_dataframe: {best_reward}")
        except Exception as e:
            print(f"   Could not get reward from metrics_dataframe: {e}")
    
    if best_checkpoint is None:
        raise ValueError("Best checkpoint path is None")
    
    checkpoint_path = Path(best_checkpoint)
    if not checkpoint_path.exists():
        print(f"\n⚠️  WARNING: Best checkpoint path does not exist: {best_checkpoint}")
        print("   Searching for available checkpoints...")
        
        storage_path = Path(checkpoint_storage_path)
        if storage_path.exists():
            all_checkpoints = []
            for trial_dir in storage_path.rglob("*"):
                if trial_dir.is_dir() and "checkpoint_" in trial_dir.name:
                    all_checkpoints.append(trial_dir)
            
            if all_checkpoints:
                latest_checkpoint = max(all_checkpoints, key=lambda x: x.stat().st_mtime)
                best_checkpoint = str(latest_checkpoint)
                print(f"   Using latest available checkpoint: {best_checkpoint}")
            else:
                print(f"   ⚠️  No checkpoints found in {storage_path}")
        else:
            print(f"   ⚠️  Storage path does not exist: {storage_path}")
    
    print(f"\n{'='*60}")
    print(f"✅ HalfCheetah BC Training Complete!")
    print(f"{'='*60}")
    print(f"🏆 Best Checkpoint: {best_checkpoint}")
    print(f"🏆 Best Reward: {best_reward}")
    print(f"{'='*60}")
    
except Exception as e:
    print(f"\n❌ ERROR: Failed to get best checkpoint")
    print(f"   Error: {e}")
    import traceback
    traceback.print_exc()
    print("\n⚠️  Using latest checkpoint instead...")
    try:
        latest_result = results.get_dataframe().iloc[-1]
        print(f"   Latest iteration: {latest_result.get('training_iteration', 'N/A')}")
        print(f"   Latest reward: {latest_result.get(metric, 'N/A')}")
    except Exception as e2:
        print(f"   Could not retrieve checkpoint information: {e2}")
