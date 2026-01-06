import os
import argparse
from pathlib import Path

os.environ["RAY_DEFAULT_OBJECT_STORE_MEMORY_PROPORTION"] = "0.7"

from ray.rllib.algorithms.ppo import PPOConfig
from ray.rllib.core.rl_module.default_model_config import DefaultModelConfig
import wandb

best_checkpoint = "/workspace/basic_code_semina_01/hanbat/RL_03/checkpoints/expert_ppo/halfcheetah_expert_ppo/PPO_HalfCheetah-v5_9d125_00000_0_2025-12-07_12-38-20/checkpoint_000026"
REWARD_THRESHOLD = 1000.0

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Record expert data from PPO checkpoint")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=best_checkpoint,
        help="Path to expert PPO checkpoint",
    )
    parser.add_argument(
        "--reward-threshold",
        type=float,
        default=REWARD_THRESHOLD,
        help=f"Minimum reward threshold for recording episodes (default: {REWARD_THRESHOLD})",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=10,
        help="Number of evaluation iterations (default: 10)",
    )
    parser.add_argument(
        "--episodes-per-iteration",
        type=int,
        default=50,
        help="Episodes per iteration (default: 50)",
    )
    args = parser.parse_args()

    script_dir = Path(__file__).parent
    data_path = (script_dir / "docs_rllib_offline_halfcheetah" / "halfcheetah-v5").as_posix()

    print("=" * 60)
    print("HalfCheetah Expert Data Recording (Filtered)")
    print("=" * 60)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Reward threshold: {args.reward_threshold}")
    print(f"Output path: {data_path}")
    print("=" * 60 + "\n")

    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    config = (
        PPOConfig()
        .environment(env="HalfCheetah-v5")
        .debugging(seed=42)
        .env_runners(
            num_env_runners=8,
            num_envs_per_env_runner=16,
            batch_mode="complete_episodes",
        )
        .learners(
            num_learners=4,
            num_gpus_per_learner=1,
        )
        .evaluation(
            evaluation_num_env_runners=2,
            evaluation_duration=args.episodes_per_iteration,
            evaluation_duration_unit="episodes",
            evaluation_config={
                "output": data_path,
                "output_write_episodes": True,
                "output_max_rows_per_file": 10,
            }
        )
        .rl_module(
            model_config=DefaultModelConfig(
                fcnet_hiddens=[256, 256],
                fcnet_activation="tanh",
                vf_share_layers=True,
            ),
        )
        .offline_data(
            output=data_path,
            output_write_episodes=True,
            output_max_rows_per_file=10,
        )
    )

    algo = config.build()
    algo.restore_from_path(args.checkpoint)

    wandb.init(
        project="halfcheetah-record-expert",
        name="expert-data-recording-filtered",
        config={
            "env": "HalfCheetah-v5",
            "checkpoint": args.checkpoint,
            "reward_threshold": args.reward_threshold,
            "seed": 42,
        }
    )

    successful_iterations = 0
    total_episodes_recorded = 0

    print("Start recording (only successful episodes)...")
    print(f"Recording episodes with reward >= {args.reward_threshold}\n")

    for i in range(args.num_iterations):
        print(f"Iteration {i + 1}/{args.num_iterations}")
        eval_results = algo.evaluate()
        
        if "evaluation" in eval_results:
            eval_data = eval_results["evaluation"]
            env_runner_data = eval_data.get("env_runners", eval_data)
            episode_return = env_runner_data.get("episode_return_mean", 0)
            episode_returns = env_runner_data.get("episode_returns", [])
            
            print(f"  Episode return mean: {episode_return:.2f}")
            
            if episode_returns:
                successful_episodes = sum(1 for r in episode_returns if r >= args.reward_threshold)
                total_episodes = len(episode_returns)
                print(f"  Successful episodes (>= {args.reward_threshold}): {successful_episodes}/{total_episodes}")
                total_episodes_recorded += successful_episodes
            else:
                if episode_return >= args.reward_threshold:
                    successful_iterations += 1
                    print(f"  ✅ Above threshold - episodes recorded")
                else:
                    print(f"  ❌ Below threshold - episodes skipped")
            
            wandb.log({
                "iteration": i + 1,
                "episode_return_mean": episode_return,
                "episode_len_mean": env_runner_data.get("episode_len_mean", 0),
                "reward_threshold": args.reward_threshold,
                "above_threshold": 1 if episode_return >= args.reward_threshold else 0,
            })

    wandb.finish()
    algo.stop()

    print("\n" + "=" * 60)
    print("Recording Complete!")
    print(f"Total successful episodes recorded: {total_episodes_recorded}")
    print(f"Data saved to: {data_path}")
    print("=" * 60)
