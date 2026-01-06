"""Convert Minari Atari Breakout episodes to RLlib SingleAgentEpisode format."""

import os
from pathlib import Path
from collections import defaultdict, deque
from typing import List, Tuple

import cv2
import gymnasium as gym
import minari
import numpy as np
import ray
from gymnasium.spaces import Box
from ray.rllib.env.single_agent_episode import SingleAgentEpisode
import msgpack
import msgpack_numpy as mnp

mnp.patch()


def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """Preprocess a raw Atari frame to (84, 84) grayscale normalized to [0, 1]."""
    if not isinstance(frame, np.ndarray):
        frame = np.array(frame)

    if frame.ndim == 3 and frame.shape[-1] == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)

    frame = cv2.resize(frame, (84, 84), interpolation=cv2.INTER_AREA)
    return frame.astype(np.float32) / 255.0


def convert_episode(
    ep_id: int,
    episode: "minari.minari_dataset.Episode",
    observation_space: Box,
    action_space: gym.Space,
    reward_clip: bool = False,
) -> Tuple[str, dict]:
    """Convert a single Minari episode to a packed SingleAgentEpisode."""
    obs_raw = episode.observations
    acts = episode.actions
    rews = episode.rewards
    terms = episode.terminations
    truncs = episode.truncations

    T = len(acts)
    frame_stack: deque = deque(maxlen=4)

    first_frame = preprocess_frame(obs_raw[0])
    for _ in range(4):
        frame_stack.append(first_frame)

    stacked_obs: List[np.ndarray] = []
    stacked_obs.append(np.stack(frame_stack, axis=0))

    for t in range(1, T + 1):
        frame = preprocess_frame(obs_raw[t])
        frame_stack.append(frame)
        stacked_obs.append(np.stack(frame_stack, axis=0))

    terminated_flag = bool(terms[-1]) if len(terms) > 0 else False
    truncated_flag = bool(truncs[-1]) if len(truncs) > 0 else False

    if reward_clip:
        rewards = [float(np.clip(r, -1.0, 1.0)) for r in rews]
    else:
        rewards = [float(r) for r in rews]

    rl_episode = SingleAgentEpisode(
        id_=str(ep_id),
        agent_id="default_agent",
        module_id="default_policy",
        observations=stacked_obs,
        observation_space=observation_space,
        action_space=action_space,
        actions=[int(a) for a in acts],
        rewards=rewards,
        t_started=0,
        len_lookback_buffer=0,
        terminated=terminated_flag,
        truncated=truncated_flag,
        extra_model_outputs=defaultdict(list),
    )

    serialized_ep = msgpack.packb(rl_episode.get_state(), default=mnp.encode)
    return str(ep_id), {"item": serialized_ep}


def main() -> None:
    """Entry point for conversion."""
    DATASET_ID = "atari/breakout/expert-v0"
    BATCH_SIZE = 100
    OUTPUT_DIR = "docs_rllib_offline_breakout_stacked/breakout-v5"

    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)
    ray.init(ignore_reinit_error=True)

    print(f"Loading Minari dataset '{DATASET_ID}'...")
    dataset = minari.load_dataset(DATASET_ID, download=True)

    observation_space = Box(
        low=0.0,
        high=1.0,
        shape=(4, 84, 84),
        dtype=np.float32,
    )
    action_space = gym.spaces.Discrete(4)

    batch_buffer: List[Tuple[str, dict]] = []
    total_episodes = 0
    file_index = 0

    print("Start converting episodes with 4-frame stacking and normalisation...")
    for ep_id, episode in enumerate(dataset.iterate_episodes()):
        episode_id, serialized_row = convert_episode(
            ep_id,
            episode,
            observation_space,
            action_space,
            reward_clip=False,
        )
        batch_buffer.append(serialized_row)
        total_episodes += 1

        if len(batch_buffer) >= BATCH_SIZE:
            ds = ray.data.from_items(batch_buffer)
            batch_path = os.path.join(OUTPUT_DIR, f"batch_{file_index:04d}")
            ds.write_parquet(batch_path)
            print(f"Saved batch {file_index:04d}: {len(batch_buffer)} episodes to {batch_path}")
            batch_buffer.clear()
            file_index += 1

    if batch_buffer:
        ds = ray.data.from_items(batch_buffer)
        batch_path = os.path.join(OUTPUT_DIR, f"batch_{file_index:04d}")
        ds.write_parquet(batch_path)
        print(f"Saved batch {file_index:04d}: {len(batch_buffer)} episodes to {batch_path}")
        batch_buffer.clear()
        file_index += 1

    print(f"\nFinished converting {total_episodes} episodes. Files written to '{OUTPUT_DIR}'.")


if __name__ == "__main__":
    main()
