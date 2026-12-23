import csv
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th
import carla
from PIL import Image

from rl_birdview.models.ppo_policy import PpoPolicy
from rl_birdview.utils.gym_rng_compat import (
    install_gym_rng_compatibility,
)
from rl_birdview.utils.rl_birdview_wrapper import RlBirdviewWrapper

from carla_gym.envs import LeaderboardEnv
from rl_train import (
    get_obs_configs,
    get_env_wrapper_configs,
    reward_configs,
    terminal_configs,
)


CHECKPOINT = Path(
    "outputs/checkpoint_backups/hgail_16384_update8.pth"
)

ROUTE_ID = 0
MAX_STEPS = 100

CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000

RGB_KEYS = ("central_rgb", "left_rgb", "right_rgb")
CHANNEL_NAMES = ("road", "route", "lane")


def save_image(array, path, is_rgb=False):
    """Save CHW or HWC image data without torchvision scaling."""
    array = np.asarray(array)
    array = np.squeeze(array)

    if array.ndim != 3:
        raise ValueError(
            f"Expected 3D image at {path}, got {array.shape}"
        )

    # Convert CHW to HWC when the first dimension is channels.
    if array.shape[0] in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))

    array = np.nan_to_num(array)
    array = np.clip(array, 0, 255).astype(np.uint8)

    if array.shape[-1] == 1:
        array = array[:, :, 0]

    if is_rgb and array.ndim == 3 and array.shape[-1] >= 3:
        array = array[:, :, :3]

    Image.fromarray(array).save(path)


def load_policy():
    install_gym_rng_compatibility()

    print("Loading policy checkpoint:", CHECKPOINT)

    checkpoint = th.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    policy = PpoPolicy(**checkpoint["policy_init_kwargs"])
    policy.load_state_dict(
        checkpoint["policy_state_dict"],
        strict=True,
    )

    policy.to(policy.device)
    policy.eval()

    print("Policy device:", policy.device)
    print("Training timesteps:", checkpoint["num_timesteps"])
    print("Training updates:", checkpoint["update_count"])

    return policy


def create_environment():
    obs_configs = get_obs_configs(rgb=True)
    wrapper_configs = get_env_wrapper_configs(rgb=True)

    env = LeaderboardEnv(
        obs_configs=obs_configs,
        reward_configs=reward_configs,
        terminal_configs=terminal_configs,
        host=CARLA_HOST,
        port=CARLA_PORT,
        seed=2021,
        no_rendering=False,
        carla_map="Town01",
        weather_group="train",
        routes_group="train",
        routes_file="eval_routes.xml",
    )

    return env, wrapper_configs


def main():
    if not CHECKPOINT.is_file():
        raise FileNotFoundError(CHECKPOINT)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        Path("outputs/live_gan_validation")
        / f"route{ROUTE_ID}_{timestamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    policy = load_policy()
    env = None

    channel_abs_error = np.zeros(3, dtype=np.float64)
    channel_pixel_count = np.zeros(3, dtype=np.int64)
    frame_records = []

    start_time = time.time()

    try:
        env, wrapper_configs = create_environment()

        print("Available tasks:", env.num_tasks)
        print("Selected route:", ROUTE_ID)
        print("Selected task:", env._all_tasks[ROUTE_ID])

        env.set_task_idx(ROUTE_ID)
        raw_obs = env.reset()

        print("CARLA environment reset complete.")
        print("Collecting live generator observations...")

        for step in range(1, MAX_STEPS + 1):
            raw_hero_obs = raw_obs["hero"]

            processed_obs = RlBirdviewWrapper.process_obs(
                raw_hero_obs,
                wrapper_configs["input_states"],
            )

            obs_batch = {
                key: np.ascontiguousarray(value[None, ...])
                for key, value in processed_obs.items()
            }

            with th.no_grad():
                (
                    actions,
                    values,
                    log_probs,
                    mu,
                    sigma,
                    features,
                    fake_birdview,
                ) = policy.forward(
                    obs_batch,
                    deterministic=True,
                )

            # Save the observation and generator prediction from this
            # exact frame, before advancing the simulator.
            actual = np.asarray(processed_obs["birdview"])
            generated = np.asarray(fake_birdview[0])

            if actual.shape != generated.shape:
                raise ValueError(
                    "Birdview shape mismatch: "
                    f"actual={actual.shape}, generated={generated.shape}"
                )

            if actual.ndim != 3 or actual.shape[0] != 3:
                raise ValueError(
                    f"Expected three CHW birdview channels, got {actual.shape}"
                )

            frame_dir = output_dir / f"frame_{step:03d}"
            frame_dir.mkdir(parents=True, exist_ok=True)

            # Camera images use the same processed observations supplied
            # to the generator.
            for key in RGB_KEYS:
                if key in processed_obs:
                    save_image(
                        processed_obs[key],
                        frame_dir / f"{key}.png",
                        is_rgb=True,
                    )

            save_image(
                actual,
                frame_dir / "actual_birdview.png",
            )

            save_image(
                generated,
                frame_dir / "generated_birdview.png",
            )

            # Per-channel absolute error, in the original 0-255 scale.
            abs_error = np.abs(
                actual.astype(np.float64)
                - generated.astype(np.float64)
            )

            for channel in range(3):
                channel_abs_error[channel] += abs_error[channel].sum()
                channel_pixel_count[channel] += abs_error[channel].size

            per_channel_mae = [
                float(abs_error[c].mean())
                for c in range(3)
            ]

            # Preserve the exact command and trajectory values supplied
            # to the policy/generator.
            input_metadata = {
                "step": step,
                "command": np.asarray(
                    processed_obs["cmd"]
                ).tolist(),
                "trajectory": np.asarray(
                    processed_obs["traj"]
                ).tolist(),
                "action": np.asarray(actions[0]).tolist(),
                "channel_mae": dict(
                    zip(CHANNEL_NAMES, per_channel_mae)
                ),
            }

            with open(
                frame_dir / "metadata.json",
                "w",
                encoding="utf-8",
            ) as file:
                json.dump(input_metadata, file, indent=2)

            frame_records.append({
                "step": step,
                "road_mae": per_channel_mae[0],
                "route_mae": per_channel_mae[1],
                "lane_mae": per_channel_mae[2],
            })

            # Preserve the original evaluator's policy action and
            # direct CARLA control construction.
            acc, steer = actions[0].astype(np.float64)

            control = carla.VehicleControl(
                throttle=float(acc),
                steer=float(steer),
            )

            raw_obs, reward_dict, done_dict, info_dict = env.step(
                {"hero": control}
            )

            done = bool(done_dict["hero"])
            info = info_dict["hero"]

            if step % 10 == 0 or done:
                print(
                    f"Step {step:3d} | "
                    f"Road MAE {per_channel_mae[0]:7.3f} | "
                    f"Route MAE {per_channel_mae[1]:7.3f} | "
                    f"Lane MAE {per_channel_mae[2]:7.3f} | "
                    f"Throttle {acc:.3f} | "
                    f"Steer {steer:.3f} | "
                    f"Done {done}"
                )

            if done:
                print("Environment terminated.")
                print("Terminal info:", info.get("terminal_debug"))
                break

    finally:
        if env is not None:
            env.close()
            print("Environment closed.")

    # Save per-frame metrics.
    csv_path = output_dir / "frame_metrics.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "step",
                "road_mae",
                "route_mae",
                "lane_mae",
            ],
        )
        writer.writeheader()
        writer.writerows(frame_records)

    # Dataset-wide MAE: total absolute error / total pixels.
    final_mae = {
        CHANNEL_NAMES[c]: (
            float(channel_abs_error[c] / channel_pixel_count[c])
            if channel_pixel_count[c] else None
        )
        for c in range(3)
    }

    report = {
        "checkpoint": str(CHECKPOINT),
        "route_id": ROUTE_ID,
        "frames_collected": len(frame_records),
        "channel_mae": final_mae,
        "elapsed_seconds": time.time() - start_time,
        "note": (
            "Live CARLA observations. Policy actions were not modified."
        ),
    }

    with open(
        output_dir / "metrics.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(report, file, indent=2)

    print("\n========== LIVE GENERATOR RESULTS ==========")
    print("Frames:", len(frame_records))

    for channel, mae in final_mae.items():
        print(f"{channel.capitalize():6s} MAE: {mae}")

    print("Output:", output_dir)
    print("============================================")


if __name__ == "__main__":
    main()
