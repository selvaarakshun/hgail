import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th
import carla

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
CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000
MAX_STEPS = 2000


def json_safe(value):
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def load_policy():
    install_gym_rng_compatibility()

    print("Loading checkpoint:", CHECKPOINT)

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
    print(
        "Distribution:",
        checkpoint["policy_init_kwargs"]["distribution_entry_point"],
    )

    return policy


def create_environment():
    obs_configs = get_obs_configs(rgb=True)
    wrapper_configs = get_env_wrapper_configs(rgb=True)

    # Match the original evaluate_agent.py configuration.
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
    if not CHECKPOINT.exists():
        raise FileNotFoundError(CHECKPOINT)

    output_dir = (
        Path("outputs/evaluation")
        / f"original_route{ROUTE_ID}_{datetime.now():%Y%m%d_%H%M%S}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    policy = load_policy()
    env = None

    results = {
        "checkpoint": str(CHECKPOINT),
        "route_id": ROUTE_ID,
        "evaluation_path": "original_raw_leaderboard",
        "terminal_eval_mode": False,
        "weather_group": "train",
        "routes_file": "eval_routes.xml",
        "steps": 0,
        "completed": False,
        "total_reward": 0.0,
        "trajectory": [],
        "terminal_debug": None,
    }

    start_time = time.time()

    try:
        env, wrapper_configs = create_environment()

        print("Available tasks:", env.num_tasks)
        print("Selected route:", ROUTE_ID)
        print("Selected task:", env._all_tasks[ROUTE_ID])

        env.set_task_idx(ROUTE_ID)

        # Important: use the original evaluator's raw reset.
        raw_obs = env.reset()

        ego_vehicle = env._ev_handler.ego_vehicles["hero"]

        print("Environment reset complete.")
        print("Terminal eval mode:", ego_vehicle._terminal._eval_mode
              if hasattr(ego_vehicle, "_terminal") else
              "Inspect terminal instance through handler")

        for step in range(1, MAX_STEPS + 1):

            # Same observation-processing path as evaluate_agent.py.
            obs = raw_obs["hero"]

            obs = RlBirdviewWrapper.process_obs(
                obs,
                wrapper_configs["input_states"],
            )

            obs_batch = {
                key: np.ascontiguousarray(value[None, ...])
                for key, value in obs.items()
            }

            with th.no_grad():
                actions, values, log_probs, mu, sigma, features, fake_birdview = (
                    policy.forward(
                        obs_batch,
                        deterministic=True,
                    )
                )

            acc, steer = actions[0].astype(np.float64)

            # Same control construction as the original evaluator.
            control = carla.VehicleControl(
                throttle=float(acc),
                steer=float(steer),
            )

            transform = ego_vehicle.vehicle.get_transform()
            velocity = ego_vehicle.vehicle.get_velocity()

            speed = float(
                np.sqrt(
                    velocity.x ** 2 +
                    velocity.y ** 2
                )
            )

            # Raw LeaderboardEnv step, not wrapper.step().
            raw_obs, reward_dict, done_dict, info_dict = env.step(
                {"hero": control}
            )

            reward = float(reward_dict["hero"])
            done = bool(done_dict["hero"])
            info = info_dict["hero"]

            route_completion = info.get("route_completion", {})
            route_completed = bool(
                route_completion.get("is_route_completed", False)
            )

            route_distance = route_completion.get(
                "route_completed_in_m"
            )

            terminal_debug = info.get("terminal_debug")

            results["steps"] = step
            results["total_reward"] += reward
            results["completed"] = route_completed

            results["trajectory"].append({
                "step": step,
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "z": float(transform.location.z),
                "yaw": float(transform.rotation.yaw),
                "speed": speed,
                "acceleration": float(acc),
                "steering": float(steer),
                "reward": reward,
                "done": done,
                "route_completed": route_completed,
                "route_distance": json_safe(route_distance),
            })

            if terminal_debug is not None:
                results["terminal_debug"] = json_safe(
                    terminal_debug
                )

            if step % 10 == 0 or done or route_completed:
                print(
                    f"Step {step:4d} | "
                    f"Reward {reward:8.3f} | "
                    f"Speed {speed:6.2f} m/s | "
                    f"Throttle {acc:.3f} | "
                    f"Steer {steer:.3f} | "
                    f"Done {done} | "
                    f"Route completed {route_completed}"
                )

                if terminal_debug is not None:
                    print(
                        "Terminal debug:",
                        json_safe(terminal_debug),
                    )

            if done or route_completed:
                break

        results["elapsed_seconds"] = time.time() - start_time

    finally:
        if env is not None:
            env.close()
            print("Environment closed.")

    report_path = output_dir / "evaluation.json"

    with report_path.open("w") as file:
        json.dump(results, file, indent=2)

    print("\n========== ORIGINAL-PATH EVALUATION ==========")
    print("Route:", ROUTE_ID)
    print("Steps:", results["steps"])
    print("Completed:", results["completed"])
    print("Total reward:", results["total_reward"])
    print("Terminal debug:", results["terminal_debug"])
    print("Elapsed seconds:", results["elapsed_seconds"])
    print("Report:", report_path)


if __name__ == "__main__":
    main()
