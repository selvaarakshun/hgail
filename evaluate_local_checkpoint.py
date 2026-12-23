import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch as th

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
MAX_STEPS = 2000

CARLA_HOST = "127.0.0.1"
CARLA_PORT = 2000


def json_safe(value):
    """Convert nested NumPy values into JSON-compatible values."""

    if isinstance(value, dict):
        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    return repr(value)


def load_policy():

    print("\n========== LOADING POLICY ==========")

    install_gym_rng_compatibility()

    checkpoint = th.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    policy = PpoPolicy(
        **checkpoint["policy_init_kwargs"]
    )

    policy.load_state_dict(
        checkpoint["policy_state_dict"],
        strict=True,
    )

    policy = policy.to(policy.device)
    policy.eval()

    print(
        "Policy parameter device:",
        next(policy.parameters()).device,
    )

    print("Checkpoint:", CHECKPOINT)
    print("Training timesteps:", checkpoint["num_timesteps"])
    print("Training updates:", checkpoint["update_count"])
    print("Policy device:", policy.device)

    return policy, checkpoint


def create_environment():

    print("\n========== CREATING TOWN01 ENVIRONMENT ==========")

    obs_configs = get_obs_configs(rgb=True)
    wrapper_configs = get_env_wrapper_configs(rgb=True)

    raw_env = LeaderboardEnv(
        obs_configs=obs_configs,
        reward_configs=reward_configs,
        terminal_configs=terminal_configs,
        host=CARLA_HOST,
        port=CARLA_PORT,
        seed=2021,
        no_rendering=False,
        carla_map="Town01",
        weather_group="simple",
        routes_group="train",
        routes_file="eval_routes.xml",
    )

    env = RlBirdviewWrapper(
        raw_env,
        **wrapper_configs,
        env_id="local_eval_route0",
        resume=False,
    )

    env.eval_mode = True
    env.env.set_task_idx(ROUTE_ID)

    print("Map: Town01")
    print("Route ID:", ROUTE_ID)
    print("Available tasks:", env.env.num_tasks)

    return env


def main():

    if not CHECKPOINT.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {CHECKPOINT}"
        )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_dir = (
        Path("outputs/evaluation")
        / f"update8_town01_route{ROUTE_ID}_{timestamp}"
    )

    output_dir.mkdir(parents=True, exist_ok=False)

    policy = None
    checkpoint = None
    env = None

    results = {
        "checkpoint": str(CHECKPOINT),
        "map": "Town01",
        "route_id": ROUTE_ID,
        "max_steps": MAX_STEPS,
        "steps": 0,
        "total_reward": 0.0,
        "route_completed": False,
        "route_completed_in_m": None,
        "terminated": False,
        "termination_reason": None,
        "terminal_debug": None,
        "last_info": None,
        "trajectory": [],
    }

    start_time = time.time()

    try:

        policy, checkpoint = load_policy()

        results["training_timesteps"] = int(
            checkpoint["num_timesteps"]
        )

        results["training_updates"] = int(
            checkpoint["update_count"]
        )

        env = create_environment()

        print("\n========== RESETTING ROUTE ==========")

        obs = env.reset()

        print(
            "Initial observation keys:",
            list(obs.keys()),
        )

        print("\n========== RUNNING DETERMINISTIC POLICY ==========")

        for step in range(1, MAX_STEPS + 1):

            # Ensure every array is contiguous before Torch conversion.
            obs_batch = {
                key: np.ascontiguousarray(
                    value[None, ...]
                )
                for key, value in obs.items()
            }

            with th.no_grad():

                actions, values, log_probs, _, _, _, _ = (
                    policy.forward(
                        obs_batch,
                        deterministic=True,
                    )
                )

            action = actions[0]

            obs, reward, done, info = env.step(action)

            results["steps"] = step
            results["total_reward"] += float(reward)

            # Preserve the full final environment information.
            results["last_info"] = json_safe(info)

            route_info = info.get("route_completion", {})

            results["route_completed"] = bool(
                route_info.get(
                    "is_route_completed",
                    False,
                )
            )

            distance = route_info.get(
                "route_completed_in_m"
            )

            if distance is not None:
                results["route_completed_in_m"] = float(
                    distance
                )

            ego = env.env._ev_handler.ego_vehicles["hero"]

            transform = ego.vehicle.get_transform()

            velocity = ego.vehicle.get_velocity()

            speed = float(
                np.sqrt(
                    velocity.x ** 2
                    + velocity.y ** 2
                    + velocity.z ** 2
                )
            )

            step_record = {
                "step": step,
                "x": float(transform.location.x),
                "y": float(transform.location.y),
                "z": float(transform.location.z),
                "yaw": float(transform.rotation.yaw),
                "speed_mps": speed,
                "throttle": float(action[0]),
                "steer": float(action[1]),
                "reward": float(reward),
            }

            results["trajectory"].append(step_record)

            if step % 10 == 0 or done:

                terminal_debug = info.get(
                    "terminal_debug",
                    {},
                )

                debug_texts = terminal_debug.get(
                    "debug_texts",
                    [],
                )

                print(
                    f"Step {step:4d} | "
                    f"Reward {float(reward):8.3f} | "
                    f"Speed {speed:6.2f} m/s | "
                    f"Throttle {action[0]:.3f} | "
                    f"Steer {action[1]:.3f}"
                )

                if debug_texts:
                    for message in debug_texts:
                        print("  TERMINAL:", message)

            if results["route_completed"]:

                results["termination_reason"] = (
                    "route_completed"
                )

                break

            if done:

                results["terminated"] = True

                terminal_debug = info.get(
                    "terminal_debug",
                    {},
                )

                results["terminal_debug"] = json_safe(
                    terminal_debug
                )

                results["termination_reason"] = (
                    "environment_done"
                )

                break

        else:

            results["termination_reason"] = (
                "maximum_steps_reached"
            )

    except Exception as exc:

        results["termination_reason"] = "exception"
        results["error"] = repr(exc)

        raise

    finally:

        results["elapsed_seconds"] = round(
            time.time() - start_time,
            2,
        )

        if env is not None:

            try:
                env.close()
                print("\nEnvironment closed.")

            except Exception as close_error:
                print(
                    "Environment cleanup warning:",
                    close_error,
                )

        report_path = output_dir / "evaluation.json"

        with report_path.open("w") as file:
            json.dump(
                json_safe(results),
                file,
                indent=2,
            )

        print("\n========== EVALUATION SUMMARY ==========")

        print("Route:", ROUTE_ID)
        print("Steps:", results["steps"])
        print("Completed:", results["route_completed"])

        print(
            "Route distance:",
            results["route_completed_in_m"],
        )

        print("Termination:", results["termination_reason"])

        print(
            "Terminal debug:",
            results["terminal_debug"],
        )

        print(
            "Total reward:",
            round(results["total_reward"], 3),
        )

        print(
            "Elapsed seconds:",
            results["elapsed_seconds"],
        )

        print("Report:", report_path)


if __name__ == "__main__":
    main()
