import time
import json
import carla
import numpy as np
import pandas as pd

from PIL import Image
from pathlib import Path

from carla_gym.envs import LeaderboardEnv
from carla_gym.core.task_actor.scenario_actor.agents.constant_speed_agent import ConstantSpeedAgent
from rl_train import get_obs_configs, get_env_wrapper_configs
from rl_birdview.utils.rl_birdview_wrapper import RlBirdviewWrapper

OUTPUT = Path("gail_experts")
ROUTES = range(10)
MAX_STEPS = 10000

reward_configs = {
    "hero": {
        "entry_point": "reward.valeo_action:ValeoAction",
        "kwargs": {}
    }
}

terminal_configs = {
    "hero": {
        "entry_point": "terminal.valeo_no_det_px:ValeoNoDetPx",
        "kwargs": {}
    }
}

env_configs = {
    "carla_map": "Town01",
    "weather_group": "dynamic_1.0",
    "routes_group": "train"
}

def collect_route(env, route_id, wrapper_configs):
    episode_dir = OUTPUT / f"route_{route_id:02d}" / "ep_00"
    json_path = episode_dir / "episode.json"

    if json_path.exists():
        print(f"Route {route_id}: already completed. Skipping.")
        return "skipped", 0

    if episode_dir.exists():
        print(f"Route {route_id}: incomplete directory already exists.")
        print("Move or remove it before retrying this route.")
        return "incomplete-existing", 0

    print(f"\n{'='*55}")
    print(f"STARTING ROUTE {route_id}")
    print(f"{'='*55}")

    for folder in [
        "birdview_masks", "central_rgb", "left_rgb", "right_rgb"
    ]:
        (episode_dir / folder).mkdir(parents=True, exist_ok=True)

    metrics = [
        "control", "vel_xy", "linear_speed", "vec",
        "traj", "cmd", "command", "state"
    ]

    data = {key: [] for key in metrics}
    data["done"] = []
    data["actions"] = []

    try:
        env.set_task_idx(route_id)
        obs = env.reset()

        agent = ConstantSpeedAgent(
            env._ev_handler.ego_vehicles["hero"], None, 6.0
        )

        completed = False
        steps = 0
        start = time.time()

        while steps < MAX_STEPS:
            raw_obs = obs["hero"]

            processed = RlBirdviewWrapper.process_obs(
                raw_obs, wrapper_configs["input_states"]
            )

            for key in metrics:
                data[key].append(processed[key])

            data["done"].append([int(completed)])

            action = agent.get_action()

            control = carla.VehicleControl(
                throttle=float(action[0]),
                steer=float(action[1]),
                brake=float(action[2])
            )

            data["actions"].append([
                control.throttle, control.steer
            ])

            birdview = raw_obs["birdview"]["masks"]
            mask = np.transpose(
                birdview[:3], (1, 2, 0)
            ).astype(np.uint8)

            Image.fromarray(mask).save(
                episode_dir / "birdview_masks" /
                f"{steps:04d}_00.png"
            )

            for key in ["central_rgb", "left_rgb", "right_rgb"]:
                image = np.transpose(
                    processed[key], (1, 2, 0)
                ).astype(np.uint8)

                Image.fromarray(image).save(
                    episode_dir / key / f"{steps:04d}.png"
                )

            obs, reward, done, info = env.step({"hero": control})

            completed = bool(
                info["hero"]["route_completion"]["is_route_completed"]
            )

            steps += 1

            if completed:
                print(f"Route {route_id} completed!")
                break

            if done["hero"]:
                print(f"Route {route_id} terminated before completion.")
                break

            if steps % 250 == 0:
                elapsed = time.time() - start
                print(
                    f"Route {route_id} | Steps: {steps} "
                    f"| Elapsed: {elapsed:.1f}s"
                )

        elapsed = time.time() - start

        if not completed:
            print(f"Route {route_id} FAILED.")
            print(f"Steps: {steps} | Time: {elapsed:.1f}s")
            return "failed", steps

        pd.DataFrame(data).to_json(json_path)

        print(f"Route {route_id} SAVED.")
        print(f"Samples: {steps}")
        print(f"Time: {elapsed:.1f}s")
        print(f"Location: {episode_dir}")

        return "success", steps

    except Exception as exc:
        print(f"Route {route_id} ERROR: {type(exc).__name__}: {exc}")
        return "error", 0


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)

    obs_configs = get_obs_configs(rgb=True)
    wrapper_configs = get_env_wrapper_configs(rgb=True)

    env = LeaderboardEnv(
        obs_configs=obs_configs,
        reward_configs=reward_configs,
        terminal_configs=terminal_configs,
        host="localhost",
        port=2000,
        seed=2021,
        no_rendering=False,
        **env_configs
    )

    results = []

    try:
        print("Number of environment tasks:", env.num_tasks)

        for route_id in ROUTES:
            status, samples = collect_route(
                env, route_id, wrapper_configs
            )
            results.append({
                "route": route_id,
                "status": status,
                "samples": samples
            })

            print("\nCURRENT COLLECTION SUMMARY")
            for result in results:
                print(result)

    finally:
        env.close()
        print("\nEnvironment closed.")

    print("\nFINAL COLLECTION SUMMARY")
    print(json.dumps(results, indent=2))

    total = sum(r["samples"] for r in results)
    successful = sum(r["status"] == "success" for r in results)

    print(f"\nSuccessful routes: {successful}/10")
    print(f"Total samples collected this run: {total}")


if __name__ == "__main__":
    main()
