import rl_train as r
import numpy as np
import time

rgb = r.FAKE_BIRDVIEW or r.RGB_GAIL
obs_cfg = r.get_obs_configs(rgb)
wrapper_cfg = r.get_env_wrapper_configs(rgb)

config = {
    "host": "127.0.0.1",
    "port": 2003,
    "carla_map": "Town01"
}

env = r.env_maker(1, config, obs_cfg, wrapper_cfg, rendering=rgb)
env.n_epoch = 0
env.num_timesteps = 0
env.ep_count = 0

try:
    obs = env.reset()
    print("RESET OK")

    total_reward = 0.0
    start = time.time()

    for i in range(50):
        action = np.array([0.25, 0.0], dtype=np.float32)
        obs, reward, done, info = env.step(action)

        total_reward += float(reward)
        env.num_timesteps += 1

        if i % 10 == 0:
            print("Step:", i + 1,
                  "Reward:", float(reward),
                  "Speed:", obs["linear_speed"],
                  "Done:", done)

        if done:
            print("Episode ended at:", i + 1)
            break

    print("ROLLOUT FINISHED")
    print("Steps:", i + 1)
    print("Total reward:", total_reward)
    print("Elapsed:", round(time.time() - start, 2))

finally:
    env.close()
