
# hGAIL training script
# Smoke-test mode: one Town01 environment, pretrained CGAN, GAIL + PPO.
# Original six-environment W&B training configuration is retained.

from pathlib import Path

import torch as th
import wandb

from carla_gym.envs import EndlessEnv, LeaderboardEnv
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3.common.callbacks import BaseCallback, CallbackList

from rl_birdview.utils.rl_birdview_wrapper import RlBirdviewWrapper
from rl_birdview.models.ppo import PPO
from rl_birdview.models.ppo_policy import PpoPolicy
from rl_birdview.models.discriminator import Discriminator
from rl_birdview.utils.wandb_callback import WandbCallback
from rl_birdview.utils.gym_rng_compat import (
    install_gym_rng_compatibility,
)


# ============================================================
# EXPERIMENT SETTINGS
# ============================================================

FAKE_BIRDVIEW = True
RESUME_LAST_TRAIN = False
RESUME_LOCAL_CHECKPOINT = True

GAIL = True
RGB_GAIL = False
TRAJ_PLOT = False

# True: one-environment integration test
# False: original six-environment training
SMOKE_TEST = True

if RESUME_LAST_TRAIN and RESUME_LOCAL_CHECKPOINT:
    raise ValueError("Select only one resume mode.")


# ============================================================
# LIGHTWEIGHT CALLBACK
# ============================================================

class SmokeTestCallback(BaseCallback):

    def __init__(self):
        super().__init__(verbose=1)

    def _on_step(self) -> bool:
        return True


# ============================================================
# REWARD AND TERMINAL CONFIGURATION
# ============================================================

reward_configs = {
    "hero": {
        "entry_point": "reward.valeo_action:ValeoAction",
        "kwargs": {},
    }
}

terminal_configs = {
    "hero": {
        "entry_point": "terminal.valeo_no_det_px:ValeoNoDetPx",
        "kwargs": {},
    }
}


# ============================================================
# ENVIRONMENT CONFIGURATION
# ============================================================

env_configs = {
    "num_zombie_vehicles": [0, 150],
    "num_zombie_walkers": [0, 300],
    "weather_group": "dynamic_1.0",
}

env_eval_configs = {
    "weather_group": "simple",
    "routes_group": "train",
}


# Original six training servers
multi_env_configs = [
    {"host": "192.168.0.6", "port": 2000, "carla_map": "Town01"},
    {"host": "192.168.0.6", "port": 2002, "carla_map": "Town01"},
    {"host": "192.168.0.6", "port": 2004, "carla_map": "Town01"},
    {"host": "192.168.0.6", "port": 2006, "carla_map": "Town01"},
    {"host": "192.168.0.6", "port": 2008, "carla_map": "Town01"},
    {"host": "192.168.0.6", "port": 2010, "carla_map": "Town01"},
]

multi_env_eval_configs = [
    {"host": "192.168.0.6", "port": 2012, "carla_map": "Town02"},
]


# Active training configuration
if SMOKE_TEST:

    multi_env_configs_active = [
        {
            "host": "127.0.0.1",
            "port": 2000,
            "carla_map": "Town01",
        }
    ]

else:

    multi_env_configs_active = multi_env_configs


# ============================================================
# OBSERVATION CONFIGURATION
# ============================================================

def get_obs_configs(rgb=False):

    obs_configs = {
        "hero": {
            "speed": {
                "module": "actor_state.speed",
            },
            "control": {
                "module": "actor_state.control",
            },
            "velocity": {
                "module": "actor_state.velocity",
            },
            "birdview": {
                "module": "birdview.chauffeurnet",
                "width_in_pixels": 192,
                "pixels_ev_to_bottom": 40,
                "pixels_per_meter": 5.0,
                "history_idx": [-16, -11, -6, -1],
                "scale_bbox": True,
                "scale_mask_col": 1.0,
            },
            "route_plan": {
                "module": "navigation.waypoint_plan",
                "steps": 20,
            },
        }
    }

    if rgb:

        obs_configs["hero"].update({

            "gnss": {
                "module": "navigation.gnss",
            },

            "central_rgb": {
                "module": "camera.rgb",
                "fov": 90,
                "width": 256,
                "height": 144,
                "location": [1.2, 0.0, 1.3],
                "rotation": [0.0, 0.0, 0.0],
            },

            "left_rgb": {
                "module": "camera.rgb",
                "fov": 90,
                "width": 256,
                "height": 144,
                "location": [1.2, -0.25, 1.3],
                "rotation": [0.0, 0.0, -45.0],
            },

            "right_rgb": {
                "module": "camera.rgb",
                "fov": 90,
                "width": 256,
                "height": 144,
                "location": [1.2, 0.25, 1.3],
                "rotation": [0.0, 0.0, 45.0],
            },

        })

    return obs_configs


# ============================================================
# ENVIRONMENT WRAPPER CONFIGURATION
# ============================================================

def get_env_wrapper_configs(rgb=True):

    env_wrapper_configs = {
        "input_states": ["control", "state", "vel_xy"],
        "acc_as_action": True,
    }

    if rgb:
        env_wrapper_configs["input_states"].extend(
            ["linear_speed", "vec", "cmd", "command", "traj", "rgb"]
        )

    return env_wrapper_configs


# ============================================================
# ENVIRONMENT FACTORIES
# ============================================================

def env_maker(
    env_id,
    config,
    obs_configs,
    env_wrapper_configs,
    rendering=True,
):

    env = EndlessEnv(
        obs_configs=obs_configs,
        reward_configs=reward_configs,
        terminal_configs=terminal_configs,
        seed=2021,
        no_rendering=(not rendering),
        **env_configs,
        **config,
    )

    env = RlBirdviewWrapper(
        env,
        **env_wrapper_configs,
        env_id=env_id,
        resume=RESUME_LAST_TRAIN,
    )

    return env


def env_eval_maker(
    env_id,
    config,
    obs_configs,
    env_wrapper_configs,
    rendering=True,
):

    env = LeaderboardEnv(
        obs_configs=obs_configs,
        reward_configs=reward_configs,
        terminal_configs=terminal_configs,
        seed=2021,
        no_rendering=(not rendering),
        **env_eval_configs,
        **config,
    )

    env = RlBirdviewWrapper(
        env,
        **env_wrapper_configs,
        env_id=env_id,
        resume=RESUME_LAST_TRAIN,
    )

    return env


# ============================================================
# MAIN TRAINING
# ============================================================

if __name__ == "__main__":

    if SMOKE_TEST and RESUME_LAST_TRAIN:
        raise ValueError(
            "Smoke-test mode cannot resume a W&B checkpoint."
        )

    generate_rgb = FAKE_BIRDVIEW or RGB_GAIL

    obs_configs = get_obs_configs(generate_rgb)

    env_wrapper_configs = get_env_wrapper_configs(generate_rgb)


    # --------------------------------------------------------
    # Training environment
    # --------------------------------------------------------

    print("Creating training environment...")

    env = SubprocVecEnv([

        lambda env_id=env_id, config=config:
        env_maker(
            env_id,
            config,
            obs_configs,
            env_wrapper_configs,
            rendering=generate_rgb,
        )

        for env_id, config in enumerate(multi_env_configs_active)

    ])


    # --------------------------------------------------------
    # Evaluation environment
    # --------------------------------------------------------

    env_eval = None

    if not SMOKE_TEST:

        print("Creating evaluation environments...")

        env_eval = SubprocVecEnv([

            lambda env_id=env_id, config=config:
            env_eval_maker(
                env_id,
                config,
                obs_configs,
                env_wrapper_configs,
                rendering=generate_rgb,
            )

            for env_id, config in enumerate(multi_env_eval_configs)

        ])

    else:

        print("Smoke test: evaluation environment disabled.")


    # --------------------------------------------------------
    # Feature extractor
    # --------------------------------------------------------

    if not RGB_GAIL:

        features_extractor_entry_point = (
            "rl_birdview.models.torch_layers:XtMaCNN"
        )

    else:

        features_extractor_entry_point = (
            "rl_birdview.models.torch_layers:RGBXtMaCNN"
        )


    # --------------------------------------------------------
    # Policy configuration
    # --------------------------------------------------------

    policy_kwargs = {

        "observation_space": env.observation_space,

        "action_space": env.action_space,

        "policy_head_arch": [256, 256],

        "value_head_arch": [256, 256],

        "features_extractor_entry_point":
            features_extractor_entry_point,

        "features_extractor_kwargs": {
            "states_neurons": [256, 256],
        },

        "distribution_entry_point":
            "rl_birdview.models.distributions:BetaDistribution",

        "fake_birdview": FAKE_BIRDVIEW,

        "rgb_gail": RGB_GAIL,

        "traj_plot": TRAJ_PLOT,
    }


    # --------------------------------------------------------
    # Discriminator configuration
    # --------------------------------------------------------

    discriminator_kwargs = {

        "observation_space": env.observation_space,

        "action_space": env.action_space,

        "batch_size": 256,

        "disc_head_arch": [256, 256],

        "rgb_gail": RGB_GAIL,

        "traj_plot": TRAJ_PLOT,
    }


    # --------------------------------------------------------
    # PPO configuration
    # --------------------------------------------------------

    train_kwargs = {

        "initial_learning_rate": 2e-5,

        "gail": GAIL,

        "n_steps_total": 12288,

        "batch_size": 256,

        "n_epochs": 20,

        "gamma": 0.99,

        "gae_lambda": 0.9,

        "clip_range": 0.2,

        "clip_range_vf": 0.2,

        "ent_coef": 0.01,

        "explore_coef": 0.05,

        "vf_coef": 0.5,

        "max_grad_norm": 0.5,

        "lr_decay": 0.96,

        "use_exponential_lr_decay": True,

        "gail_gamma": 0.004,

        "gail_gamma_decay": 1.0,

        "update_adv": False,

        "train_gan_during_ppo": not SMOKE_TEST,
    }


    # Smoke-test overrides
    if SMOKE_TEST:

        train_kwargs["n_steps_total"] = 2048

        print("\nSMOKE TEST CONFIGURATION")
        print("------------------------")
        print("Training environments : 1")
        print("Training map           : Town01")
        print("Rollout steps          : 2048")
        print("PPO epochs             : 20")
        print("GAIL                   : Enabled")
        print("Pretrained CGAN        : Enabled")
        print("GAN PPO updates        : Disabled")
        print("W&B                    : Disabled")
        print("Town02 evaluation      : Disabled")
        print("------------------------\n")


    # --------------------------------------------------------
    # Output configuration
    # --------------------------------------------------------

    output_dir = Path("outputs")

    output_dir.mkdir(parents=True, exist_ok=True)

    last_checkpoint_path = output_dir / "checkpoint.txt"

    local_checkpoint_path = (
        output_dir
        / "local_checkpoints"
        / "hgail_smoke_latest.pth"
    )

    local_resume_checkpoint_path = (
        output_dir
        / "local_checkpoints"
        / "hgail_smoke_resume_latest.pth"
    )

    # Prefer the most recent resumed checkpoint on subsequent runs.
    if local_resume_checkpoint_path.is_file():

        local_checkpoint_to_load = local_resume_checkpoint_path

    else:

        local_checkpoint_to_load = local_checkpoint_path

    wandb_run_id = None


    # --------------------------------------------------------
    # Load or initialize models
    # --------------------------------------------------------

    if RESUME_LAST_TRAIN:

        with open(last_checkpoint_path, "r") as f:
            wb_run_path = f.read()

        api = wandb.Api()

        wandb_run = api.run(wb_run_path)

        wandb_run_id = wandb_run.id

        all_ckpts = [
            ckpt_file
            for ckpt_file in wandb_run.files()
            if "ckpt_latest" in ckpt_file.name
        ]

        if not all_ckpts:
            raise FileNotFoundError(
                "No latest checkpoint found in the W&B run."
            )

        ckpt_file = all_ckpts[0]

        ckpt_file.download(replace=True)

        ckpt_file_path = ckpt_file.name

        saved_variables = th.load(
            ckpt_file_path,
            map_location="cuda",
            weights_only=False,
        )

        train_kwargs = saved_variables["train_init_kwargs"]

        policy = PpoPolicy(
            **saved_variables["policy_init_kwargs"]
        )

        policy.load_state_dict(
            saved_variables["policy_state_dict"]
        )

        discriminator = Discriminator(
            **saved_variables["discriminator_init_kwargs"]
        )

        discriminator.load_state_dict(
            saved_variables["discriminator_state_dict"]
        )

    else:

        policy = PpoPolicy(**policy_kwargs)

        discriminator = Discriminator(**discriminator_kwargs)


    # --------------------------------------------------------
    # Create PPO agent
    # --------------------------------------------------------

    agent = PPO(
        policy=policy,
        discriminator=discriminator,
        env=env,
        **train_kwargs,
    )

    if RESUME_LOCAL_CHECKPOINT:

        if not SMOKE_TEST:
            raise ValueError(
                "Local checkpoint resume is restricted to smoke mode."
            )

        if not local_checkpoint_to_load.is_file():
            raise FileNotFoundError(
                f"Local checkpoint not found: {local_checkpoint_to_load}"
            )

        # Critical: install the module-level constructor BEFORE loading.
        # It is also pickle-safe when the next checkpoint is saved.
        install_gym_rng_compatibility()

        saved_checkpoint = th.load(
            str(local_checkpoint_to_load),
            map_location=policy.device,
            weights_only=False,
        )

        agent.load_training_state(saved_checkpoint)

        print(
            f"[Local Resume] Restored: {local_checkpoint_to_load}"
        )


    # --------------------------------------------------------
    # Callback
    # --------------------------------------------------------

    if SMOKE_TEST:

        callback = SmokeTestCallback()

        additional_timesteps = 2048

        total_timesteps = (
            agent.num_timesteps + additional_timesteps
            if RESUME_LOCAL_CHECKPOINT
            else additional_timesteps
        )

        print(f"Training target timestep: {total_timesteps}")

    else:

        wb_callback = WandbCallback(
            env,
            env_eval,
            wandb_run_id,
        )

        callback = CallbackList([wb_callback])

        with open(last_checkpoint_path, "w") as log_file:
            log_file.write(wandb.run.path)

        total_timesteps = 1e8


    # --------------------------------------------------------
    # Start training
    # --------------------------------------------------------

    print("\nStarting hGAIL PPO training...")

    try:

        checkpoint_path = None

        if SMOKE_TEST:

            checkpoint_dir = output_dir / "local_checkpoints"

            checkpoint_dir.mkdir(parents=True, exist_ok=True)

            checkpoint_path = str(
                local_resume_checkpoint_path
                if RESUME_LOCAL_CHECKPOINT
                else local_checkpoint_path
            )

        agent.learn(
            total_timesteps=total_timesteps,
            callback=callback,
            checkpoint_path=checkpoint_path,
        )

        print("\nhGAIL training completed.")

    finally:

        print("Closing CARLA vector environment...")

        env.close()

        if env_eval is not None:
            env_eval.close()
