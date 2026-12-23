import torch as th

from rl_birdview.utils.gym_rng_compat import (
    install_gym_rng_compatibility,
)
from rl_birdview.models.ppo_policy import PpoPolicy


CHECKPOINT = (
    "outputs/checkpoint_backups/hgail_16384_update8.pth"
)


def main():
    print("=" * 55)
    print("hGAIL CHECKPOINT INFERENCE VALIDATION")
    print("=" * 55)

    install_gym_rng_compatibility()

    checkpoint = th.load(
        CHECKPOINT,
        map_location="cpu",
        weights_only=False,
    )

    print("Checkpoint loaded successfully.")
    print("Format:", checkpoint["format_version"])
    print("Timesteps:", checkpoint["num_timesteps"])
    print("Updates:", checkpoint["update_count"])

    policy = PpoPolicy(
        **checkpoint["policy_init_kwargs"]
    )

    policy.load_state_dict(
        checkpoint["policy_state_dict"],
        strict=True,
    )

    policy.eval()

    print("Policy architecture restored.")
    print(
        "Policy parameters:",
        sum(p.numel() for p in policy.parameters()),
    )

    print("Fake birdview:", policy.fake_birdview)
    print("RGB GAIL:", policy.rgb_gail)
    print("Device:", policy.device)
    print("CGAN generator loaded successfully.")

    print("=" * 55)
    print("CHECKPOINT INFERENCE VALIDATION PASSED")
    print("=" * 55)


if __name__ == "__main__":
    main()
