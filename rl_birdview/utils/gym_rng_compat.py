"""Pickle-safe compatibility for Gym 0.23.1 RNG checkpoints with current NumPy."""

import numpy.random._pickle as np_pickle
from gym.utils.seeding import RandomNumberGenerator


def compatible_generator_ctor(
    bit_generator_name="MT19937",
    bit_generator_ctor=None,
):
    """Rebuild Gym's RNG while accepting NumPy's serialized constructor."""

    if bit_generator_ctor is None:
        bit_generator_ctor = np_pickle.__bit_generator_ctor

    bit_generator = bit_generator_ctor(bit_generator_name)

    return RandomNumberGenerator(bit_generator)


def install_gym_rng_compatibility():
    """Install a module-level constructor that remains pickle-compatible."""

    RandomNumberGenerator._generator_ctor = staticmethod(
        compatible_generator_ctor
    )