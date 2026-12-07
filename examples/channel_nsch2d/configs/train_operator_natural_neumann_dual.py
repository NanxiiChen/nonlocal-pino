"""Cold online natural-Neumann channel control on two geometry-parallel GPUs."""
from ml_collections import ConfigDict

from examples.channel_nsch2d.configs.train_operator_random_walls_width192_batch8_time18_nt36_cold20k import get_config as baseline


def get_config():
    c = baseline()
    c.phase_diffusion = ConfigDict(dict(kind='symmetric_regional_neumann'))
    c.train.parallel = ConfigDict(dict(kind='geometry', devices=2))
    c.train.microbatch.size = 36
    return c
