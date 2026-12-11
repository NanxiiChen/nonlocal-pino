"""Selected 3D melting PINO with the qualified local FD evaluation bank."""
from examples.icemelting3d.configs.train_operator_rolling_pool import get_config as baseline


def get_config():
    c = baseline()
    c.train.iterations = 10000
    c.operator.reference_kind = 'local_fd'
    c.operator.dataset_path = '/root/autodl-tmp/data/icemelting3d/operator_ellipsoids_fd_test64_20261211_v1'
    c.operator.test_conditions = 64
    c.operator.reference_dt = .0125
    return c
