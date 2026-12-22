import numpy as np
import pytest

from hsi_ad.data import Prepared, synthetic_scene


@pytest.fixture(scope="session")
def scene():
    return synthetic_scene()


@pytest.fixture(scope="session")
def prepared(scene):
    return Prepared(scene)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
