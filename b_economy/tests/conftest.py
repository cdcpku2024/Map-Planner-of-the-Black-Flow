import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from b_economy.config import load_config
from b_economy.state import new_player_state


@pytest.fixture()
def cfg():
    return load_config()


@pytest.fixture()
def state(cfg):
    return new_player_state(cfg)
