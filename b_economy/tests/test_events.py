import pytest

from b_economy.events import resolve_event
from b_economy.state import PartKind, make_part


class FixedRng:
    def __init__(self, *values):
        self.values = list(values)

    def random(self):
        return self.values.pop(0)

    def randint(self, low, high):
        return self.values.pop(0)


@pytest.mark.parametrize(
    "roll, kind",
    [
        (0.0, "training"),
        (0.349, "training"),
        (0.35, "scavenge"),
        (0.6, "parts"),
        (0.8, "rest"),
        (0.9, "encounter"),
        (0.999, "encounter"),
    ],
)
def test_event_thresholds(state, cfg, roll, kind):
    result = resolve_event(state, cfg, FixedRng(roll, 3))
    assert result.kind == kind


def test_training_adds_power(state, cfg):
    result = resolve_event(state, cfg, FixedRng(0.0))
    assert result.power_gain == 1
    assert state.power == 4


def test_scavenge_adds_silver(state, cfg):
    result = resolve_event(state, cfg, FixedRng(0.36))
    assert result.silver_gain == 2
    assert state.silver == 2


def test_parts_event_adds_part(state, cfg):
    result = resolve_event(state, cfg, FixedRng(0.61, 0.9))
    assert result.part.kind is PartKind.TRAVEL_FLUFF
    assert result.part_added
    assert len(state.bag) == 2


def test_parts_event_picks_first_from_pool(state, cfg):
    result = resolve_event(state, cfg, FixedRng(0.61, 0.0))
    assert result.part.kind is PartKind.STANDARD_ENGINE
    assert result.part.uses_left == 3


def test_rest_stops_at_max_hp(state, cfg):
    state.hp = 8
    result = resolve_event(state, cfg, FixedRng(0.81))
    assert result.hp_gain == 0
    assert state.hp == 8


def test_rest_heals_one(state, cfg):
    state.hp = 7
    result = resolve_event(state, cfg, FixedRng(0.81))
    assert result.hp_gain == 1
    assert state.hp == 8


def test_encounter_fights_with_layer_difficulty(state, cfg):
    result = resolve_event(state, cfg, FixedRng(0.91, 4))
    assert result.combat.difficulty == 4
    assert state.hp == 7
    assert state.power == 4


def test_encounter_uses_second_layer_range(state, cfg):
    state.layer = 2
    result = resolve_event(state, cfg, FixedRng(0.91, 10))
    assert result.combat.difficulty == 10
    assert state.hp == 1
    assert state.power == 4


def test_parts_event_declined_when_bag_full(state, cfg):
    state.bag.parts = [make_part("travel_fluff", cfg) for _ in range(6)]
    result = resolve_event(state, cfg, FixedRng(0.61, 0.0))
    assert not result.part_added
    assert len(state.bag) == 6


def test_parts_event_replaces_discarded_part(state, cfg):
    state.bag.parts = [make_part("travel_fluff", cfg) for _ in range(6)]
    result = resolve_event(state, cfg, FixedRng(0.61, 0.0), discard_index=2)
    assert result.part_added
    assert len(state.bag) == 6
    assert state.bag.parts[-1].kind is PartKind.STANDARD_ENGINE
