import pytest

from b_economy.state import PartKind, new_player_state


def test_layer_counts_match_effective_nodes(cfg):
    for layer in (1, 2):
        spec = cfg["layers"][layer]
        assert sum(spec["counts"].values()) == spec["effective_nodes"]


def test_event_probabilities_sum_to_one(cfg):
    total = sum(entry["probability"] for entry in cfg["events"]["table"])
    assert total == pytest.approx(1.0)


def test_initial_state(cfg):
    state = new_player_state(cfg)
    assert (state.hp, state.max_hp, state.power, state.silver) == (8, 8, 3, 0)
    assert state.layer == 1
    assert state.alive
    assert len(state.bag) == 1
    assert state.bag.parts[0].kind is PartKind.TRAVEL_FLUFF
    assert state.bag.parts[0].valuation == cfg["parts"]["travel_fluff"]["base_valuation"]


def test_part_specs(cfg):
    assert cfg["parts"]["standard_engine"]["uses"] == 3
    assert cfg["parts"]["jetpack"]["uses"] == 1
    assert cfg["parts"]["frost_tree"]["base_valuation"] == 6
    assert cfg["parts"]["travel_fluff"]["base_valuation"] == 1
