from b_economy.combat import resolve_combat
from b_economy.state import PartKind, make_part


def test_perfect_combat_takes_no_damage(state, cfg):
    result = resolve_combat(state, 3, cfg)
    assert result.perfect
    assert result.damage == 0
    assert state.hp == 8
    assert state.power == 4
    assert state.alive


def test_non_perfect_combat_loses_difference(state, cfg):
    result = resolve_combat(state, 5, cfg)
    assert not result.perfect
    assert result.damage == 2
    assert state.hp == 6
    assert state.power == 4
    assert state.alive


def test_combat_can_kill(state, cfg):
    state.hp = 1
    result = resolve_combat(state, 5, cfg)
    assert result.hp_after == -1
    assert not result.alive
    assert not state.alive


def test_zero_hp_is_death(state, cfg):
    state.hp = 2
    result = resolve_combat(state, 5, cfg)
    assert result.hp_after == 0
    assert not result.alive


def test_power_gain_comes_from_config(state, cfg):
    cfg["combat"]["power_gain"] = 2
    resolve_combat(state, 3, cfg)
    assert state.power == 5


def test_frost_tree_grows_after_perfect(state, cfg):
    tree = make_part("frost_tree", cfg)
    state.bag.add(tree)
    resolve_combat(state, 3, cfg)
    assert tree.valuation == 10


def test_every_frost_tree_breaks_after_non_perfect(state, cfg):
    state.bag.add(make_part("frost_tree", cfg))
    state.bag.add(make_part("frost_tree", cfg))
    result = resolve_combat(state, 5, cfg)
    assert result.frost_trees_broken == 2
    assert not any(p.kind is PartKind.FROST_TREE for p in state.bag.parts)
