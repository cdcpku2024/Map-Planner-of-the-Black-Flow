import pytest

from b_economy.state import BackpackFull, PartKind, make_part, on_move, use_part


def test_capacity_blocks_extra_part(state, cfg):
    while not state.bag.is_full:
        state.bag.add(make_part("travel_fluff", cfg))
    with pytest.raises(BackpackFull):
        state.bag.add(make_part("travel_fluff", cfg))


def test_discard_frees_a_slot(state, cfg):
    while not state.bag.is_full:
        state.bag.add(make_part("travel_fluff", cfg))
    removed = state.bag.discard(0)
    assert removed.kind is PartKind.TRAVEL_FLUFF
    assert len(state.bag) == state.bag.capacity - 1
    state.bag.add(make_part("standard_engine", cfg))
    assert len(state.bag) == state.bag.capacity


def test_each_move_grows_every_travel_fluff(state, cfg):
    state.bag.add(make_part("travel_fluff", cfg))
    on_move(state, cfg)
    on_move(state, cfg, steps=2)
    assert [p.valuation for p in state.bag.parts] == [4, 4]


def test_travel_fluff_growth_starts_when_obtained(state, cfg):
    on_move(state, cfg, steps=3)
    early = state.bag.parts[0]
    late = make_part("travel_fluff", cfg)
    state.bag.add(late)
    assert (early.valuation, late.valuation) == (4, 1)
    on_move(state, cfg)
    assert (early.valuation, late.valuation) == (5, 2)


def test_engine_has_three_uses(state, cfg):
    state.bag.add(make_part("standard_engine", cfg))
    for _ in range(2):
        use_part(state, 1)
        assert len(state.bag) == 2
    use_part(state, 1)
    assert len(state.bag) == 1
    assert [p.kind for p in state.bag.parts] == [PartKind.TRAVEL_FLUFF]


def test_jetpack_has_one_use(state, cfg):
    state.bag.add(make_part("jetpack", cfg))
    use_part(state, 1)
    assert len(state.bag) == 1


def test_natural_parts_cannot_be_used(state, cfg):
    with pytest.raises(ValueError):
        use_part(state, 0)
