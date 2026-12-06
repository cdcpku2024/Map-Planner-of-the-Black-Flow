from b_economy.shop import Shop
from b_economy.state import PartKind, make_part, on_move


def test_buy_power_limited_by_silver(state, cfg):
    state.silver = 3
    shop = Shop(cfg)
    assert shop.buy_power(state, 2) == 1
    assert state.silver == 1
    assert state.power == 4
    assert shop.power_stock == 1


def test_buy_power_limited_by_stock(state, cfg):
    state.silver = 100
    shop = Shop(cfg)
    assert shop.buy_power(state, 5) == 2
    assert shop.power_stock == 0
    assert state.silver == 96
    assert state.power == 5


def test_crafted_parts_sell_for_one(state, cfg):
    shop = Shop(cfg)
    state.bag.add(make_part("standard_engine", cfg))
    assert shop.sell_part(state, 1) == 1
    assert state.silver == 1
    assert len(state.bag) == 1


def test_natural_parts_sell_at_valuation(state, cfg):
    shop = Shop(cfg)
    on_move(state, cfg, steps=5)
    assert state.bag.parts[0].valuation == 6
    assert shop.sell_part(state, 0) == 6
    assert state.silver == 6
    assert len(state.bag) == 0


def test_buy_part_from_shelf(state, cfg):
    state.silver = 10
    shop = Shop(cfg, shelf_kinds=["standard_engine", "jetpack"])
    assert shop.buy_part(state, 0)
    assert state.silver == 6
    assert len(state.bag) == 2
    assert state.bag.parts[-1].kind is PartKind.STANDARD_ENGINE


def test_sold_out_item_cannot_be_bought_again(state, cfg):
    state.silver = 100
    shop = Shop(cfg, shelf_kinds=["standard_engine"])
    assert shop.buy_part(state, 0)
    assert not shop.buy_part(state, 0)
    assert state.silver == 96


def test_buy_part_needs_silver(state, cfg):
    state.silver = 3
    shop = Shop(cfg, shelf_kinds=["standard_engine"])
    assert not shop.buy_part(state, 0)
    assert state.silver == 3
    assert len(state.bag) == 1


def test_buy_part_requires_discard_when_bag_full(state, cfg):
    state.silver = 10
    state.bag.parts = [make_part("travel_fluff", cfg) for _ in range(6)]
    shop = Shop(cfg, shelf_kinds=["standard_engine"])
    assert not shop.buy_part(state, 0)
    assert len(state.bag) == 6
    assert shop.buy_part(state, 0, discard_index=0)
    assert len(state.bag) == 6
    assert state.bag.parts[-1].kind is PartKind.STANDARD_ENGINE
    assert state.silver == 6


def test_power_stock_persists_between_visits(state, cfg):
    state.silver = 100
    shop = Shop(cfg)
    shop.enter()
    shop.buy_power(state, 1)
    shop.enter()
    assert shop.buy_power(state, 5) == 1
    assert shop.power_stock == 0


def test_selling_is_not_limited_by_stock(state, cfg):
    state.silver = 10
    shop = Shop(cfg)
    shop.buy_power(state, 2)
    for _ in range(3):
        state.bag.add(make_part("standard_engine", cfg))
    for _ in range(3):
        shop.sell_part(state, -1)
    assert state.silver == 9
    assert [p.kind for p in state.bag.parts] == [PartKind.TRAVEL_FLUFF]
