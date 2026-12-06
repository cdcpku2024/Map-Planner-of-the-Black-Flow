import random

from b_economy.combat import resolve_combat
from b_economy.events import resolve_event
from b_economy.shop import Shop
from b_economy.state import PartKind, new_player_state, on_move, use_part


def test_one_full_round(cfg):
    state = new_player_state(cfg)
    rng = random.Random(7)

    on_move(state, cfg)
    assert state.bag.parts[0].valuation == 2

    combat = resolve_combat(state, 5, cfg)
    assert combat.damage == 2
    assert state.hp == 6
    assert state.power == 4

    event = resolve_event(state, cfg, rng)
    assert event.kind in {"training", "scavenge", "parts", "rest", "encounter"}
    assert state.alive

    state.silver = 20
    shop = Shop(cfg, shelf_kinds=["standard_engine", "jetpack"])
    assert shop.buy_power(state, 1) == 1
    assert state.power == 4 + event.power_gain + 1
    assert shop.buy_part(state, 0)
    assert shop.buy_part(state, 1)

    index = next(i for i, p in enumerate(state.bag.parts) if p.kind is PartKind.STANDARD_ENGINE)
    use_part(state, index)
    use_part(state, index)
    use_part(state, index)
    assert all(p.kind is not PartKind.STANDARD_ENGINE for p in state.bag.parts)
