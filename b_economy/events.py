import random
from dataclasses import dataclass
from typing import Optional

from .combat import CombatResult, resolve_combat
from .state import Part, PartKind, make_part


@dataclass
class EventResult:
    kind: str
    power_gain: int = 0
    silver_gain: int = 0
    hp_gain: int = 0
    part: Optional[Part] = None
    part_added: bool = False
    combat: Optional[CombatResult] = None


def _draw(table, rng):
    roll = rng.random()
    cumulative = 0.0
    for entry in table:
        cumulative += entry["probability"]
        if roll < cumulative:
            return entry
    return table[-1]


def resolve_event(state, config, rng=None, discard_index: Optional[int] = None) -> EventResult:
    rng = rng or random
    entry = _draw(config["events"]["table"], rng)
    name = entry["name"]
    effect = entry["effect"]
    result = EventResult(kind=name)

    if name == "training":
        state.power += effect["power"]
        result.power_gain = effect["power"]
    elif name == "scavenge":
        state.silver += effect["silver"]
        result.silver_gain = effect["silver"]
    elif name == "parts":
        pool = effect["part_pool"]
        index = min(int(rng.random() * len(pool)), len(pool) - 1)
        part = make_part(PartKind(pool[index]), config)
        result.part = part
        if not state.bag.is_full:
            state.bag.add(part)
            result.part_added = True
        elif discard_index is not None:
            state.bag.discard(discard_index)
            state.bag.add(part)
            result.part_added = True
    elif name == "rest":
        healed = min(effect["hp"], state.max_hp - state.hp)
        state.hp += healed
        result.hp_gain = healed
    elif name == "encounter":
        low, high = config["layers"][state.layer]["difficulty"]
        result.combat = resolve_combat(state, rng.randint(low, high), config)
    else:
        raise ValueError(f"未知事件：{name}")

    return result
