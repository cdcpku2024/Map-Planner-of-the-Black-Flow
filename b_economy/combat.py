from dataclasses import dataclass

from .state import PartKind


@dataclass
class CombatResult:
    difficulty: int
    perfect: bool
    damage: int
    power_gain: int
    hp_after: int
    power_after: int
    frost_trees_broken: int
    alive: bool


def resolve_combat(state, difficulty: int, config) -> CombatResult:
    perfect = state.power >= difficulty
    damage = 0 if perfect else difficulty - state.power
    power_gain = config["combat"]["power_gain"]

    state.hp -= damage
    state.power += power_gain

    broken = 0
    if perfect:
        growth = config["parts"]["frost_tree"]["growth_per_perfect"]
        for part in state.bag.parts:
            if part.kind is PartKind.FROST_TREE:
                part.valuation += growth
    else:
        broken = sum(1 for p in state.bag.parts if p.kind is PartKind.FROST_TREE)
        state.bag.parts = [p for p in state.bag.parts if p.kind is not PartKind.FROST_TREE]

    state.alive = state.hp > 0
    return CombatResult(
        difficulty=difficulty,
        perfect=perfect,
        damage=damage,
        power_gain=power_gain,
        hp_after=state.hp,
        power_after=state.power,
        frost_trees_broken=broken,
        alive=state.alive,
    )
