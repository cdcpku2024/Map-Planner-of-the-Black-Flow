from dataclasses import dataclass, field
from enum import Enum


class PartKind(str, Enum):
    STANDARD_ENGINE = "standard_engine"
    JETPACK = "jetpack"
    FROST_TREE = "frost_tree"
    TRAVEL_FLUFF = "travel_fluff"


NATURAL_KINDS = (PartKind.FROST_TREE, PartKind.TRAVEL_FLUFF)


@dataclass
class Part:
    kind: PartKind
    uses_left: int = 0
    valuation: int = 0

    @property
    def is_natural(self) -> bool:
        return self.kind in NATURAL_KINDS


class BackpackFull(Exception):
    pass


@dataclass
class Backpack:
    capacity: int = 6
    parts: list[Part] = field(default_factory=list)

    def __len__(self) -> int:
        return len(self.parts)

    @property
    def is_full(self) -> bool:
        return len(self.parts) >= self.capacity

    def add(self, part: Part) -> None:
        if self.is_full:
            raise BackpackFull(f"背包已满（{self.capacity} 件）")
        self.parts.append(part)

    def discard(self, index: int) -> Part:
        return self.parts.pop(index)


@dataclass
class PlayerState:
    hp: int = 8
    max_hp: int = 8
    power: int = 3
    silver: int = 0
    bag: Backpack = field(default_factory=Backpack)
    layer: int = 1
    alive: bool = True


def make_part(kind, config) -> Part:
    kind = PartKind(kind)
    spec = config["parts"][kind.value]
    if spec["category"] == "crafted":
        return Part(kind=kind, uses_left=spec["uses"])
    return Part(kind=kind, valuation=spec["base_valuation"])


def new_player_state(config) -> PlayerState:
    init = config["initial"]
    bag = Backpack(capacity=config["game"]["backpack_capacity"])
    for entry in init["parts"]:
        for _ in range(entry["count"]):
            bag.add(make_part(entry["kind"], config))
    return PlayerState(
        hp=init["hp"],
        max_hp=init["max_hp"],
        power=init["power"],
        silver=init["silver"],
        bag=bag,
    )


def on_move(state, config, steps: int = 1) -> None:
    growth = config["parts"]["travel_fluff"]["growth_per_step"]
    for part in state.bag.parts:
        if part.kind is PartKind.TRAVEL_FLUFF:
            part.valuation += growth * steps


def use_part(state, index: int) -> None:
    part = state.bag.parts[index]
    if part.is_natural:
        raise ValueError(f"{part.kind.value} 是自然物，不能主动使用")
    part.uses_left -= 1
    if part.uses_left <= 0:
        state.bag.parts.pop(index)
