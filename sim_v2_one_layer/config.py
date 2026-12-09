"""Configuration for the one-layer Blackflow Sea v2 simulation."""

from dataclasses import dataclass, field
from typing import Dict, Tuple


@dataclass(frozen=True)
class LayerConfig:
    rows: int
    cols: int
    start: Tuple[int, int]
    exit: Tuple[int, int]
    ap: int
    n_combat: int
    n_encounter: int
    n_shop: int
    # (max distance from start, difficulty range) ordered by distance.
    diff_bands: Tuple[Tuple[int, Tuple[int, int]], ...]

    @property
    def n_effective(self) -> int:
        return self.n_combat + self.n_encounter + self.n_shop

    def diff_range_for_distance(self, distance: int) -> Tuple[int, int]:
        for max_distance, diff_range in self.diff_bands:
            if distance <= max_distance:
                return diff_range
        return self.diff_bands[-1][1]


@dataclass(frozen=True)
class GameConfig:
    # One layer built from the original layer-2 layout: 5x7, 14 effective
    # nodes, 12 AP.
    layer: LayerConfig = field(
        default_factory=lambda: LayerConfig(
            rows=5,
            cols=7,
            start=(2, 0),
            exit=(2, 6),
            ap=12,
            n_combat=8,
            n_encounter=4,
            n_shop=2,
            # Distance bands cover the 5x7 map (max distance 8 from start).
            diff_bands=(
                (3, (5, 7)),
                (6, (8, 10)),
                (9, (10, 12)),
            ),
        )
    )

    # Initial player resources.
    init_hp: int = 8
    max_hp: int = 8
    init_power: int = 3
    init_silver: int = 0
    bag_capacity: int = 6
    init_travel_fur: int = 1

    # Shop.
    shop_power_price: int = 2
    shop_power_stock: int = 2
    shop_hp_price: int = 2
    shop_hp_stock: int = 1
    part_buy_prices: Dict[str, int] = field(
        default_factory=lambda: {
            "travel_fur": 4,
            "frost_tree": 12,
        }
    )

    # Natural objects.
    frost_tree_base_value: int = 6
    frost_tree_step_bonus: int = 4
    travel_fur_base_value: int = 1
    travel_fur_step_bonus: int = 1

    frost_tree_risk_weight: float = 0.25

    # Encounter outcome probabilities.
    encounter_probs: Tuple[Tuple[str, float], ...] = (
        ("training", 0.35),
        ("scavenge", 0.25),
        ("part", 0.20),
        ("rest", 0.10),
        ("ambush", 0.10),
    )

    # Encounter "part" reward: travel fur is common, frost tree is rarer.
    encounter_part_probs: Tuple[Tuple[str, float], ...] = (
        ("travel_fur", 0.70),
        ("frost_tree", 0.30),
    )

    # Merged shop shelf: one natural item, no standard engine.
    shop_shelf_probs: Tuple[Tuple[str, float], ...] = (
        ("travel_fur", 0.60),
        ("frost_tree", 0.40),
    )


DEFAULT_CONFIG = GameConfig()
