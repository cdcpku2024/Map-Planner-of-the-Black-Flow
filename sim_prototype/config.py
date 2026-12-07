"""Configuration parameters for Blackflow Sea (黑流树海 v1.4) simulation."""

from dataclasses import dataclass, field
from typing import Tuple, Dict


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
    diff_range: Tuple[int, int]

    @property
    def n_effective(self) -> int:
        return self.n_combat + self.n_encounter + self.n_shop


@dataclass(frozen=True)
class GameConfig:
    layer1: LayerConfig = field(
        default_factory=lambda: LayerConfig(
            rows=4,
            cols=5,
            start=(1, 0),
            exit=(2, 4),
            ap=8,
            n_combat=6,
            n_encounter=3,
            n_shop=1,
            diff_range=(3, 5),
        )
    )
    layer2: LayerConfig = field(
        default_factory=lambda: LayerConfig(
            rows=5,
            cols=8,
            start=(2, 0),
            exit=(2, 7),
            ap=12,
            n_combat=10,
            n_encounter=6,
            n_shop=2,
            diff_range=(9, 12),
        )
    )

    # Initial player resources
    init_hp: int = 8
    max_hp: int = 8
    init_power: int = 3
    init_silver: int = 0
    bag_capacity: int = 6
    init_travel_fur: int = 1

    # Shop settings
    shop_power_price: int = 2
    shop_power_stock: int = 2
    part_buy_prices: Dict[str, int] = field(
        default_factory=lambda: {
            "engine": 4,
            "jetpack": 8,
            "frost_tree": 12,
            "travel_fur": 4,
        }
    )
    crafted_sell_price: int = 1
    frost_tree_base_value: int = 6
    frost_tree_step_bonus: int = 4
    travel_fur_base_value: int = 1
    travel_fur_step_bonus: int = 1
    engine_uses: int = 3
    jetpack_uses: int = 1

    # Encounter outcome probabilities
    encounter_probs: Tuple[Tuple[str, float], ...] = (
        ("training", 0.35),   # power +1
        ("scavenge", 0.25),   # silver +2
        ("part", 0.20),       # 50% engine, 50% travel_fur
        ("rest", 0.10),       # hp +1 (cap max_hp)
        ("ambush", 0.10),     # combat with layer diff_range
    )


DEFAULT_CONFIG = GameConfig()
