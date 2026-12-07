"""Environment, map generation (CRN frozen), and rule resolution for Blackflow Sea."""

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import random

from config import DEFAULT_CONFIG, GameConfig, LayerConfig


Coord = Tuple[int, int]


def manhattan(a: Coord, b: Coord) -> int:
    return abs(a[0] - b[0]) + abs(a[1] - b[1])


def chebyshev(a: Coord, b: Coord) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))


@dataclass(frozen=True)
class NodeInfo:
    node_id: int
    coord: Coord
    node_type: str  # "combat", "encounter", "shop"
    difficulty: int = 0
    # Frozen encounter outcome (CRN)
    encounter_outcome: str = ""
    encounter_part: str = ""
    encounter_diff: int = 0
    # Frozen shop shelf (CRN)
    shop_normal_part: str = ""   # "engine" or "travel_fur"
    shop_rare_part: str = ""     # "jetpack" or "frost_tree"


@dataclass
class LayerMap:
    layer_idx: int
    cfg: LayerConfig
    nodes: List[NodeInfo]  # length = n_effective
    coord_to_idx: Dict[Coord, int] = field(init=False)

    def __post_init__(self):
        self.coord_to_idx = {n.coord: n.node_id for n in self.nodes}


@dataclass
class MapInstance:
    seed: int
    layer1: LayerMap
    layer2: LayerMap


def _sample_encounter(rng: random.Random, cfg: GameConfig, diff_range: Tuple[int, int]) -> Tuple[str, str, int]:
    r = rng.random()
    cum = 0.0
    outcome = "training"
    for name, p in cfg.encounter_probs:
        cum += p
        if r <= cum:
            outcome = name
            break
    part = ""
    ambush_d = 0
    if outcome == "part":
        part = rng.choice(["engine", "travel_fur"])
    elif outcome == "ambush":
        ambush_d = rng.randint(diff_range[0], diff_range[1])
    return outcome, part, ambush_d


def generate_layer_map(
    rng: random.Random,
    layer_idx: int,
    lcfg: LayerConfig,
    cfg: GameConfig,
    event_rng: Optional[random.Random] = None,
) -> LayerMap:
    erng = event_rng if event_rng is not None else rng
    all_cells = [
        (r, c)
        for r in range(lcfg.rows)
        for c in range(lcfg.cols)
        if (r, c) not in (lcfg.start, lcfg.exit)
    ]
    chosen_coords = rng.sample(all_cells, lcfg.n_effective)
    types = (
        ["combat"] * lcfg.n_combat
        + ["encounter"] * lcfg.n_encounter
        + ["shop"] * lcfg.n_shop
    )
    rng.shuffle(types)

    nodes: List[NodeInfo] = []
    for idx, (coord, ntype) in enumerate(zip(chosen_coords, types)):
        if ntype == "combat":
            d = rng.randint(lcfg.diff_range[0], lcfg.diff_range[1])
            nodes.append(NodeInfo(node_id=idx, coord=coord, node_type="combat", difficulty=d))
        elif ntype == "encounter":
            out, part, ad = _sample_encounter(erng, cfg, lcfg.diff_range)
            nodes.append(
                NodeInfo(
                    node_id=idx,
                    coord=coord,
                    node_type="encounter",
                    encounter_outcome=out,
                    encounter_part=part,
                    encounter_diff=ad,
                )
            )
        else:
            norm_p = rng.choice(["engine", "travel_fur"])
            rare_p = rng.choice(["jetpack", "frost_tree"])
            nodes.append(
                NodeInfo(
                    node_id=idx,
                    coord=coord,
                    node_type="shop",
                    shop_normal_part=norm_p,
                    shop_rare_part=rare_p,
                )
            )
    return LayerMap(layer_idx=layer_idx, cfg=lcfg, nodes=nodes)


def generate_map_instance(
    seed: int,
    cfg: GameConfig = DEFAULT_CONFIG,
    event_seed: Optional[int] = None,
) -> MapInstance:
    rng = random.Random(seed)
    ev_rng = random.Random(event_seed) if event_seed is not None else None
    l1 = generate_layer_map(rng, 1, cfg.layer1, cfg, event_rng=ev_rng)
    l2 = generate_layer_map(rng, 2, cfg.layer2, cfg, event_rng=ev_rng)
    return MapInstance(seed=seed, layer1=l1, layer2=l2)


@dataclass(frozen=True)
class Bag:
    engines: Tuple[int, ...] = ()       # remaining uses per engine
    jetpacks: int = 0                    # count of 1-use jetpacks
    frost_trees: Tuple[int, ...] = ()    # current sell value per tree
    travel_furs: Tuple[int, ...] = ()    # current sell value per fur

    @property
    def count(self) -> int:
        return len(self.engines) + self.jetpacks + len(self.frost_trees) + len(self.travel_furs)

    def add_steps(self, steps: int, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        if steps <= 0 or not self.travel_furs:
            return self
        bonus = steps * cfg.travel_fur_step_bonus
        return Bag(
            engines=self.engines,
            jetpacks=self.jetpacks,
            frost_trees=self.frost_trees,
            travel_furs=tuple(v + bonus for v in self.travel_furs),
        )

    def after_combat(self, perfect: bool, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        if not self.frost_trees:
            return self
        if perfect:
            new_trees = tuple(v + cfg.frost_tree_step_bonus for v in self.frost_trees)
        else:
            new_trees = ()  # all frost trees shatter on non-perfect combat
        return Bag(
            engines=self.engines,
            jetpacks=self.jetpacks,
            frost_trees=new_trees,
            travel_furs=self.travel_furs,
        )

    def total_sell_value(self, cfg: GameConfig = DEFAULT_CONFIG) -> int:
        return (
            (len(self.engines) + self.jetpacks) * cfg.crafted_sell_price
            + sum(self.frost_trees)
            + sum(self.travel_furs)
        )

    def add_part(self, part: str, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        """Add part if bag has space; if full, replace lowest-value item if strictly better."""
        if part == "engine":
            new_val = cfg.crafted_sell_price
        elif part == "jetpack":
            new_val = cfg.crafted_sell_price
        elif part == "frost_tree":
            new_val = cfg.frost_tree_base_value
        elif part == "travel_fur":
            new_val = cfg.travel_fur_base_value
        else:
            return self

        if self.count < cfg.bag_capacity:
            if part == "engine":
                return Bag(tuple(sorted(self.engines + (cfg.engine_uses,))), self.jetpacks, self.frost_trees, self.travel_furs)
            if part == "jetpack":
                return Bag(self.engines, self.jetpacks + 1, self.frost_trees, self.travel_furs)
            if part == "frost_tree":
                return Bag(self.engines, self.jetpacks, tuple(sorted(self.frost_trees + (new_val,))), self.travel_furs)
            if part == "travel_fur":
                return Bag(self.engines, self.jetpacks, self.frost_trees, tuple(sorted(self.travel_furs + (new_val,))))

        # Bag full: drop lowest sell-value travel_fur/crafted item if helpful
        if self.engines and new_val > cfg.crafted_sell_price:
            return Bag(self.engines[1:], self.jetpacks, self.frost_trees, self.travel_furs).add_part(part, cfg)
        if self.travel_furs and self.travel_furs[0] < new_val:
            return Bag(self.engines, self.jetpacks, self.frost_trees, self.travel_furs[1:]).add_part(part, cfg)
        return self


@dataclass(frozen=True)
class ShopStock:
    power_left: int = 2
    normal_avail: bool = True
    rare_avail: bool = True


def resolve_combat(hp: int, power: int, diff: int, bag: Bag, cfg: GameConfig = DEFAULT_CONFIG) -> Tuple[int, int, Bag, bool]:
    if power >= diff:
        return hp, power + 1, bag.after_combat(True, cfg), True
    dmg = diff - power
    new_hp = hp - dmg
    if new_hp <= 0:
        return 0, power, bag.after_combat(False, cfg), False
    return new_hp, power + 1, bag.after_combat(False, cfg), True


def resolve_node_entry(
    node: NodeInfo,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> Tuple[int, int, int, Bag, bool]:
    """Resolve entering a combat or encounter node. Returns (hp, power, silver, bag, alive)."""
    if node.node_type == "combat":
        nhp, np, nb, alive = resolve_combat(hp, power, node.difficulty, bag, cfg)
        return nhp, np, silver, nb, alive
    if node.node_type == "encounter":
        out = node.encounter_outcome
        if out == "training":
            return hp, power + 1, silver, bag, True
        if out == "scavenge":
            return hp, power, silver + 2, bag, True
        if out == "part":
            return hp, power, silver, bag.add_part(node.encounter_part, cfg), True
        if out == "rest":
            return min(cfg.max_hp, hp + 1), power, silver, bag, True
        if out == "ambush":
            nhp, np, nb, alive = resolve_combat(hp, power, node.encounter_diff, bag, cfg)
            return nhp, np, silver, nb, alive
    return hp, power, silver, bag, True


def shop_transactions(
    silver: int,
    power: int,
    bag: Bag,
    stock: ShopStock,
    node: NodeInfo,
    cfg: GameConfig = DEFAULT_CONFIG,
    keep_natural: bool = False,
    buy_jetpack: bool = True,
    buy_frost_tree: bool = False,
) -> Tuple[int, int, Bag, ShopStock]:
    """Deterministic shop policy helper for heuristic/CE agents."""
    s = silver
    p = power
    b = bag
    pwr_left = stock.power_left
    norm_av = stock.normal_avail
    rare_av = stock.rare_avail

    # 1. Sell natural items if not keeping them for further growth
    if not keep_natural:
        s += sum(b.frost_trees) + sum(b.travel_furs)
        b = Bag(b.engines, b.jetpacks, (), ())

    # 2. Buy power first if affordable (unless saving for jetpack)
    if buy_jetpack and rare_av and node.shop_rare_part == "jetpack":
        jp_price = cfg.part_buy_prices["jetpack"]
        if s >= jp_price and b.count < cfg.bag_capacity:
            s -= jp_price
            b = b.add_part("jetpack", cfg)
            rare_av = False

    while pwr_left > 0 and s >= cfg.shop_power_price:
        s -= cfg.shop_power_price
        p += 1
        pwr_left -= 1

    if buy_frost_tree and rare_av and node.shop_rare_part == "frost_tree":
        ft_price = cfg.part_buy_prices["frost_tree"]
        if s >= ft_price and b.count < cfg.bag_capacity:
            s -= ft_price
            b = b.add_part("frost_tree", cfg)
            rare_av = False

    return s, p, b, ShopStock(pwr_left, norm_av, rare_av)


def enumerate_shop_pareto(
    silver: int,
    power: int,
    bag: Bag,
    stock: ShopStock,
    node: NodeInfo,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> List[Tuple[int, int, Bag, ShopStock]]:
    """Enumerate all meaningful shop action combinations for Oracle (sell subset -> buy subset)."""
    # Options for selling: either sell nothing, sell travel_furs, sell frost_trees, or sell all naturals
    sell_opts = [(silver, bag)]
    if bag.travel_furs:
        sell_opts.append((silver + sum(bag.travel_furs), Bag(bag.engines, bag.jetpacks, bag.frost_trees, ())))
    if bag.frost_trees:
        sell_opts.append((silver + sum(bag.frost_trees), Bag(bag.engines, bag.jetpacks, (), bag.travel_furs)))
    if bag.frost_trees and bag.travel_furs:
        sell_opts.append((silver + sum(bag.frost_trees) + sum(bag.travel_furs), Bag(bag.engines, bag.jetpacks, (), ())))

    results: List[Tuple[int, int, Bag, ShopStock]] = []
    seen = set()

    for s0, b0 in sell_opts:
        # Buy power: 0..stock.power_left
        for buy_p in range(stock.power_left + 1):
            cost_p = buy_p * cfg.shop_power_price
            if cost_p > s0:
                break
            s1 = s0 - cost_p
            p1 = power + buy_p
            st1_pwr = stock.power_left - buy_p

            # Buy rare part? (jetpack or frost_tree)
            rare_choices = [False]
            if stock.rare_avail and b0.count < cfg.bag_capacity:
                if s1 >= cfg.part_buy_prices[node.shop_rare_part]:
                    rare_choices.append(True)

            for buy_rare in rare_choices:
                s2 = s1
                b2 = b0
                rare_av = stock.rare_avail
                if buy_rare:
                    s2 -= cfg.part_buy_prices[node.shop_rare_part]
                    b2 = b2.add_part(node.shop_rare_part, cfg)
                    rare_av = False

                # Buy normal part? (only travel_fur or engine if useful, usually skip if low AP)
                norm_choices = [False]
                if stock.normal_avail and b2.count < cfg.bag_capacity:
                    if s2 >= cfg.part_buy_prices[node.shop_normal_part]:
                        norm_choices.append(True)

                for buy_norm in norm_choices:
                    s3 = s2
                    b3 = b2
                    norm_av = stock.normal_avail
                    if buy_norm:
                        s3 -= cfg.part_buy_prices[node.shop_normal_part]
                        b3 = b3.add_part(node.shop_normal_part, cfg)
                        norm_av = False

                    key = (s3, p1, b3, st1_pwr, norm_av, rare_av)
                    if key not in seen:
                        seen.add(key)
                        results.append((s3, p1, b3, ShopStock(st1_pwr, norm_av, rare_av)))

    return results
