"""Environment and rule resolution for the one-layer v2 model."""

from dataclasses import dataclass, replace
from typing import Dict, List, Optional, Sequence, Tuple
import random

from config import DEFAULT_CONFIG, GameConfig, LayerConfig


Coord = Tuple[int, int]
Part = str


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
    # Encounter outcome is realized only after an event seed is drawn.
    encounter_outcome: str = ""
    encounter_part: str = ""
    encounter_diff: int = 0
    # One merged shop shelf.
    shop_part: str = ""


@dataclass(frozen=True)
class LayerLayout:
    map_seed: int
    rows: int
    cols: int
    start: Coord
    exit: Coord
    nodes: Tuple[NodeInfo, ...]
    coord_to_idx: Dict[Coord, int]


@dataclass(frozen=True)
class MapInstance:
    map_seed: int
    event_seed: int
    start: Coord
    exit: Coord
    nodes: Tuple[NodeInfo, ...]
    coord_to_idx: Dict[Coord, int]


@dataclass(frozen=True)
class Bag:
    frost_trees: Tuple[int, ...] = ()   # current sell value per tree
    travel_furs: Tuple[int, ...] = ()   # current sell value per fur

    @property
    def count(self) -> int:
        return len(self.frost_trees) + len(self.travel_furs)

    def add_steps(self, steps: int, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        if steps <= 0 or not self.travel_furs:
            return self
        bonus = steps * cfg.travel_fur_step_bonus
        return replace(self, travel_furs=tuple(v + bonus for v in self.travel_furs))

    def after_combat(self, perfect: bool, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        if not self.frost_trees:
            return self
        if perfect:
            return replace(
                self,
                frost_trees=tuple(v + cfg.frost_tree_step_bonus for v in self.frost_trees),
            )
        return replace(self, frost_trees=())

    def total_sell_value(self, cfg: GameConfig = DEFAULT_CONFIG) -> int:
        return sum(self.frost_trees) + sum(self.travel_furs)

    def add_part(self, part: Part, cfg: GameConfig = DEFAULT_CONFIG) -> "Bag":
        """Add a natural item if there is space, otherwise drop a worse item."""
        if part == "frost_tree":
            new_val = cfg.frost_tree_base_value
        elif part == "travel_fur":
            new_val = cfg.travel_fur_base_value
        else:
            return self

        if self.count < cfg.bag_capacity:
            if part == "frost_tree":
                return replace(self, frost_trees=tuple(sorted(self.frost_trees + (new_val,))))
            return replace(self, travel_furs=tuple(sorted(self.travel_furs + (new_val,))))

        if self.travel_furs and self.travel_furs[0] < new_val:
            return replace(self, travel_furs=self.travel_furs[1:]).add_part(part, cfg)
        return self


@dataclass(frozen=True)
class ShopStock:
    power_left: int = 2
    shelf_avail: bool = True
    hp_left: int = 1


def initial_bag(cfg: GameConfig = DEFAULT_CONFIG) -> Bag:
    return Bag(
        frost_trees=(),
        travel_furs=(cfg.travel_fur_base_value,) * cfg.init_travel_fur,
    )


def _weighted_choice(rng: random.Random, choices: Sequence[Tuple[str, float]]) -> str:
    r = rng.random()
    cum = 0.0
    for name, prob in choices:
        cum += prob
        if r <= cum:
            return name
    return choices[-1][0]


def _sample_encounter(
    rng: random.Random,
    cfg: GameConfig,
    diff_range: Tuple[int, int],
) -> Tuple[str, str, int]:
    outcome = _weighted_choice(rng, cfg.encounter_probs)
    part = ""
    ambush_d = 0
    if outcome == "part":
        part = _weighted_choice(rng, cfg.encounter_part_probs)
    elif outcome == "ambush":
        ambush_d = rng.randint(diff_range[0], diff_range[1])
    return outcome, part, ambush_d


def generate_map_layout(
    map_seed: int,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> LayerLayout:
    """Generate the fixed layout/type/difficulty of one map.

    Encounter outcomes and the shop shelf are deliberately NOT drawn here;
    they are realized separately from an event seed so that one map can be
    replayed with multiple event seeds (CRN).
    """
    lcfg = cfg.layer
    rng = random.Random(f"layout:{map_seed}")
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
            distance = manhattan(coord, lcfg.start)
            lo, hi = lcfg.diff_range_for_distance(distance)
            nodes.append(
                NodeInfo(
                    node_id=idx,
                    coord=coord,
                    node_type="combat",
                    difficulty=rng.randint(lo, hi),
                )
            )
        else:
            nodes.append(NodeInfo(node_id=idx, coord=coord, node_type=ntype))

    return LayerLayout(
        map_seed=map_seed,
        rows=lcfg.rows,
        cols=lcfg.cols,
        start=lcfg.start,
        exit=lcfg.exit,
        nodes=tuple(nodes),
        coord_to_idx={n.coord: n.node_id for n in nodes},
    )


def realize_events(
    layout: LayerLayout,
    event_seed: int,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> MapInstance:
    """Draw encounter outcomes and shop shelves for a fixed map layout."""
    rng = random.Random(f"events:{layout.map_seed}:{event_seed}")
    nodes: List[NodeInfo] = []
    for node in layout.nodes:
        if node.node_type == "encounter":
            distance = manhattan(node.coord, layout.start)
            diff_range = cfg.layer.diff_range_for_distance(distance)
            out, part, ambush_d = _sample_encounter(rng, cfg, diff_range)
            nodes.append(
                replace(
                    node,
                    encounter_outcome=out,
                    encounter_part=part,
                    encounter_diff=ambush_d,
                )
            )
        elif node.node_type == "shop":
            nodes.append(replace(node, shop_part=_weighted_choice(rng, cfg.shop_shelf_probs)))
        else:
            nodes.append(node)

    return MapInstance(
        map_seed=layout.map_seed,
        event_seed=event_seed,
        start=layout.start,
        exit=layout.exit,
        nodes=tuple(nodes),
        coord_to_idx={n.coord: n.node_id for n in nodes},
    )


def generate_map_instance(
    map_seed: int,
    event_seed: int,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> MapInstance:
    return realize_events(generate_map_layout(map_seed, cfg), event_seed, cfg)


def resolve_combat(
    hp: int,
    power: int,
    diff: int,
    bag: Bag,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> Tuple[int, int, Bag, bool]:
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
    """Resolve a combat/encounter node. Returns (hp, power, silver, bag, alive)."""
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


def natural_sell_options(
    bag: Bag,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> List[Tuple[int, Bag]]:
    """All subsets of frost trees and travel furs that can be sold."""
    items: List[Tuple[str, int, int]] = []
    for i, v in enumerate(bag.frost_trees):
        items.append(("frost", i, v))
    for i, v in enumerate(bag.travel_furs):
        items.append(("travel", i, v))

    results: List[Tuple[int, Bag]] = []
    for mask in range(1 << len(items)):
        sold_frost = set()
        sold_travel = set()
        gain = 0
        for j, (kind, idx, value) in enumerate(items):
            if (mask >> j) & 1:
                gain += value
                if kind == "frost":
                    sold_frost.add(idx)
                else:
                    sold_travel.add(idx)
        kept_frost = tuple(v for i, v in enumerate(bag.frost_trees) if i not in sold_frost)
        kept_travel = tuple(v for i, v in enumerate(bag.travel_furs) if i not in sold_travel)
        results.append((gain, Bag(kept_frost, kept_travel)))
    return results


def _buy_hp_units(silver: int, hp: int, hp_left: int, cfg: GameConfig) -> Tuple[int, int, int]:
    while hp_left > 0 and hp < cfg.max_hp and silver >= cfg.shop_hp_price:
        silver -= cfg.shop_hp_price
        hp += 1
        hp_left -= 1
    return silver, hp, hp_left


def shop_transactions(
    silver: int,
    power: int,
    hp: int,
    bag: Bag,
    stock: ShopStock,
    node: NodeInfo,
    cfg: GameConfig = DEFAULT_CONFIG,
    keep_natural: bool = False,
    buy_shelf: bool = False,
    buy_hp: bool = False,
    hp_priority: bool = False,
) -> Tuple[int, int, int, Bag, ShopStock]:
    """Deterministic shop policy for heuristic policies."""
    s = silver
    p = power
    h = hp
    b = bag
    power_left = stock.power_left
    shelf_avail = stock.shelf_avail
    hp_left = stock.hp_left

    if not keep_natural:
        s += sum(b.frost_trees) + sum(b.travel_furs)
        b = replace(b, frost_trees=(), travel_furs=())

    if buy_shelf and shelf_avail and node.shop_part:
        price = cfg.part_buy_prices[node.shop_part]
        if s >= price:
            nb = b.add_part(node.shop_part, cfg)
            if nb != b:
                s -= price
                b = nb
                shelf_avail = False

    if buy_hp and hp_priority:
        s, h, hp_left = _buy_hp_units(s, h, hp_left, cfg)

    while power_left > 0 and s >= cfg.shop_power_price:
        s -= cfg.shop_power_price
        p += 1
        power_left -= 1

    if buy_hp and not hp_priority:
        s, h, hp_left = _buy_hp_units(s, h, hp_left, cfg)

    return s, p, h, b, ShopStock(power_left, shelf_avail, hp_left)


def enumerate_shop_actions(
    silver: int,
    power: int,
    hp: int,
    bag: Bag,
    stock: ShopStock,
    node: NodeInfo,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> List[Tuple[int, int, int, Bag, ShopStock]]:
    """Exact shop choices: sell naturals, buy HP/power/shelf in any amount."""
    results: List[Tuple[int, int, int, Bag, ShopStock]] = []
    seen = set()

    for sell_gain, sold_bag in natural_sell_options(bag, cfg):
        s0 = silver + sell_gain
        max_hp_buy = min(stock.hp_left, cfg.max_hp - hp, s0 // cfg.shop_hp_price)

        for buy_hp in range(max_hp_buy + 1):
            s_hp = s0 - buy_hp * cfg.shop_hp_price
            h1 = hp + buy_hp
            hp_left = stock.hp_left - buy_hp

            for buy_power in range(stock.power_left + 1):
                cost_power = buy_power * cfg.shop_power_price
                if cost_power > s_hp:
                    break
                s1 = s_hp - cost_power
                p1 = power + buy_power
                power_left = stock.power_left - buy_power

                shelf_choices = [False]
                if stock.shelf_avail and s1 >= cfg.part_buy_prices[node.shop_part]:
                    shelf_choices.append(True)

                for buy_shelf in shelf_choices:
                    s2 = s1
                    b2 = sold_bag
                    shelf_avail = stock.shelf_avail
                    if buy_shelf:
                        nb = sold_bag.add_part(node.shop_part, cfg)
                        if nb == sold_bag:
                            continue
                        s2 -= cfg.part_buy_prices[node.shop_part]
                        b2 = nb
                        shelf_avail = False

                    key = (s2, p1, h1, b2, power_left, shelf_avail, hp_left)
                    if key not in seen:
                        seen.add(key)
                        results.append(
                            (s2, p1, h1, b2, ShopStock(power_left, shelf_avail, hp_left))
                        )

    return results


def move_options(a: Coord, b: Coord, bag: Bag) -> List[Tuple[int, int, Bag]]:
    """All legal ways to move between two cells without a standard engine."""
    ap_cost = manhattan(a, b)
    return [(ap_cost, ap_cost, bag)]


def min_move_cost(a: Coord, b: Coord, bag: Bag) -> Tuple[int, int, Bag]:
    return move_options(a, b, bag)[0]


def reveal_adjacent(pos: Coord, nodes: Sequence[NodeInfo], revealed_mask: int) -> int:
    for node in nodes:
        if manhattan(pos, node.coord) <= 1:
            revealed_mask |= 1 << node.node_id
    return revealed_mask
