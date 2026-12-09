"""Policies for the one-layer v2 model.

Strategies
----------
oracle          : Oracle-C, exact DP over the fully realized map/event seed.
ce_conservative : CE re-planning, high HP/death penalty.
ce_balanced     : CE re-planning, expected loss for unknown combat.
ce_aggressive   : CE re-planning, low HP/death penalty.
fixed           : plan once at the start, then follow.
greedy          : one-step value/distance greedy.

CE means Certainty Equivalent (a deterministic-equivalent heuristic), not
cross-entropy.
"""

from dataclasses import dataclass
from functools import lru_cache
from typing import Dict, List, Optional, Tuple
import heapq

from config import DEFAULT_CONFIG, GameConfig
from env import (
    Bag,
    MapInstance,
    NodeInfo,
    ShopStock,
    enumerate_shop_actions,
    initial_bag,
    manhattan,
    move_options,
    resolve_node_entry,
    reveal_adjacent,
    shop_transactions,
)


Coord = Tuple[int, int]


@dataclass(frozen=True)
class AgentParams:
    name: str
    mode: str  # "ce", "fixed", "greedy"
    hp_risk_weight: float
    death_penalty: float
    keep_natural: bool
    buy_shelf: bool = False
    buy_hp: bool = False
    hp_priority: bool = False


AGENT_PROFILES: Dict[str, AgentParams] = {
    "ce_conservative": AgentParams(
        "ce_conservative", "ce", hp_risk_weight=1.10, death_penalty=15.0,
        keep_natural=False, buy_hp=True, hp_priority=True,
    ),
    "ce_balanced": AgentParams(
        "ce_balanced", "ce", hp_risk_weight=0.45, death_penalty=8.0,
        keep_natural=False, buy_hp=True, hp_priority=False,
    ),
    "ce_aggressive": AgentParams(
        "ce_aggressive", "ce", hp_risk_weight=0.10, death_penalty=2.0,
        keep_natural=False,
    ),
    "fixed": AgentParams(
        "fixed", "fixed", hp_risk_weight=0.45, death_penalty=8.0,
        keep_natural=True,
    ),
    "greedy": AgentParams(
        "greedy", "greedy", hp_risk_weight=0.50, death_penalty=10.0,
        keep_natural=False,
    ),
}


# ---------------------------------------------------------------------------
# Shared estimation helpers
# ---------------------------------------------------------------------------


def _diff_range_for_node(node: NodeInfo, map_inst: MapInstance, cfg: GameConfig) -> Tuple[int, int]:
    distance = manhattan(node.coord, map_inst.start)
    return cfg.layer.diff_range_for_distance(distance)


def _exact_combat(
    hp: int,
    power: int,
    bag: Bag,
    difficulty: int,
    params: AgentParams,
    cfg: GameConfig,
) -> Tuple[float, float, float, float]:
    """Return (value, hp_cost, power_gain, death_probability) for a known combat."""
    dmg = max(0, difficulty - power)
    if dmg >= hp:
        return -params.death_penalty, float(hp), 0.0, 1.0
    frost_risk = cfg.frost_tree_risk_weight * sum(bag.frost_trees) if dmg > 0 else 0.0
    value = 1.0 - params.hp_risk_weight * dmg - frost_risk
    return value, float(dmg), 1.0, 0.0


def _expected_combat(
    hp: int,
    power: int,
    bag: Bag,
    diff_range: Tuple[int, int],
    params: AgentParams,
    cfg: GameConfig,
) -> Tuple[float, float, float, float]:
    """Expected combat value under a uniform difficulty in diff_range.

    Damage, frost-tree shattering and death are all scenario-wise first, then
    averaged.
    """
    lo, hi = diff_range
    scenarios = list(range(lo, hi + 1))
    if not scenarios:
        return 0.0, 0.0, 0.0, 0.0

    values: List[float] = []
    hp_costs: List[float] = []
    power_gains: List[float] = []
    deaths = 0
    for d in scenarios:
        dmg = max(0, d - power)
        if dmg >= hp:
            values.append(-params.death_penalty)
            hp_costs.append(float(hp))
            power_gains.append(0.0)
            deaths += 1
        else:
            frost_risk = cfg.frost_tree_risk_weight * sum(bag.frost_trees) if dmg > 0 else 0.0
            values.append(1.0 - params.hp_risk_weight * dmg - frost_risk)
            hp_costs.append(float(dmg))
            power_gains.append(1.0)

    n = float(len(scenarios))
    return (
        sum(values) / n,
        sum(hp_costs) / n,
        sum(power_gains) / n,
        deaths / n,
    )


def _expected_encounter(
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    node: NodeInfo,
    map_inst: MapInstance,
    params: AgentParams,
    cfg: GameConfig,
) -> Tuple[float, float, float, float]:
    """Prior expectation for an encounter whose outcome is still hidden."""
    probs = dict(cfg.encounter_probs)
    ambush_range = _diff_range_for_node(node, map_inst, cfg)
    amb_val, amb_dmg, amb_pgain, _ = _expected_combat(
        hp, power, bag, ambush_range, params, cfg
    )

    value = (
        probs["training"] * 1.0
        + probs["scavenge"] * 1.0
        + probs["part"] * 0.6
        + probs["rest"] * 0.4
        + probs["ambush"] * amb_val
    )
    hp_cost = probs["ambush"] * amb_dmg
    power_gain = probs["training"] * 1.0 + probs["ambush"] * amb_pgain
    silver_gain = probs["scavenge"] * 2.0
    return value, hp_cost, power_gain, silver_gain


def _shop_value(
    silver: int,
    power: int,
    hp: int,
    bag: Bag,
    stock: Optional[ShopStock],
    cfg: GameConfig,
) -> float:
    st = stock if stock is not None else ShopStock(
        cfg.shop_power_stock, True, cfg.shop_hp_stock
    )
    if st.power_left <= 0 and not st.shelf_avail and st.hp_left <= 0:
        return -0.2
    avail = silver + sum(bag.travel_furs) + sum(bag.frost_trees)
    buyable = min(st.power_left, avail // cfg.shop_power_price)
    hp_bonus = 0.15 if st.hp_left > 0 and hp < cfg.max_hp else 0.0
    return float(buyable) + hp_bonus + (0.10 if st.shelf_avail else 0.0)


def _estimate_node(
    node: NodeInfo,
    revealed: bool,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    stock: Optional[ShopStock],
    bel_c: float,
    bel_e: float,
    bel_s: float,
    map_inst: MapInstance,
    params: AgentParams,
    cfg: GameConfig,
) -> Tuple[float, float, float, float]:
    """Return (value, expected hp cost, expected power gain, expected silver gain)."""
    if revealed:
        if node.node_type == "combat":
            return _exact_combat(hp, power, bag, node.difficulty, params, cfg)
        if node.node_type == "encounter":
            return _expected_encounter(hp, power, silver, bag, node, map_inst, params, cfg)
        return _shop_value(silver, power, hp, bag, stock, cfg), 0.0, 0.0, 0.0

    # Hypergeometric belief over the still-unrevealed node types.
    c_val, c_dmg, c_pgain, _ = _expected_combat(
        hp, power, bag, _diff_range_for_node(node, map_inst, cfg), params, cfg
    )
    e_val, e_dmg, e_pgain, e_sgain = _expected_encounter(
        hp, power, silver, bag, node, map_inst, params, cfg
    )
    s_val = _shop_value(silver, power, hp, bag, None, cfg)

    value = bel_c * c_val + bel_e * e_val + bel_s * s_val
    hp_cost = bel_c * c_dmg + bel_e * e_dmg
    pgain = bel_c * c_pgain + bel_e * e_pgain
    sgain = bel_e * e_sgain
    return value, hp_cost, pgain, sgain


# ---------------------------------------------------------------------------
# Cell-by-cell movement helpers
# ---------------------------------------------------------------------------


def _next_cell_towards(cur: Coord, target: Coord) -> Coord:
    """One axial grid step toward target, matching actual episode movement."""
    dr = target[0] - cur[0]
    dc = target[1] - cur[1]
    step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
    step_c = 0 if dc == 0 else (1 if dc > 0 else -1)

    if abs(dr) >= abs(dc) and step_r != 0:
        return (cur[0] + step_r, cur[1])
    return (cur[0], cur[1] + step_c)


def _path_cells(cur: Coord, target: Coord) -> List[Coord]:
    """Cells entered when walking from cur to target, excluding cur."""
    cells: List[Coord] = []
    while cur != target:
        cur = _next_cell_towards(cur, target)
        cells.append(cur)
    return cells


def _traverse_path(
    map_inst: MapInstance,
    start: Coord,
    target: Coord,
    hp: float,
    power: float,
    silver: float,
    bag: Bag,
    stocks: Tuple[ShopStock, ...],
    shop_slots: Dict[int, int],
    visited_mask: int,
    revealed_mask: int,
    bel_c: float,
    bel_e: float,
    bel_s: float,
    params: AgentParams,
    cfg: GameConfig,
) -> Optional[Tuple[float, float, float, Bag, Tuple[ShopStock, ...], int, float]]:
    """Project a move cell by cell, resolving every node crossed on the path.

    Returns (hp, power, silver, bag, stocks, visited_mask, score_delta), or
    None if the projected path kills the agent or crosses the exit before the
    requested target.
    """
    score = 0.0
    cur = start
    for cell in _path_cells(start, target):
        if cell == map_inst.exit and target != map_inst.exit:
            return None

        bag = bag.add_steps(1, cfg)
        nid = map_inst.coord_to_idx.get(cell)
        if nid is None:
            continue
        if cell == map_inst.exit:
            break

        node = map_inst.nodes[nid]
        already = bool((visited_mask >> nid) & 1)
        revealed = bool((revealed_mask >> nid) & 1)

        if not revealed:
            if already:
                continue
            val, dmg, pgain, sgain = _estimate_node(
                node, False, int(max(1, round(hp))), int(round(power)),
                int(round(silver)), bag, None, bel_c, bel_e, bel_s,
                map_inst, params, cfg,
            )
            if hp - dmg <= 0.5:
                return None
            hp -= dmg
            power += pgain
            silver += sgain
            score += val
            visited_mask |= 1 << nid
            continue

        if node.node_type == "shop":
            slot = shop_slots.get(nid)
            if slot is not None:
                st = stocks[slot]
                if st.power_left > 0 or st.shelf_avail or st.hp_left > 0:
                    ns, np, nh, nb, nst = shop_transactions(
                        int(round(silver)), int(round(power)),
                        int(max(1, round(hp))), bag, st, node, cfg,
                        keep_natural=params.keep_natural,
                        buy_shelf=params.buy_shelf,
                        buy_hp=params.buy_hp,
                        hp_priority=params.hp_priority,
                    )
                    score += (np - power) + 0.10
                    silver = float(ns)
                    power = float(np)
                    hp = float(nh)
                    bag = nb
                    stocks = stocks[:slot] + (nst,) + stocks[slot + 1:]
            visited_mask |= 1 << nid
        elif not already:
            val, dmg, pgain, sgain = _estimate_node(
                node, True, int(max(1, round(hp))), int(round(power)),
                int(round(silver)), bag, None, bel_c, bel_e, bel_s,
                map_inst, params, cfg,
            )
            if hp - dmg <= 0.5:
                return None
            hp -= dmg
            power += pgain
            silver += sgain
            score += val
            visited_mask |= 1 << nid

    return hp, power, silver, bag, stocks, visited_mask, score


# ---------------------------------------------------------------------------
# CE / fixed / greedy
# ---------------------------------------------------------------------------


def _plan_ce_route(
    map_inst: MapInstance,
    cur_coord: Coord,
    ap_left: int,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    revealed_mask: int,
    visited_mask: int,
    shop_stocks: Dict[int, ShopStock],
    params: AgentParams,
    cfg: GameConfig,
) -> List[int]:
    """Beam search over node routes with projected power, HP and shop stocks."""
    nodes = map_inst.nodes
    rem_c = sum(
        1 for n in nodes
        if n.node_type == "combat" and not ((revealed_mask >> n.node_id) & 1)
    )
    rem_e = sum(
        1 for n in nodes
        if n.node_type == "encounter" and not ((revealed_mask >> n.node_id) & 1)
    )
    rem_s = sum(
        1 for n in nodes
        if n.node_type == "shop" and not ((revealed_mask >> n.node_id) & 1)
    )
    rem_tot = max(1, rem_c + rem_e + rem_s)
    bel_c = rem_c / rem_tot
    bel_e = rem_e / rem_tot
    bel_s = rem_s / rem_tot

    shop_slots = {
        n.node_id: i for i, n in enumerate(n for n in nodes if n.node_type == "shop")
    }
    stock_tuple = tuple(
        shop_stocks.get(
            n.node_id, ShopStock(cfg.shop_power_stock, True, cfg.shop_hp_stock)
        )
        for n in nodes if n.node_type == "shop"
    )

    # State: score, hp, power, silver, bag, coord, ap, visited, stocks, route
    BeamState = Tuple[
        float, float, float, float, Bag, Coord, int, int, Tuple[ShopStock, ...], Tuple[int, ...]
    ]
    beam: List[BeamState] = [
        (0.0, float(hp), float(power), float(silver), bag, cur_coord, ap_left,
         visited_mask, stock_tuple, ())
    ]
    best_score = -1e18
    best_route: Tuple[int, ...] = ()

    for _depth in range(6):
        next_beam: List[BeamState] = []
        for sc, chp, cp, cs, cbag, cpos, cap, vmask, stocks, route in beam:
            # Can we end the run now? The exit path is also walked cell by
            # cell, so nodes crossed on the way are resolved here.
            if manhattan(cpos, map_inst.exit) <= cap:
                finish = _traverse_path(
                    map_inst, cpos, map_inst.exit, chp, cp, cs, cbag, stocks,
                    shop_slots, vmask, revealed_mask, bel_c, bel_e, bel_s,
                    params, cfg,
                )
                if finish is not None:
                    finish_score = sc + finish[6]
                    if finish_score > best_score:
                        best_score = finish_score
                        best_route = route

            for node in nodes:
                nid = node.node_id
                if node.node_type != "shop" and ((vmask >> nid) & 1):
                    continue
                slot = shop_slots.get(nid)
                if node.node_type == "shop":
                    if slot is None:
                        continue
                    st = stocks[slot]
                    if st.power_left <= 0 and not st.shelf_avail and st.hp_left <= 0:
                        continue

                d_to = manhattan(cpos, node.coord)
                if d_to <= 0 or d_to > cap:
                    continue
                nap = cap - d_to

                moved = _traverse_path(
                    map_inst, cpos, node.coord, chp, cp, cs, cbag, stocks,
                    shop_slots, vmask, revealed_mask, bel_c, bel_e, bel_s,
                    params, cfg,
                )
                if moved is None:
                    continue
                nhp, np, ns, nb, nstocks, nvmask, delta = moved

                # The remaining route must be able to finish safely and within
                # the remaining AP.
                if manhattan(node.coord, map_inst.exit) > nap:
                    continue
                finish_after = _traverse_path(
                    map_inst, node.coord, map_inst.exit, nhp, np, ns, nb,
                    nstocks, shop_slots, nvmask, revealed_mask,
                    bel_c, bel_e, bel_s, params, cfg,
                )
                if finish_after is None:
                    continue

                next_beam.append(
                    (sc + delta, nhp, np, ns, nb, node.coord,
                     nap, nvmask, nstocks, route + (nid,))
                )

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:24]

    return list(best_route)


def _step_towards(cur: Coord, target: Coord, bag: Bag) -> Tuple[Coord, int, Bag]:
    """One axial grid step toward target."""
    return _next_cell_towards(cur, target), 1, bag


def _run_partial_episode(
    map_inst: MapInstance,
    params: AgentParams,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> Tuple[int, bool]:
    """Run one policy on one realized map/event seed."""
    cur = map_inst.start
    ap = cfg.layer.ap
    hp = cfg.init_hp
    power = cfg.init_power
    silver = cfg.init_silver
    bag = initial_bag(cfg)

    revealed_mask = reveal_adjacent(cur, map_inst.nodes, 0)
    visited_mask = 0
    shop_stocks: Dict[int, ShopStock] = {
        n.node_id: ShopStock(cfg.shop_power_stock, True, cfg.shop_hp_stock)
        for n in map_inst.nodes if n.node_type == "shop"
    }

    planned_route: List[int] = []
    if params.mode == "fixed":
        planned_route = _plan_ce_route(
            map_inst, cur, ap, hp, power, silver, bag,
            revealed_mask, visited_mask, shop_stocks, params, cfg,
        )

    safety = 0
    while cur != map_inst.exit:
        safety += 1
        if safety > 64:
            return 0, False

        can_reach_exit = any(
            ap_cost <= ap for ap_cost, _, _ in move_options(cur, map_inst.exit, bag)
        )
        if not can_reach_exit:
            return 0, False

        target_coord = map_inst.exit
        if params.mode == "ce":
            route = _plan_ce_route(
                map_inst, cur, ap, hp, power, silver, bag,
                revealed_mask, visited_mask, shop_stocks, params, cfg,
            )
            if route:
                target_coord = map_inst.nodes[route[0]].coord
        elif params.mode == "fixed":
            while planned_route and cur == map_inst.nodes[planned_route[0]].coord:
                planned_route.pop(0)
            while planned_route and (
                map_inst.nodes[planned_route[0]].node_type != "shop"
                and ((visited_mask >> planned_route[0]) & 1)
            ):
                planned_route.pop(0)
            if planned_route:
                cand = map_inst.nodes[planned_route[0]]
                can_go = any(
                    ac_to <= ap and any(ac_ex <= ap - ac_to for ac_ex, _, _ in move_options(cand.coord, map_inst.exit, bag))
                    for ac_to, _, _ in move_options(cur, cand.coord, bag)
                )
                if can_go:
                    target_coord = cand.coord
                else:
                    planned_route = []
        elif params.mode == "greedy":
            rem_c = sum(
                1 for n in map_inst.nodes
                if n.node_type == "combat" and not ((revealed_mask >> n.node_id) & 1)
            )
            rem_e = sum(
                1 for n in map_inst.nodes
                if n.node_type == "encounter" and not ((revealed_mask >> n.node_id) & 1)
            )
            rem_s = sum(
                1 for n in map_inst.nodes
                if n.node_type == "shop" and not ((revealed_mask >> n.node_id) & 1)
            )
            rem_tot = max(1, rem_c + rem_e + rem_s)
            bel_c, bel_e, bel_s = rem_c / rem_tot, rem_e / rem_tot, rem_s / rem_tot

            shop_slots = {
                n.node_id: i for i, n in enumerate(
                    n for n in map_inst.nodes if n.node_type == "shop"
                )
            }
            stocks = tuple(
                shop_stocks.get(
                    n.node_id, ShopStock(cfg.shop_power_stock, True, cfg.shop_hp_stock)
                )
                for n in map_inst.nodes if n.node_type == "shop"
            )

            best_score = -1e18
            for node in map_inst.nodes:
                nid = node.node_id
                if node.node_type != "shop" and ((visited_mask >> nid) & 1):
                    continue
                slot = shop_slots.get(nid)
                if node.node_type == "shop":
                    if slot is None:
                        continue
                    st = stocks[slot]
                    if st.power_left <= 0 and not st.shelf_avail and st.hp_left <= 0:
                        continue

                d_to = manhattan(cur, node.coord)
                if d_to <= 0 or d_to > ap:
                    continue

                moved = _traverse_path(
                    map_inst, cur, node.coord, hp, power, silver, bag, stocks,
                    shop_slots, visited_mask, revealed_mask, bel_c, bel_e, bel_s,
                    params, cfg,
                )
                if moved is None:
                    continue
                nhp, np, ns, nb, nstocks, nvmask, delta = moved

                if manhattan(node.coord, map_inst.exit) > ap - d_to:
                    continue
                finish = _traverse_path(
                    map_inst, node.coord, map_inst.exit, nhp, np, ns, nb,
                    nstocks, shop_slots, nvmask, revealed_mask,
                    bel_c, bel_e, bel_s, params, cfg,
                )
                if finish is None:
                    continue

                score = delta / max(1, d_to)
                if score > best_score:
                    best_score = score
                    target_coord = node.coord

        if cur == target_coord:
            target_coord = map_inst.exit

        nxt, ap_cost, moved_bag = _step_towards(cur, target_coord, bag)
        ap -= ap_cost
        cur = nxt
        bag = moved_bag.add_steps(1, cfg)
        revealed_mask = reveal_adjacent(cur, map_inst.nodes, revealed_mask)

        nid = map_inst.coord_to_idx.get(cur)
        if nid is None:
            continue
        node = map_inst.nodes[nid]
        already = bool((visited_mask >> nid) & 1)

        if node.node_type == "shop":
            # Shops may be entered repeatedly; stock is persistent.
            st = shop_stocks[nid]
            if st.power_left > 0 or st.shelf_avail or st.hp_left > 0:
                silver, power, hp, bag, new_st = shop_transactions(
                    silver, power, hp, bag, st, node, cfg,
                    keep_natural=params.keep_natural, buy_shelf=params.buy_shelf,
                    buy_hp=params.buy_hp, hp_priority=params.hp_priority,
                )
                shop_stocks[nid] = new_st
            visited_mask |= 1 << nid
        elif not already:
            visited_mask |= 1 << nid
            hp, power, silver, bag, alive = resolve_node_entry(
                node, hp, power, silver, bag, cfg
            )
            if not alive:
                return 0, False

    return power, True


def run_episode(
    map_inst: MapInstance,
    profile_name: str,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> Tuple[int, bool]:
    params = AGENT_PROFILES[profile_name]
    return _run_partial_episode(map_inst, params, cfg)


# ---------------------------------------------------------------------------
# Oracle-C: exact DP over the realized map/event seed
# ---------------------------------------------------------------------------


def solve_oracle_kbest(
    map_inst: MapInstance,
    k: int = 3,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> List[int]:
    """Return the k best distinct route values for one realized map/event.

    A route is a cell-by-cell action sequence: grid moves, plus the shop
    sell/buy choice made when a shop cell is entered. The DP stores the top-k
    suffix values at every state and merges them backwards. Duplicate
    successor states reached by different shop actions are counted once.
    If fewer than k successful routes exist, the returned list is shorter;
    if no route reaches the exit, [0] is returned.
    """
    if k < 1:
        raise ValueError("k must be at least 1")

    nodes = map_inst.nodes
    node_at = {n.coord: n for n in nodes}
    shop_ids = [n.node_id for n in nodes if n.node_type == "shop"]
    shop_slot = {nid: i for i, nid in enumerate(shop_ids)}
    init_stocks = tuple(
        ShopStock(cfg.shop_power_stock, True, cfg.shop_hp_stock) for _ in shop_ids
    )
    start_bag = initial_bag(cfg)
    start = map_inst.start
    exit_coord = map_inst.exit

    neighbors: Dict[Coord, List[Coord]] = {}
    for r in range(cfg.layer.rows):
        for c in range(cfg.layer.cols):
            pos = (r, c)
            nbrs: List[Coord] = []
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                q = (r + dr, c + dc)
                if 0 <= q[0] < cfg.layer.rows and 0 <= q[1] < cfg.layer.cols:
                    nbrs.append(q)
            neighbors[pos] = nbrs

    @lru_cache(maxsize=None)
    def best(
        pos: Coord,
        visited: int,
        ap: int,
        hp: int,
        power: int,
        silver: int,
        bag: Bag,
        stocks: Tuple[ShopStock, ...],
    ) -> Tuple[int, ...]:
        if pos == exit_coord:
            return (power,)
        if ap <= 0:
            return ()

        candidates: List[int] = []
        seen_successors = set()

        def add_successor(
            nxt: Coord,
            nvisited: int,
            nap: int,
            nhp: int,
            npower: int,
            nsilver: int,
            nbag: Bag,
            nstocks: Tuple[ShopStock, ...],
        ) -> None:
            key = (nxt, nvisited, nap, nhp, npower, nsilver, nbag, nstocks)
            if key in seen_successors:
                return
            seen_successors.add(key)
            candidates.extend(best(*key))

        for nxt in neighbors[pos]:
            nap = ap - 1
            nbag = bag.add_steps(1, cfg)
            node = node_at.get(nxt)

            if node is None:
                add_successor(nxt, visited, nap, hp, power, silver, nbag, stocks)
                continue

            nid = node.node_id
            if node.node_type == "shop":
                slot = shop_slot[nid]
                st = stocks[slot]
                if st.power_left > 0 or st.shelf_avail or st.hp_left > 0:
                    for ns, np, nh, nb, nst in enumerate_shop_actions(
                        silver, power, hp, nbag, st, node, cfg
                    ):
                        new_stocks = stocks[:slot] + (nst,) + stocks[slot + 1:]
                        add_successor(
                            nxt, visited | (1 << nid), nap, nh, np, ns, nb,
                            new_stocks,
                        )
                else:
                    add_successor(
                        nxt, visited | (1 << nid), nap, hp, power, silver,
                        nbag, stocks,
                    )
            elif (visited >> nid) & 1:
                add_successor(nxt, visited, nap, hp, power, silver, nbag, stocks)
            else:
                nhp, np, ns, nb, alive = resolve_node_entry(
                    node, hp, power, silver, nbag, cfg
                )
                if alive:
                    add_successor(
                        nxt, visited | (1 << nid), nap, nhp, np, ns, nb,
                        stocks,
                    )

        if not candidates:
            return ()
        if len(candidates) > k:
            return tuple(heapq.nlargest(k, candidates))
        candidates.sort(reverse=True)
        return tuple(candidates)

    vals = best(
        start, 0, cfg.layer.ap, cfg.init_hp, cfg.init_power,
        cfg.init_silver, start_bag, init_stocks,
    )
    if not vals:
        return [0]
    return [int(v) for v in vals]


def solve_oracle_c(map_inst: MapInstance, cfg: GameConfig = DEFAULT_CONFIG) -> int:
    """Best-route Oracle value; kept as the k=1 compatibility wrapper."""
    vals = solve_oracle_kbest(map_inst, k=1, cfg=cfg)
    return int(vals[0]) if vals else 0
