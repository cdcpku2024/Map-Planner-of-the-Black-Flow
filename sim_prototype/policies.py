"""Oracle solver and partial-observability policies (CE variants, Fixed, Greedy)."""

import heapq
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from config import DEFAULT_CONFIG, GameConfig, LayerConfig
from env import (
    Bag,
    Coord,
    LayerMap,
    MapInstance,
    NodeInfo,
    ShopStock,
    chebyshev,
    enumerate_shop_pareto,
    manhattan,
    resolve_node_entry,
    shop_transactions,
)


# ---------------------------------------------------------------------------
# Movement cost helper (supports normal + standard engine diagonal shortcuts)
# ---------------------------------------------------------------------------

def min_move_cost(a: Coord, b: Coord, bag: Bag) -> Tuple[int, int, Bag]:
    """Return (ap_cost, steps_taken, new_bag_after_engine_uses) using normal + engine."""
    dr = abs(a[0] - b[0])
    dc = abs(a[1] - b[1])
    d_man = dr + dc
    d_cheb = max(dr, dc)
    diags_needed = d_man - d_cheb
    if diags_needed == 0 or not bag.engines:
        return d_man, d_man, bag

    # Each engine use turns 1 diagonal (2 AP) into 1 AP, saving 1 AP and 1 step
    total_eng_uses = sum(bag.engines)
    used = min(diags_needed, total_eng_uses)
    if used == 0:
        return d_man, d_man, bag

    rem_to_consume = used
    new_eng = []
    for u in bag.engines:
        if rem_to_consume > 0:
            take = min(u, rem_to_consume)
            rem_to_consume -= take
            if u - take > 0:
                new_eng.append(u - take)
        else:
            new_eng.append(u)
    new_bag = Bag(tuple(sorted(new_eng)), bag.jetpacks, bag.frost_trees, bag.travel_furs)
    ap_cost = d_man - used
    return ap_cost, ap_cost, new_bag


# ---------------------------------------------------------------------------
# 1. A Posteriori Oracle Solver (L1 Exact Pareto + L2 Branch-and-Bound)
# ---------------------------------------------------------------------------

def _pareto_prune_states(
    states: List[Tuple[int, int, int, Bag]],
) -> List[Tuple[int, int, int, Bag]]:
    """Prune dominated (hp, power, silver, bag) states at layer exit."""
    # Sort descending by power, hp, silver
    states_sorted = sorted(states, key=lambda x: (x[1], x[0], x[2], x[3].total_sell_value()), reverse=True)
    kept: List[Tuple[int, int, int, Bag]] = []
    for cand in states_sorted:
        hp, p, s, b = cand
        dominated = False
        for k_hp, k_p, k_s, k_b in kept:
            if (
                k_hp >= hp
                and k_p >= p
                and k_s >= s
                and k_b.jetpacks >= b.jetpacks
                and sum(k_b.engines) >= sum(b.engines)
                and k_b.total_sell_value() >= b.total_sell_value()
                and len(k_b.frost_trees) >= len(b.frost_trees)
            ):
                dominated = True
                break
        if not dominated:
            kept.append(cand)
        if len(kept) >= 40:
            break
    return kept


def _solve_layer1_oracle(l1: LayerMap, cfg: GameConfig) -> List[Tuple[int, int, int, Bag]]:
    """Beam + Pareto search over Layer 1 (AP=8) returning top Pareto-optimal exit states."""
    start_bag = Bag(travel_furs=(cfg.travel_fur_base_value,) * cfg.init_travel_fur)
    shop_ids = [n.node_id for n in l1.nodes if n.node_type == "shop"]
    shop_id_to_slot = {nid: idx for idx, nid in enumerate(shop_ids)}
    init_stocks = tuple(ShopStock(cfg.shop_power_stock, True, True) for _ in shop_ids)

    # Beam search by number of node visits (depth 0..6)
    beam = [(-1, l1.cfg.ap, cfg.init_hp, cfg.init_power, cfg.init_silver, start_bag, 0, init_stocks)]
    exit_states: List[Tuple[int, int, int, Bag]] = []

    for _depth in range(7):
        next_beam = []
        for pos_id, ap, hp, p, s, bag, mask, stocks in beam:
            cur_coord = l1.cfg.start if pos_id == -1 else l1.nodes[pos_id].coord

            # Record direct exit
            ap_exit, steps_exit, bag_exit = min_move_cost(cur_coord, l1.cfg.exit, bag)
            if ap_exit <= ap:
                exit_states.append((hp, p, s, bag_exit.add_steps(steps_exit, cfg)))
            if bag.jetpacks > 0:
                bag_jp = Bag(bag.engines, bag.jetpacks - 1, bag.frost_trees, bag.travel_furs).add_steps(1, cfg)
                exit_states.append((hp, p, s, bag_jp))

            for node in l1.nodes:
                nid = node.node_id
                is_visited = (mask >> nid) & 1
                if is_visited and node.node_type != "shop":
                    continue

                move_modes = []
                ap_m, st_m, b_m = min_move_cost(cur_coord, node.coord, bag)
                if ap_m <= ap:
                    move_modes.append((ap - ap_m, b_m.add_steps(st_m, cfg)))
                if bag.jetpacks > 0 and pos_id != nid:
                    b_jp = Bag(bag.engines, bag.jetpacks - 1, bag.frost_trees, bag.travel_furs).add_steps(1, cfg)
                    move_modes.append((ap, b_jp))

                for new_ap, moved_bag in move_modes:
                    ap_to_exit, _, _ = min_move_cost(node.coord, l1.cfg.exit, moved_bag)
                    if ap_to_exit > new_ap and moved_bag.jetpacks == 0:
                        continue
                    new_mask = mask | (1 << nid)
                    if node.node_type == "shop":
                        slot = shop_id_to_slot[nid]
                        st = stocks[slot]
                        for ns, np, nb, nst in enumerate_shop_pareto(s, p, moved_bag, st, node, cfg):
                            new_stocks = stocks[:slot] + (nst,) + stocks[slot + 1 :]
                            next_beam.append((nid, new_ap, hp, np, ns, nb, new_mask, new_stocks))
                    else:
                        nhp, np, ns, nb, alive = resolve_node_entry(node, hp, p, s, moved_bag, cfg)
                        if alive:
                            next_beam.append((nid, new_ap, nhp, np, ns, nb, new_mask, stocks))

        if not next_beam:
            break
        # Score states for beam pruning
        next_beam.sort(
            key=lambda st: (st[3] + 0.35 * st[2] + 0.4 * (st[4] + st[5].total_sell_value(cfg)) + 1.2 * st[5].jetpacks),
            reverse=True,
        )
        # Deduplicate by (pos, mask, ap, hp, p, s)
        seen_b = set()
        pruned = []
        for st in next_beam:
            k = (st[0], st[1], st[2], st[3], st[4], st[5].jetpacks, st[5].total_sell_value(cfg) // 2, st[6])
            if k not in seen_b:
                seen_b.add(k)
                pruned.append(st)
            if len(pruned) >= 120:
                break
        beam = pruned

    return _pareto_prune_states(exit_states)


def solve_oracle(map_inst: MapInstance, cfg: GameConfig = DEFAULT_CONFIG) -> int:
    """Two-layer full-information Oracle using L1 Pareto + L2 Beam Search."""
    l1_exits = _solve_layer1_oracle(map_inst.layer1, cfg)
    if not l1_exits:
        return 0

    l2 = map_inst.layer2
    shop_ids = [n.node_id for n in l2.nodes if n.node_type == "shop"]
    shop_id_to_slot = {nid: idx for idx, nid in enumerate(shop_ids)}
    init_stocks = tuple(ShopStock(cfg.shop_power_stock, True, True) for _ in shop_ids)

    best_final = 0
    beam = [
        (-1, l2.cfg.ap, hp, p, s, bag, 0, init_stocks)
        for hp, p, s, bag in l1_exits
    ]

    for _depth in range(10):
        next_beam = []
        for pos_id, ap, hp, p, s, bag, mask, stocks in beam:
            cur_coord = l2.cfg.start if pos_id == -1 else l2.nodes[pos_id].coord

            ap_exit, _, _ = min_move_cost(cur_coord, l2.cfg.exit, bag)
            if ap_exit <= ap or bag.jetpacks > 0:
                if p > best_final:
                    best_final = p

            for node in l2.nodes:
                nid = node.node_id
                is_visited = (mask >> nid) & 1
                if is_visited and node.node_type != "shop":
                    continue

                move_modes = []
                ap_m, st_m, b_m = min_move_cost(cur_coord, node.coord, bag)
                if ap_m <= ap:
                    move_modes.append((ap - ap_m, b_m.add_steps(st_m, cfg)))
                if bag.jetpacks > 0 and pos_id != nid:
                    b_jp = Bag(bag.engines, bag.jetpacks - 1, bag.frost_trees, bag.travel_furs).add_steps(1, cfg)
                    move_modes.append((ap, b_jp))

                for new_ap, moved_bag in move_modes:
                    ap_to_exit, _, _ = min_move_cost(node.coord, l2.cfg.exit, moved_bag)
                    if ap_to_exit > new_ap and moved_bag.jetpacks == 0:
                        continue
                    new_mask = mask | (1 << nid)
                    if node.node_type == "shop":
                        slot = shop_id_to_slot[nid]
                        st = stocks[slot]
                        for ns, np, nb, nst in enumerate_shop_pareto(s, p, moved_bag, st, node, cfg):
                            new_stocks = stocks[:slot] + (nst,) + stocks[slot + 1 :]
                            next_beam.append((nid, new_ap, hp, np, ns, nb, new_mask, new_stocks))
                    else:
                        nhp, np, ns, nb, alive = resolve_node_entry(node, hp, p, s, moved_bag, cfg)
                        if alive:
                            next_beam.append((nid, new_ap, nhp, np, ns, nb, new_mask, stocks))

        if not next_beam:
            break
        next_beam.sort(
            key=lambda st: (st[3] + 0.15 * st[2] + 0.35 * min(4, st[4] + st[5].total_sell_value(cfg)) + 0.8 * st[5].jetpacks + 0.1 * st[1]),
            reverse=True,
        )
        seen_b = set()
        pruned = []
        for st in next_beam:
            k = (st[0], st[1], st[2], st[3], st[4], st[5].jetpacks, st[5].total_sell_value(cfg) // 2, st[6])
            if k not in seen_b:
                seen_b.add(k)
                pruned.append(st)
            if len(pruned) >= 220:
                break
        beam = pruned

    # Check any remaining beam states at exit
    for pos_id, ap, hp, p, s, bag, mask, stocks in beam:
        cur_coord = l2.cfg.start if pos_id == -1 else l2.nodes[pos_id].coord
        ap_exit, _, _ = min_move_cost(cur_coord, l2.cfg.exit, bag)
        if ap_exit <= ap or bag.jetpacks > 0:
            if p > best_final:
                best_final = p

    return best_final


# ---------------------------------------------------------------------------
# 2. Partial-Observability Policies (CE Variants, Fixed Route, Greedy)
# ---------------------------------------------------------------------------

@dataclass
class AgentParams:
    name: str
    mode: str               # "ce", "fixed", "greedy"
    hp_risk_weight: float   # penalty per expected HP lost
    death_penalty: float    # penalty if survival risk is high
    keep_natural_early: bool


AGENT_PROFILES = {
    "ce_balanced": AgentParams("ce_balanced", "ce", hp_risk_weight=0.45, death_penalty=8.0, keep_natural_early=True),
    "ce_conservative": AgentParams("ce_conservative", "ce", hp_risk_weight=1.10, death_penalty=15.0, keep_natural_early=False),
    "ce_aggressive": AgentParams("ce_aggressive", "ce", hp_risk_weight=0.10, death_penalty=2.0, keep_natural_early=True),
    "fixed": AgentParams("fixed", "fixed", hp_risk_weight=0.45, death_penalty=8.0, keep_natural_early=True),
    "greedy": AgentParams("greedy", "greedy", hp_risk_weight=0.50, death_penalty=10.0, keep_natural_early=False),
}


def _estimate_node_value(
    node: NodeInfo,
    revealed: bool,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    shop_stock: Optional[ShopStock],
    bel_c: float,
    bel_e: float,
    bel_s: float,
    lcfg: LayerConfig,
    params: AgentParams,
    cfg: GameConfig,
) -> Tuple[float, float]:
    """Return (expected_power_equivalent_value, expected_hp_cost) of visiting node."""
    if revealed:
        if node.node_type == "combat":
            dmg = max(0, node.difficulty - power)
            if dmg >= hp:
                return -params.death_penalty, float(hp)
            frost_risk = 0.25 * sum(bag.frost_trees) if (dmg > 0 and bag.frost_trees) else 0.0
            val = 1.0 - params.hp_risk_weight * dmg - frost_risk
            return val, float(dmg)
        if node.node_type == "encounter":
            # Encounter outcome is hidden until entered! Use prior expectation
            avg_d = 0.5 * (lcfg.diff_range[0] + lcfg.diff_range[1])
            exp_dmg = 0.10 * max(0.0, avg_d - power)
            if exp_dmg >= hp * 0.8:
                return 0.1, exp_dmg
            # 35% +1P, 25% +2银(~1P), 20% part(~0.5P), 10% +1HP, 10% ambush(+1P - dmg)
            exp_val = 0.35 * 1.0 + 0.25 * 1.0 + 0.20 * 0.5 + 0.10 * 0.4 + 0.10 * (1.0 - params.hp_risk_weight * max(0.0, avg_d - power))
            return exp_val, exp_dmg
        if node.node_type == "shop":
            st = shop_stock if shop_stock is not None else ShopStock(cfg.shop_power_stock, True, True)
            if st.power_left <= 0:
                return -0.5, 0.0
            avail_silver = silver + sum(bag.travel_furs) + sum(bag.frost_trees)
            buyable_p = min(st.power_left, avail_silver // cfg.shop_power_price)
            return float(buyable_p) + 0.15, 0.0

    # Unrevealed node: hypergeometric expectation
    avg_d = 0.5 * (lcfg.diff_range[0] + lcfg.diff_range[1])
    c_dmg = max(0.0, avg_d - power)
    c_val = -params.death_penalty if c_dmg >= hp else (1.0 - params.hp_risk_weight * c_dmg)
    e_val = 0.35 + 0.25 + 0.10 + 0.04 + 0.10 * (1.0 - params.hp_risk_weight * c_dmg)
    s_val = min(cfg.shop_power_stock, (silver + bag.total_sell_value(cfg)) // cfg.shop_power_price) * 0.8
    return bel_c * c_val + bel_e * e_val + bel_s * s_val, bel_c * c_dmg + 0.10 * bel_e * c_dmg


def _plan_ce_route(
    lmap: LayerMap,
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
    """Plan a sequence of node_ids to visit before going to Exit using deterministic equivalent beam search."""
    # Compute hypergeometric belief over unrevealed nodes
    rem_c = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "combat")
    rem_e = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "encounter")
    rem_s = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "shop")
    rem_tot = rem_c + rem_e + rem_s
    bel_c = rem_c / rem_tot if rem_tot > 0 else 0.0
    bel_e = rem_e / rem_tot if rem_tot > 0 else 0.0
    bel_s = rem_s / rem_tot if rem_tot > 0 else 0.0

    # Beam search over candidate routes of length 0..5
    # State: (score, coord, ap, hp_est, vmask, route)
    beam: List[Tuple[float, Coord, int, float, int, List[int]]] = [
        (0.0, cur_coord, ap_left, float(hp), visited_mask, [])
    ]
    best_score = -1e9
    best_route: List[int] = []

    for _depth in range(6):
        next_beam = []
        for sc, cpos, cap, chp, vmask, route in beam:
            # Evaluate ending at exit from here
            ap_ex, _, _ = min_move_cost(cpos, lmap.cfg.exit, bag)
            if ap_ex <= cap or bag.jetpacks > 0:
                if sc > best_score:
                    best_score = sc
                    best_route = route

            for node in lmap.nodes:
                nid = node.node_id
                if (vmask >> nid) & 1:
                    continue
                ap_m, _, _ = min_move_cost(cpos, node.coord, bag)
                if ap_m > cap:
                    continue
                new_ap = cap - ap_m
                ap_ex_after, _, _ = min_move_cost(node.coord, lmap.cfg.exit, bag)
                if ap_ex_after > new_ap and bag.jetpacks == 0:
                    continue

                is_rev = bool((revealed_mask >> nid) & 1)
                val, dmg = _estimate_node_value(
                    node, is_rev, int(max(1, round(chp))), power, silver, bag,
                    shop_stocks.get(nid), bel_c, bel_e, bel_s, lmap.cfg, params, cfg
                )
                if chp - dmg <= 0.5:
                    continue
                next_beam.append((sc + val, node.coord, new_ap, chp - dmg, vmask | (1 << nid), route + [nid]))

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:12]

    return best_route


def _step_towards(cur: Coord, target: Coord, bag: Bag) -> Tuple[Coord, int, Bag]:
    """Take 1 AP step towards target (using Engine if diagonal and available)."""
    dr = target[0] - cur[0]
    dc = target[1] - cur[1]
    step_r = 0 if dr == 0 else (1 if dr > 0 else -1)
    step_c = 0 if dc == 0 else (1 if dc > 0 else -1)

    if step_r != 0 and step_c != 0 and bag.engines:
        # Use 1 charge of engine for diagonal step
        new_eng = list(bag.engines)
        new_eng[0] -= 1
        if new_eng[0] <= 0:
            new_eng.pop(0)
        new_bag = Bag(tuple(sorted(new_eng)), bag.jetpacks, bag.frost_trees, bag.travel_furs)
        return (cur[0] + step_r, cur[1] + step_c), 1, new_bag

    if abs(dr) >= abs(dc) and step_r != 0:
        return (cur[0] + step_r, cur[1]), 1, bag
    return (cur[0], cur[1] + step_c), 1, bag


def _run_layer_partial(
    lmap: LayerMap,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    params: AgentParams,
    is_layer2: bool,
    cfg: GameConfig,
) -> Tuple[int, int, int, Bag, bool]:
    """Simulate one layer under partial observability with grid-step reveal."""
    cur = lmap.cfg.start
    ap = lmap.cfg.ap
    revealed_mask = 0
    visited_mask = 0
    shop_stocks: Dict[int, ShopStock] = {
        n.node_id: ShopStock(cfg.shop_power_stock, True, True)
        for n in lmap.nodes if n.node_type == "shop"
    }

    def reveal_adjacent(pos: Coord, rmask: int) -> int:
        for n in lmap.nodes:
            if manhattan(pos, n.coord) <= 1:
                rmask |= (1 << n.node_id)
        return rmask

    revealed_mask = reveal_adjacent(cur, revealed_mask)
    planned_route: List[int] = []
    if params.mode == "fixed":
        planned_route = _plan_ce_route(
            lmap, cur, ap, hp, power, silver, bag, revealed_mask, visited_mask, shop_stocks, params, cfg
        )

    while cur != lmap.cfg.exit:
        # Check if we must go to exit now
        ap_ex, _, _ = min_move_cost(cur, lmap.cfg.exit, bag)
        if ap_ex > ap:
            if bag.jetpacks > 0:
                bag = Bag(bag.engines, bag.jetpacks - 1, bag.frost_trees, bag.travel_furs).add_steps(1, cfg)
                cur = lmap.cfg.exit
                break
            return 0, power, silver, bag, False

        # Choose target
        target_coord = lmap.cfg.exit
        if params.mode == "ce":
            planned_route = _plan_ce_route(
                lmap, cur, ap, hp, power, silver, bag, revealed_mask, visited_mask, shop_stocks, params, cfg
            )
            if planned_route:
                target_coord = lmap.nodes[planned_route[0]].coord
        elif params.mode == "fixed":
            while planned_route and ((visited_mask >> planned_route[0]) & 1):
                planned_route.pop(0)
            if planned_route:
                cand_coord = lmap.nodes[planned_route[0]].coord
                ap_to_cand, _, _ = min_move_cost(cur, cand_coord, bag)
                ap_cand_ex, _, _ = min_move_cost(cand_coord, lmap.cfg.exit, bag)
                if ap_to_cand + ap_cand_ex <= ap:
                    target_coord = cand_coord
                else:
                    planned_route = []
        elif params.mode == "greedy":
            # Pick best immediate reachable node by value / distance
            rem_c = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "combat")
            rem_e = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "encounter")
            rem_s = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "shop")
            rem_tot = max(1, rem_c + rem_e + rem_s)
            best_g = 0.05
            for n in lmap.nodes:
                if (visited_mask >> n.node_id) & 1:
                    continue
                d_to, _, _ = min_move_cost(cur, n.coord, bag)
                d_ex, _, _ = min_move_cost(n.coord, lmap.cfg.exit, bag)
                if d_to + d_ex > ap:
                    continue
                val, dmg = _estimate_node_value(
                    n, bool((revealed_mask >> n.node_id) & 1), hp, power, silver, bag,
                    shop_stocks.get(n.node_id), rem_c / rem_tot, rem_e / rem_tot, rem_s / rem_tot,
                    lmap.cfg, params, cfg
                )
                if hp - dmg <= 0:
                    continue
                score = val / max(1, d_to)
                if score > best_g:
                    best_g = score
                    target_coord = n.coord

        # Move 1 step toward target_coord
        if cur == target_coord:
            target_coord = lmap.cfg.exit
        nxt, ap_cost, bag = _step_towards(cur, target_coord, bag)
        ap -= ap_cost
        cur = nxt
        bag = bag.add_steps(1, cfg)
        revealed_mask = reveal_adjacent(cur, revealed_mask)

        # If landed on an unvisited effective node, resolve it
        nid = lmap.coord_to_idx.get(cur)
        if nid is not None and not ((visited_mask >> nid) & 1):
            visited_mask |= (1 << nid)
            node = lmap.nodes[nid]
            if node.node_type == "shop":
                # Keep naturals in L1 if aggressive/balanced; sell in L2 or if conservative
                keep_nat = (not is_layer2) and params.keep_natural_early
                silver, power, bag, new_st = shop_transactions(
                    silver, power, bag, shop_stocks[nid], node, cfg,
                    keep_natural=keep_nat, buy_jetpack=True, buy_frost_tree=False
                )
                shop_stocks[nid] = new_st
            else:
                hp, power, silver, bag, alive = resolve_node_entry(node, hp, power, silver, bag, cfg)
                if not alive:
                    return 0, power, silver, bag, False

    return hp, power, silver, bag, True


def run_episode_with_l1(
    map_inst: MapInstance,
    profile_name: str,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> Tuple[int, bool, Optional[Tuple[int, int, int, Bag]]]:
    """Run a partial-observability policy and return (final_power, l1_alive, l1_exit_state)."""
    params = AGENT_PROFILES[profile_name]
    init_bag = Bag(travel_furs=(cfg.travel_fur_base_value,) * cfg.init_travel_fur)
    hp, p, s, bag, alive = _run_layer_partial(
        map_inst.layer1, cfg.init_hp, cfg.init_power, cfg.init_silver, init_bag, params, False, cfg
    )
    if not alive:
        return 0, False, None
    l1_state = (hp, p, s, bag)
    hp2, p2, s2, bag2, alive2 = _run_layer_partial(
        map_inst.layer2, hp, p, s, bag, params, True, cfg
    )
    return (p2 if alive2 else 0), True, l1_state


def run_partial_policy(
    map_inst: MapInstance,
    profile_name: str,
    cfg: GameConfig = DEFAULT_CONFIG,
    shadow_model=None,
) -> int:
    if profile_name == "ce_adaptive":
        return run_adaptive_ce_policy(map_inst, shadow_model, cfg)
    final_score, _, _ = run_episode_with_l1(map_inst, profile_name, cfg)
    return final_score


# ---------------------------------------------------------------------------
# 3. M4: State-Adaptive Risk CE + Layer-1 Shadow Price Valuation
# ---------------------------------------------------------------------------

def _safe_step_towards(
    cur: Coord,
    target: Coord,
    lmap: LayerMap,
    hp: int,
    power: int,
    revealed_mask: int,
    visited_mask: int,
    ap: int,
    bag: Bag,
) -> Tuple[Coord, int, Bag]:
    """Choose safest 1-AP step towards target, avoiding lethal/high-damage unintended nodes."""
    dr = target[0] - cur[0]
    dc = target[1] - cur[1]
    avg_d = 0.5 * (lmap.cfg.diff_range[0] + lmap.cfg.diff_range[1])
    cands = []
    for nr in range(max(0, cur[0] - 1), min(lmap.cfg.rows, cur[0] + 2)):
        for nc in range(max(0, cur[1] - 1), min(lmap.cfg.cols, cur[1] + 2)):
            if (nr, nc) == cur:
                continue
            is_diag = (nr != cur[0] and nc != cur[1])
            if is_diag and not bag.engines:
                continue
            nbag = bag
            if is_diag:
                ne = list(bag.engines)
                ne[0] -= 1
                if ne[0] <= 0:
                    ne.pop(0)
                nbag = Bag(tuple(sorted(ne)), bag.jetpacks, bag.frost_trees, bag.travel_furs)
            d_t, _, nb2 = min_move_cost((nr, nc), target, nbag)
            d_e, _, _ = min_move_cost(target, lmap.cfg.exit, nb2)
            if 1 + d_t + d_e > ap and nbag.jetpacks == 0:
                continue

            nid = lmap.coord_to_idx.get((nr, nc))
            hazard = 0.0
            if nid is not None and (nr, nc) != target and not ((visited_mask >> nid) & 1):
                node = lmap.nodes[nid]
                if (revealed_mask >> nid) & 1:
                    if node.node_type == "combat":
                        dmg = max(0, node.difficulty - power)
                        if dmg >= hp:
                            hazard = 1000.0
                        elif dmg > 0:
                            hazard = 2.0 * dmg
                        else:
                            hazard = -0.3
                    elif node.node_type == "encounter":
                        hazard = 5.0 if (hp <= 2 and avg_d > power) else -0.2
                else:
                    if avg_d - power >= hp:
                        hazard = 50.0
                    elif hp <= 3 and avg_d > power:
                        hazard = 4.0
            cands.append((hazard, d_t, 1 if is_diag else 0, (nr, nc), nbag))

    if not cands:
        return _step_towards(cur, target, bag)
    cands.sort(key=lambda x: (x[0], x[1], x[2]))
    return cands[0][3], 1, cands[0][4]


def _adaptive_shop_choice(
    silver: int,
    power: int,
    bag: Bag,
    stock: ShopStock,
    node: NodeInfo,
    hp: int,
    rem_ap: int,
    is_layer2: bool,
    shadow_model,
    cfg: GameConfig,
) -> Tuple[int, int, Bag, ShopStock]:
    """Choose best shop transaction using shadow prices (L1) or final-power objective (L2)."""
    options = enumerate_shop_pareto(silver, power, bag, stock, node, cfg)
    best_opt = options[0]
    best_val = -1e9

    for ns, np_v, nb, nst in options:
        if not is_layer2 and shadow_model is not None:
            est_bag = nb.add_steps(max(0, min(rem_ap, 3)), cfg)
            val = shadow_model.predict_l1_exit(hp, np_v, ns, est_bag, cfg)
            val += 0.03 * sum(nb.engines) + 0.06 * nb.jetpacks
        else:
            jp_bonus = 0.55 * nb.jetpacks if rem_ap >= 2 else 0.05 * nb.jetpacks
            keep_silver_val = 0.05 * ns + (0.04 * nb.total_sell_value(cfg) if rem_ap >= 5 else 0.0)
            val = float(np_v) + jp_bonus + keep_silver_val + 0.02 * sum(nb.engines)
        if val > best_val:
            best_val = val
            best_opt = (ns, np_v, nb, nst)

    return best_opt


def _plan_adaptive_route(
    lmap: LayerMap,
    cur_coord: Coord,
    ap_left: int,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    revealed_mask: int,
    visited_mask: int,
    shop_stocks: Dict[int, ShopStock],
    is_layer2: bool,
    shadow_model,
    cfg: GameConfig,
) -> List[int]:
    """Dual-track (cp_safe, cp_est) CE beam search with adaptive HP risk and L1 shadow prices."""
    rem_c = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "combat")
    rem_e = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "encounter")
    rem_s = sum(1 for n in lmap.nodes if not ((revealed_mask >> n.node_id) & 1) and n.node_type == "shop")
    rem_tot = rem_c + rem_e + rem_s
    bel_c = rem_c / rem_tot if rem_tot > 0 else 0.0
    bel_e = rem_e / rem_tot if rem_tot > 0 else 0.0
    bel_s = rem_s / rem_tot if rem_tot > 0 else 0.0

    shop_ids = [n.node_id for n in lmap.nodes if n.node_type == "shop"]
    shop_id_to_slot = {nid: idx for idx, nid in enumerate(shop_ids)}
    init_stocks = tuple(shop_stocks[nid] for nid in shop_ids)
    avg_d = 0.5 * (lmap.cfg.diff_range[0] + lmap.cfg.diff_range[1])
    p1_unit = shadow_model.eff_weights["P1"] if shadow_model is not None else 2.0

    def hp_pen(chp: float, dmg: float) -> Tuple[float, bool]:
        if dmg <= 0.0:
            return 0.0, True
        post = chp - dmg
        if post <= 0.5:
            return 1e6, False
        base = 0.22 if is_layer2 else 0.28
        gam = 1.65 if is_layer2 else 1.50
        unit_scale = 1.0 if is_layer2 else p1_unit
        lam = base * ((float(cfg.max_hp) / max(1.0, post)) ** gam) * unit_scale
        return lam * dmg, True

    def eval_terminal(chp: float, cp_float: float, cs: float, cb: Bag, r_acc: float) -> float:
        if not is_layer2 and shadow_model is not None:
            p_int = int(cp_float)
            p_frac = cp_float - p_int
            b_val = shadow_model.predict_l1_exit(int(max(1, round(chp))), p_int, int(round(cs)), cb, cfg) + p_frac * p1_unit
        else:
            b_val = cp_float + 0.02 * (cs + cb.total_sell_value(cfg))
        return b_val - r_acc + 0.03 * sum(cb.engines) + 0.08 * cb.jetpacks

    init_sc = eval_terminal(float(hp), float(power), float(silver), bag, 0.0)
    # state: (sc, r_acc, cpos, cap, chp, cp_safe, cp_est, cs_est, cbag, cstocks, vm, route)
    beam = [(init_sc, 0.0, cur_coord, ap_left, float(hp), power, float(power), float(silver), bag, init_stocks, visited_mask, [])]
    best_score = init_sc
    best_route: List[int] = []

    for _depth in range(6):
        next_beam = []
        for _est, r_acc, cpos, cap, chp, cp_safe, cp_est, cs_est, cbag, cstocks, vm, rt in beam:
            ap_ex, st_ex, b_ex = min_move_cost(cpos, lmap.cfg.exit, cbag)
            if ap_ex <= cap:
                sc_e = eval_terminal(chp, cp_est, cs_est, b_ex.add_steps(st_ex, cfg), r_acc)
                if sc_e > best_score:
                    best_score, best_route = sc_e, rt
            if cbag.jetpacks > 0:
                b_jp = Bag(cbag.engines, cbag.jetpacks - 1, cbag.frost_trees, cbag.travel_furs).add_steps(1, cfg)
                sc_j = eval_terminal(chp, cp_est, cs_est, b_jp, r_acc)
                if sc_j > best_score:
                    best_score, best_route = sc_j, rt

            for node in lmap.nodes:
                nid = node.node_id
                vis = bool((vm >> nid) & 1)
                if vis and node.node_type != "shop":
                    continue
                if rt and rt[-1] == nid:
                    continue
                if node.node_type == "shop" and vis:
                    sl = shop_id_to_slot[nid]
                    if cstocks[sl].power_left <= 0 or (cs_est + cbag.total_sell_value(cfg)) < cfg.shop_power_price:
                        continue

                ap_m, st_m, b_m = min_move_cost(cpos, node.coord, cbag)
                if ap_m > cap:
                    continue
                nap = cap - ap_m
                mbag = b_m.add_steps(st_m, cfg)
                ap_ea, _, _ = min_move_cost(node.coord, lmap.cfg.exit, mbag)
                if ap_ea > nap and mbag.jetpacks == 0:
                    continue

                rev = bool((revealed_mask >> nid) & 1)
                nhp, nps, npe, nse, nbag, nst = chp, cp_safe, cp_est, cs_est, mbag, cstocks
                srisk = 0.0

                if rev:
                    if node.node_type == "combat":
                        dmg = max(0, node.difficulty - cp_safe)
                        pen, ok = hp_pen(chp, dmg)
                        if not ok:
                            continue
                        if is_layer2 and ap_ea <= nap and (chp - dmg) >= 1.5:
                            pen *= 0.45
                        fr = 0.25 * sum(nbag.frost_trees) if (dmg > 0 and nbag.frost_trees) else 0.0
                        srisk = pen + fr
                        nhp = chp - dmg
                        nps = cp_safe + 1
                        npe = cp_est + 1.0
                        nbag = nbag.after_combat(dmg == 0, cfg)
                    elif node.node_type == "encounter":
                        wc_dmg = max(0.0, lmap.cfg.diff_range[1] - cp_safe)
                        if wc_dmg >= chp and chp <= 3:
                            continue
                        edmg = 0.10 * max(0.0, avg_d - cp_safe)
                        pen, ok = hp_pen(chp, edmg)
                        if not ok:
                            continue
                        srisk = pen
                        nhp = min(float(cfg.max_hp), chp - edmg + 0.10)
                        npe = cp_est + 0.45
                        nse = cs_est + 0.50
                    elif node.node_type == "shop":
                        sl = shop_id_to_slot[nid]
                        st = cstocks[sl]
                        if st.power_left <= 0 and not st.rare_avail:
                            continue
                        ns_i, np_i, nb_i, nst_i = _adaptive_shop_choice(
                            int(round(cs_est)), cp_safe, nbag, st, node, int(max(1, round(chp))), nap, is_layer2, shadow_model, cfg
                        )
                        dp = np_i - cp_safe
                        nps = np_i
                        npe = cp_est + dp
                        nse = float(ns_i)
                        nbag = nb_i
                        nst = cstocks[:sl] + (nst_i,) + cstocks[sl + 1 :]
                else:
                    wc_dmg = max(0.0, lmap.cfg.diff_range[1] - cp_safe)
                    if bel_c > 0.20 and wc_dmg >= chp:
                        continue
                    cdmg = max(0.0, avg_d - cp_safe)
                    edmg = bel_c * cdmg + 0.10 * bel_e * cdmg
                    pen_c, ok_c = hp_pen(chp, cdmg)
                    if not ok_c and bel_c > 0.10:
                        continue
                    srisk = bel_c * (pen_c if ok_c else 12.0) + 0.10 * bel_e * (pen_c if ok_c else 12.0)
                    nhp = chp - edmg
                    if nhp <= 1.2:
                        continue
                    s_gain = min(cfg.shop_power_stock, int((cs_est + nbag.total_sell_value(cfg)) // cfg.shop_power_price)) * 0.85
                    npe = cp_est + bel_c * 1.0 + bel_e * 0.45 + bel_s * s_gain
                    nse = cs_est + bel_e * 0.50

                nrisk = r_acc + srisk
                est = eval_terminal(nhp, npe, nse, nbag, nrisk)
                next_beam.append(
                    (est, nrisk, node.coord, nap, nhp, nps, npe, nse, nbag, nst, vm | (1 << nid), rt + [nid])
                )

        if not next_beam:
            break
        next_beam.sort(key=lambda x: x[0], reverse=True)
        beam = next_beam[:16]

    return best_route


def _run_adaptive_layer(
    lmap: LayerMap,
    hp: int,
    power: int,
    silver: int,
    bag: Bag,
    is_layer2: bool,
    shadow_model,
    cfg: GameConfig,
) -> Tuple[int, int, int, Bag, bool]:
    cur = lmap.cfg.start
    ap = lmap.cfg.ap
    revealed_mask = 0
    visited_mask = 0
    shop_stocks: Dict[int, ShopStock] = {
        n.node_id: ShopStock(cfg.shop_power_stock, True, True)
        for n in lmap.nodes if n.node_type == "shop"
    }

    def reveal_adjacent(pos: Coord, rmask: int) -> int:
        for n in lmap.nodes:
            if manhattan(pos, n.coord) <= 1:
                rmask |= (1 << n.node_id)
        return rmask

    revealed_mask = reveal_adjacent(cur, revealed_mask)

    while cur != lmap.cfg.exit:
        ap_ex, _, _ = min_move_cost(cur, lmap.cfg.exit, bag)
        if ap_ex > ap:
            if bag.jetpacks > 0:
                bag = Bag(bag.engines, bag.jetpacks - 1, bag.frost_trees, bag.travel_furs).add_steps(1, cfg)
                cur = lmap.cfg.exit
                break
            return 0, power, silver, bag, False

        planned_route = _plan_adaptive_route(
            lmap, cur, ap, hp, power, silver, bag, revealed_mask, visited_mask, shop_stocks, is_layer2, shadow_model, cfg
        )
        target_nid = planned_route[0] if planned_route else None
        target_coord = lmap.nodes[target_nid].coord if target_nid is not None else lmap.cfg.exit

        if cur == target_coord:
            target_coord = lmap.cfg.exit
            target_nid = None

        nxt, ap_cost, bag = _safe_step_towards(cur, target_coord, lmap, hp, power, revealed_mask, visited_mask, ap, bag)
        ap -= ap_cost
        cur = nxt
        bag = bag.add_steps(1, cfg)
        revealed_mask = reveal_adjacent(cur, revealed_mask)

        nid = lmap.coord_to_idx.get(cur)
        if nid is not None:
            node = lmap.nodes[nid]
            is_new = not ((visited_mask >> nid) & 1)
            is_planned_shop_revisit = (node.node_type == "shop" and target_nid == nid)
            if is_new or is_planned_shop_revisit:
                visited_mask |= (1 << nid)
                if node.node_type == "shop":
                    silver, power, bag, new_st = _adaptive_shop_choice(
                        silver, power, bag, shop_stocks[nid], node, hp, ap, is_layer2, shadow_model, cfg
                    )
                    shop_stocks[nid] = new_st
                elif is_new:
                    hp, power, silver, bag, alive = resolve_node_entry(node, hp, power, silver, bag, cfg)
                    if not alive:
                        return 0, power, silver, bag, False

    return hp, power, silver, bag, True


def run_adaptive_ce_policy(
    map_inst: MapInstance,
    shadow_model=None,
    cfg: GameConfig = DEFAULT_CONFIG,
) -> int:
    """Run M4: State-Adaptive Risk CE + Layer-1 Shadow Price Valuation."""
    init_bag = Bag(travel_furs=(cfg.travel_fur_base_value,) * cfg.init_travel_fur)
    hp, p, s, bag, alive = _run_adaptive_layer(
        map_inst.layer1, cfg.init_hp, cfg.init_power, cfg.init_silver, init_bag, False, shadow_model, cfg
    )
    if not alive:
        return 0
    hp2, p2, s2, bag2, alive2 = _run_adaptive_layer(
        map_inst.layer2, hp, p, s, bag, True, shadow_model, cfg
    )
    return p2 if alive2 else 0
