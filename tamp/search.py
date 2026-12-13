"""Search over occupancy bit masks. A slot is an initial or parking position."""

import heapq
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist  # type: ignore[import-untyped]

from tamp.panda import HOME, Floats, Indices


@dataclass
class Grasps:
    slot: Indices
    q: Floats
    blocks: Indices


def beam(
    grasps: Grasps, goal: int, dest: Floats, case: str, width: int = 64
) -> tuple[Indices, Floats] | None:
    slot, q, blocks = grasps.slot, grasps.q, grasps.blocks
    initial = (1 << (goal + 1)) - 1
    required = required_slots(slot, blocks, goal) if case in ("random", "drawer") else initial
    if required == 0:
        return None
    fixed = (initial ^ required) | (1 << goal)
    bit = 1 << np.arange(goal + 1 + len(dest))
    own = bit[slot]
    picks = np.flatnonzero((slot < goal) & ((own & required) > 0))
    targets = np.flatnonzero(slot == goal)
    places = np.flatnonzero(slot > goal)
    local = np.linalg.norm(np.diff(q, axis=1), axis=2).sum(axis=1)
    empty = cdist(np.vstack([q[places, 0], HOME]), q[:, 0])
    loaded = cdist(q[picks, 2], q[places, 2])
    if case != "multi":
        loaded += 0.95 * loaded + 2.4 * np.maximum(0, loaded - 1.8)
    # A parked cylinder stays in place. Reserve an approach to every remaining pickup.
    always = blocks & fixed == 0

    reserved = np.zeros(len(bit), int)
    for j in range(goal + 1):
        if not required & (1 << j):
            continue
        choices = blocks[(slot == j) & always]
        if not len(choices):
            return None
        if case != "multi":
            reserved |= bit[j] * ((np.bitwise_and.reduce(choices) & bit) > 0)

    x, y, bonus = {"multi": (0.0, 0.0, 0.0), "dense": (4.2, 7.5, 2.4)}.get(case, (1.3, 2.5, 0.8))
    place_penalty = (0.86 - dest[:, 0]) * x + (0.45 - np.abs(dest[:, 1])) * y
    world = np.array([initial])
    previous = np.array([len(places)])
    score = np.zeros(1)
    sequences = np.empty((1, 0), int)

    for depth in range(goal + 1):
        if len(targets):
            target_cost = empty[previous[:, None], targets] + local[targets] + score[:, None]
            target_cost[(world[:, None] & blocks[targets]) != 0] = np.inf
            if np.isfinite(target_cost).any():
                selected = target_cost.argmin(axis=1)
                best = target_cost[np.arange(len(previous)), selected]
                idx = np.flatnonzero(np.isfinite(best))
                return np.column_stack([sequences[idx], targets[selected[idx]]]), best[idx]

        available = (world[:, None] & blocks[picks] == 0) & (world[:, None] & own[picks] != 0)
        parent, pick_index = np.nonzero(available)
        if not len(pick_index):
            return None
        picked = picks[pick_index]
        held = world[parent] ^ own[picked]
        cost = score[parent] + empty[previous[parent], picked] + local[picked]

        # Keep a few arm postures per object, then score the carrying motions.
        group = parent * goal + slot[picked]
        order = np.lexsort((cost, group))
        groups = group[order]
        rank = np.arange(len(group)) - np.maximum.accumulate(
            np.where(np.r_[True, groups[1:] != groups[:-1]], np.arange(len(group)), 0)
        )
        keep = order[rank < 4]
        parent, picked, held, cost, pick_index = [
            s[keep] for s in (parent, picked, held, cost, pick_index)
        ]
        if not len(places):
            return None
        costs = loaded[pick_index] + local[places] + cost[:, None]
        costs += place_penalty[slot[places] - goal - 1]
        invalid = held[:, None] & (blocks[places] | own[places] | reserved[slot[places]]) != 0
        costs[invalid] = np.inf
        n = min(12, len(places))
        best = np.argpartition(costs, min(n, len(places) - 1), axis=1)[:, :n]
        row = np.repeat(np.arange(len(held)), n)
        end = best.ravel()
        new_score = costs[row, end]
        ok = np.isfinite(new_score)
        if not ok.any():
            return None
        row, end, new_score = row[ok], end[ok], new_score[ok]
        place = places[end]
        new_world = held[row] | own[place]

        order = np.lexsort((new_score, slot[place], new_world))
        worlds = new_world[order]
        destinations = slot[place][order]
        unique = order[
            np.r_[True, (worlds[:-1] != worlds[1:]) | (destinations[:-1] != destinations[1:])]
        ]
        if case == "multi":
            keep = unique[np.argsort(new_score[unique])[:width]]
        else:
            unique = unique[np.argsort(new_score[unique])[: width * 3]]
            states = new_world[unique]
            placed = (states & (-int(1 << goal))) | fixed
            future = np.bitwise_or.reduce(
                np.where((placed[:, None] & blocks[: places[0]] == 0), own[: places[0]], 0), axis=1
            )
            possible = (future & states & required) == (states & required)
            # Every displaced cylinder needs a distinct free parking slot.
            open_slots = np.bitwise_or.reduce(
                np.where(placed[:, None] & (blocks[places] | own[places]) == 0, own[places], 0),
                axis=1,
            )
            capacity = np.bitwise_count(open_slots).astype(int)
            possible &= capacity >= required.bit_count() - depth - 2
            if not possible.any():
                return None
            priority = new_score[unique] - bonus * capacity
            keep = unique[possible][np.argsort(priority[possible])[:width]]
        sequences = np.column_stack([sequences[parent[row[keep]]], picked[row[keep]], place[keep]])
        world, previous, score = new_world[keep], end[keep], new_score[keep]
    return None


def required_slots(slot: Indices, blocks: Indices, goal: int) -> int:
    # Each grasp is possible after removing any one of the alternative sets of blockers.
    initial = (1 << (goal + 1)) - 1
    blockers: list[set[int]] = [set() for i in range(goal + 1)]
    for s, mask in zip(slot.tolist(), blocks.tolist()):
        if s <= goal and not mask & (1 << goal):
            blockers[s].add(mask & initial)
    deps: list[list[int]] = []
    for choices in blockers:
        minimal: list[int] = []
        for m in sorted(choices, key=int.bit_count):
            if not any(m & b == b for b in minimal):
                minimal.append(m)
        deps.append(minimal)
    # Bound search to cylinders actually interfering with a required grasp.
    plans: list[int | None] = [None] * (goal + 1)
    for i in range(goal + 1):
        old = plans.copy()
        for k, options in enumerate(deps):
            best = plans[k]
            for m in options:
                req = 1 << k
                while m:
                    bit = m & -m
                    m -= bit
                    needed = plans[bit.bit_length() - 1]
                    if needed is None:
                        break
                    req |= needed
                    if best and req.bit_count() >= best.bit_count():
                        break
                else:
                    best = req
            plans[k] = best
        if old == plans:
            break
    upper = plans[-1]
    if upper is None:
        return 0
    can = sum(1 << j for j, plan in enumerate(plans) if plan is not None)

    queue = [(1, 1 << goal)]
    seen = {1 << goal}
    for _ in range(200):
        if not queue:
            break
        count, req = heapq.heappop(queue)
        if count >= upper.bit_count():
            return upper
        remaining = req
        while remaining:
            last = rest = remaining
            more = set()
            while rest:
                bit = rest & -rest
                rest -= bit
                for m in deps[bit.bit_length() - 1]:
                    if m & ~can:
                        continue
                    if m & (req ^ remaining) == m:
                        remaining ^= bit
                        break
                    if m & ~req:
                        more.add(req | m)
            if not remaining & (1 << goal):
                return req
            if remaining == last:
                for u in more - seen:
                    heapq.heappush(queue, (u.bit_count(), u))
                    seen.add(u)
                break
    return upper
