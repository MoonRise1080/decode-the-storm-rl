"""Randomized scenario generator for training and validation (training-only module).

Generates JSON-compatible scenario dictionaries matching the public scenario
schema and the hidden-map notes (tighter budgets, pad shortages, heavier cargo,
rotating blackouts, relays, larger recon zones, 145–205 orders).

V2 additions (preserve existing `generate_scenario` outputs for existing seeds):
- `generate_v2_scenario` / `generate_v2_curriculum_scenario`: targeted domain
  randomization with storm-over-hub/pad + early surge, mid-route NFZ warning,
  recon zone/hidden orders, and guaranteed heavy orders.
- `generate_v2_stress_scenarios`: fixed 8-scenario v2 stress evaluation suite.
- `sample_training_draft`: training-only deterministic 50/25/25 v2-recruiter /
  mixed-heavy / heavy-heavy fleet draft sampler within budget/max size.

Deterministic: the same seed always produces the exact same scenario.
"""

from __future__ import annotations

import copy
import math
import random
from typing import Any, Sequence

from skyfleet.helpers import DRONE_SPECS
from skyfleet.validator import validate_fleet_draft

from .recruiter import (
    NO_HEAVY_RECRUITER_CONFIG,
    FleetRecruiter,
    recruit_fleet,
)

BIOMES = (
    "valley",
    "coastal_gale",
    "urban_night",
    "mountain_frontier",
    "archipelago",
)

TRAIN_SEED_BASE = 100_000
VALIDATION_SEED_BASE = 900_000
VALIDATION_SEED_COUNT = 16
VALIDATION_SEEDS: tuple[int, ...] = tuple(
    VALIDATION_SEED_BASE + i for i in range(VALIDATION_SEED_COUNT)
)
V2_STRESS_SEED_BASE = 950_000
V2_STRESS_SEED_COUNT = 8
V2_STRESS_SEEDS: tuple[int, ...] = tuple(
    V2_STRESS_SEED_BASE + i for i in range(V2_STRESS_SEED_COUNT)
)
TRAINING_DRAFT_MODES = ("v2_recruiter", "mixed_heavy", "heavy_heavy")

MAX_MAP_SIZE = 1000.0


def _round_grid(rng: random.Random, lo: float = 20.0, hi: float = 980.0) -> float:
    return round(rng.uniform(lo, hi), 1)


def _pick_hubs(rng: random.Random, count: int) -> list[dict[str, Any]]:
    hubs: list[dict[str, Any]] = []
    attempts = 0
    min_dist = 220.0
    while len(hubs) < count and attempts < 300:
        attempts += 1
        x = round(rng.uniform(140.0, 860.0), 1)
        y = round(rng.uniform(140.0, 860.0), 1)
        if all(math.hypot(x - h["x"], y - h["y"]) >= min_dist for h in hubs):
            pad_prob = rng.random()
            pads = 1 if pad_prob < 0.18 else (2 if pad_prob < 0.62 else 3)
            hubs.append(
                {
                    "id": f"H{len(hubs) + 1}",
                    "name": f"Hub {len(hubs) + 1}",
                    "x": x,
                    "y": y,
                    "charge_pads": pads,
                }
            )
    # Fallback grid if rejection sampling struggled (rare).
    while len(hubs) < count:
        idx = len(hubs)
        hubs.append(
            {
                "id": f"H{idx + 1}",
                "name": f"Hub {idx + 1}",
                "x": 200.0 + 300.0 * (idx % 3),
                "y": 200.0 + 300.0 * (idx // 3),
                "charge_pads": 2,
            }
        )
    return hubs


def _make_default_fleet(
    rng: random.Random,
    hubs: list[dict[str, Any]],
    budget: int,
    max_fleet_size: int,
) -> list[dict[str, str]]:
    pattern = ["SCOUT", "RUNNER", "HEAVY", "SCOUT", "RUNNER"]
    draft: list[dict[str, str]] = []
    spent = 0
    for idx, dclass in enumerate(pattern):
        if len(draft) >= max_fleet_size:
            break
        cost = int(DRONE_SPECS[dclass]["cost"])
        if spent + cost > budget:
            continue
        draft.append(
            {"drone_class": dclass, "home_hub": hubs[idx % len(hubs)]["id"]}
        )
        spent += cost
    if not draft:
        draft.append({"drone_class": "SCOUT", "home_hub": hubs[0]["id"]})
    return draft


def _make_wind_schedule(rng: random.Random, max_ticks: int) -> list[dict[str, Any]]:
    schedule = []
    vx = round(rng.uniform(-18.0, 18.0), 1)
    vy = round(rng.uniform(-10.0, 10.0), 1)
    if abs(vx) < 4.0:
        vx = 4.0 if vx >= 0 else -4.0
    schedule.append({"tick": 0, "vx": vx, "vy": vy})
    tick = rng.randint(40, 65)
    while tick < max_ticks - 20:
        vx = round(rng.uniform(-20.0, 20.0), 1)
        vy = round(rng.uniform(-12.0, 12.0), 1)
        if abs(vx) < 4.0:
            vx = 5.0 if vx >= 0 else -5.0
        schedule.append({"tick": tick, "vx": vx, "vy": vy})
        tick += rng.randint(45, 75)
    return schedule


def _make_storms(rng: random.Random, max_ticks: int) -> list[dict[str, Any]]:
    count = rng.choice([1, 1, 2])
    storms: list[dict[str, Any]] = []
    for idx in range(count):
        base_radius = round(rng.uniform(60.0, 90.0), 1)
        storms.append(
            {
                "id": f"S{idx + 1}",
                "x": _round_grid(rng, 120.0, 880.0),
                "y": _round_grid(rng, 120.0, 880.0),
                "vx": round(rng.uniform(-3.2, 3.2), 2),
                "vy": round(rng.uniform(-3.2, 3.2), 2),
                "radius": base_radius,
                "surges": [],
            }
        )
        if rng.random() < 0.6:
            warn = rng.randint(50, 130)
            start = warn + 10
            end = min(max_ticks + 5, start + rng.randint(35, 55))
            if start < end:
                storms[-1]["surges"].append(
                    {
                        "warn_tick": warn,
                        "start_tick": start,
                        "end_tick": end,
                        "surge_radius": round(
                            base_radius + rng.uniform(20.0, 45.0), 1
                        ),
                    }
                )
    return storms


def _make_nfzs(rng: random.Random, max_ticks: int) -> list[dict[str, Any]]:
    count = rng.choices([0, 1, 2], weights=[0.15, 0.60, 0.25])[0]
    zones: list[dict[str, Any]] = []
    for idx in range(count):
        radius = round(rng.uniform(65.0, 95.0), 1)
        warn = rng.randint(30, 140)
        start = warn + 15
        end = min(max_ticks + 5, start + rng.randint(40, 75))
        if start >= end:
            continue
        zones.append(
            {
                "id": f"NFZ-{idx + 1}",
                "x": _round_grid(rng, radius + 40.0, MAX_MAP_SIZE - radius - 40.0),
                "y": _round_grid(rng, radius + 40.0, MAX_MAP_SIZE - radius - 40.0),
                "radius": radius,
                "warn_tick": warn,
                "start_tick": start,
                "end_tick": end,
            }
        )
    return zones


def _make_blackouts(
    rng: random.Random, hubs: Sequence[dict[str, Any]], max_ticks: int
) -> list[dict[str, Any]]:
    if not hubs:
        return []
    count = rng.choices([0, 1, 2], weights=[0.25, 0.50, 0.25])[0]
    count = min(count, len(hubs))
    chosen = rng.sample(list(hubs), count)
    out: list[dict[str, Any]] = []
    for idx, hub in enumerate(chosen):
        warn = rng.randint(60, 160)
        start = warn + 15
        end = min(max_ticks + 10, start + rng.randint(30, 55))
        if start >= end:
            continue
        out.append(
            {
                "id": f"BO-{idx + 1}",
                "hub_id": hub["id"],
                "warn_tick": warn,
                "start_tick": start,
                "end_tick": end,
            }
        )
    return out


def _make_recon_zones(
    rng: random.Random,
) -> list[dict[str, Any]]:
    count = rng.choices([0, 1, 2], weights=[0.35, 0.50, 0.15])[0]
    zones: list[dict[str, Any]] = []
    for idx in range(count):
        radius = round(rng.uniform(75.0, 125.0), 1)
        active = rng.randint(20, 50)
        expire = min(220, active + rng.randint(120, 160))
        if expire <= active + 60:
            expire = active + 60
        zones.append(
            {
                "id": f"R{idx + 1}",
                "x": _round_grid(rng, radius + 50.0, MAX_MAP_SIZE - radius - 50.0),
                "y": _round_grid(rng, radius + 50.0, MAX_MAP_SIZE - radius - 50.0),
                "radius": radius,
                "active_tick": active,
                "expire_tick": expire,
            }
        )
    return zones


def _nearest_hub_id(hubs: Sequence[dict[str, Any]], x: float, y: float) -> str:
    return min(
        hubs,
        key=lambda h: (math.hypot(x - h["x"], y - h["y"]), h["id"]),
    )["id"]


def _make_orders(
    rng: random.Random,
    hubs: Sequence[dict[str, Any]],
    recon_zones: Sequence[dict[str, Any]],
    max_ticks: int,
    total_orders: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    priority_profiles = [
        ("STANDARD", "URGENT", "CRITICAL", (0.35, 0.35, 0.30)),
        ("STANDARD", "URGENT", "CRITICAL", (0.45, 0.33, 0.22)),
        ("STANDARD", "URGENT", "CRITICAL", (0.25, 0.35, 0.40)),
        ("STANDARD", "URGENT", "CRITICAL", (0.30, 0.30, 0.40)),
    ]
    profile = rng.choice(priority_profiles)
    priorities = profile[:3]
    weights_p = profile[3]
    heavy_bias = rng.uniform(0.20, 0.42)
    perishable_rate = rng.uniform(0.18, 0.50)

    def sample_weight() -> float:
        r = rng.random()
        if r < heavy_bias:
            return round(rng.uniform(7.6, 14.5), 1)
        if r < heavy_bias + 0.40:
            return round(rng.uniform(4.1, 7.5), 1)
        return round(rng.uniform(1.0, 4.0), 1)

    def sample_priority() -> str:
        return rng.choices(list(priorities), weights=list(weights_p), k=1)[0]

    def sample_perishable_and_decay() -> tuple[bool, float]:
        is_perishable = rng.random() < perishable_rate
        decay = round(rng.uniform(0.020, 0.028), 3) if is_perishable else 0.0
        return is_perishable, decay

    # Build hidden orders from recon zones first.
    hidden: list[dict[str, Any]] = []
    hidden_idx = 0
    for zone in recon_zones:
        hidden_count = rng.randint(4, 10)
        for _ in range(hidden_count):
            hidden_idx += 1
            theta = rng.uniform(0.0, 2.0 * math.pi)
            dist = rng.uniform(0.0, zone["radius"] * 0.85)
            ox = max(15.0, min(MAX_MAP_SIZE - 15.0, zone["x"] + math.cos(theta) * dist))
            oy = max(15.0, min(MAX_MAP_SIZE - 15.0, zone["y"] + math.sin(theta) * dist))
            hub_id = _nearest_hub_id(hubs, ox, oy)
            is_perishable, decay = sample_perishable_and_decay()
            rel_deadline = rng.randint(28, 45)
            rel_expire = rel_deadline + rng.randint(20, 35)
            hidden.append(
                {
                    "id": f"HO{hidden_idx:03d}",
                    "recon_zone_id": zone["id"],
                    "x": round(ox, 1),
                    "y": round(oy, 1),
                    "hub_id": hub_id,
                    "origin_hub_id": hub_id,
                    "weight": sample_weight(),
                    "priority": sample_priority(),
                    "rel_deadline": rel_deadline,
                    "rel_expire": rel_expire,
                    "base_reward": round(rng.uniform(85.0, 220.0), 1),
                    "perishable": is_perishable,
                    "decay_rate": decay,
                }
            )

    visible_count = max(100, total_orders - len(hidden))
    visible: list[dict[str, Any]] = []
    hub_ids = [h["id"] for h in hubs]
    last_spawn = max_ticks - 35
    for idx in range(visible_count):
        ox = _round_grid(rng, 20.0, 980.0)
        oy = _round_grid(rng, 20.0, 980.0)
        hub_id = rng.choice(hub_ids)
        if idx < 4:
            hub_id = hub_ids[idx % len(hub_ids)]
        spawn = 0 if idx < 4 else rng.randint(0, last_spawn)
        deadline_span = rng.randint(18, 62)
        expire_extra = rng.randint(18, 36)
        is_perishable, decay = sample_perishable_and_decay()
        visible.append(
            {
                "id": f"O{idx + 1:03d}",
                "x": ox,
                "y": oy,
                "hub_id": hub_id,
                "origin_hub_id": hub_id,
                "weight": sample_weight(),
                "priority": sample_priority(),
                "spawn_tick": spawn,
                "deadline_tick": spawn + deadline_span,
                "expire_tick": spawn + deadline_span + expire_extra,
                "base_reward": round(rng.uniform(85.0, 220.0), 1),
                "perishable": is_perishable,
                "decay_rate": decay,
            }
        )
    visible.sort(key=lambda o: (o["spawn_tick"], o["id"]))
    # Reassign IDs after sort for deterministic stable ordering.
    for idx, order in enumerate(visible, start=1):
        order["id"] = f"O{idx:03d}"
    return visible, hidden


def generate_scenario(seed: int) -> dict[str, Any]:
    """Generate one deterministic randomized scenario dictionary for `seed`."""
    rng = random.Random(int(seed))
    max_ticks = 240
    biome = rng.choice(BIOMES)
    hub_count = rng.choice([3, 3, 4])
    hubs = _pick_hubs(rng, hub_count)
    budget = rng.randint(820, 1180)
    max_fleet_size = rng.choice([10, 12, 14, 14])
    default_fleet = _make_default_fleet(rng, hubs, budget, max_fleet_size)
    storms = _make_storms(rng, max_ticks)
    wind_schedule = _make_wind_schedule(rng, max_ticks)
    nfzs = _make_nfzs(rng, max_ticks)
    blackouts = _make_blackouts(rng, hubs, max_ticks)
    recon_zones = _make_recon_zones(rng)
    total_orders = rng.randint(145, 205)
    orders, hidden_orders = _make_orders(
        rng, hubs, recon_zones, max_ticks, total_orders
    )

    return {
        "id": f"gen_{seed}",
        "name": f"Generated Map {seed}",
        "biome": biome,
        "description": "Randomized training/validation scenario.",
        "seed": int(seed),
        "max_ticks": max_ticks,
        "fleet_budget": int(budget),
        "max_fleet_size": int(max_fleet_size),
        "default_fleet": default_fleet,
        "hubs": hubs,
        "storms": storms,
        "wind_schedule": wind_schedule,
        "no_fly_zones": nfzs,
        "hub_blackouts": blackouts,
        "recon_zones": recon_zones,
        "orders": orders,
        "hidden_orders": hidden_orders,
    }


def _generate_easy_curriculum_scenario(seed: int) -> dict[str, Any]:
    rng = random.Random(int(seed) * 10)
    max_ticks = 32
    hub = {
        "id": "H1",
        "name": "Hub 1",
        "x": round(rng.uniform(350.0, 650.0), 1),
        "y": round(rng.uniform(350.0, 650.0), 1),
        "charge_pads": 2,
    }
    budget = rng.choice([190, 210, 230])
    max_fleet_size = 2
    default_fleet = [
        {"drone_class": "SCOUT", "home_hub": "H1"},
        {"drone_class": "RUNNER", "home_hub": "H1"},
    ]
    order_count = rng.randint(4, 7)
    orders: list[dict[str, Any]] = []
    for idx in range(order_count):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(55.0, 165.0)
        ox = max(15.0, min(MAX_MAP_SIZE - 15.0, hub["x"] + math.cos(theta) * radius))
        oy = max(15.0, min(MAX_MAP_SIZE - 15.0, hub["y"] + math.sin(theta) * radius))
        deadline = rng.randint(16, 28)
        priority = rng.choices(
            ["STANDARD", "URGENT", "CRITICAL"],
            weights=[0.30, 0.35, 0.35],
            k=1,
        )[0]
        orders.append(
            {
                "id": f"O{idx + 1:03d}",
                "x": round(ox, 1),
                "y": round(oy, 1),
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": round(rng.uniform(1.0, 5.5), 1),
                "priority": priority,
                "spawn_tick": 0,
                "deadline_tick": deadline,
                "expire_tick": deadline + rng.randint(8, 14),
                "base_reward": round(rng.uniform(85.0, 200.0), 1),
                "perishable": False,
                "decay_rate": 0.0,
            }
        )
    wind_vx = round(rng.uniform(-2.0, 2.0), 1)
    wind_vy = round(rng.uniform(-2.0, 2.0), 1)
    return {
        "id": f"gen_easy_{seed}",
        "name": f"Easy Curriculum {seed}",
        "biome": "valley",
        "description": "Easy curriculum scenario (single hub, short horizon).",
        "seed": int(seed),
        "max_ticks": max_ticks,
        "fleet_budget": int(budget),
        "max_fleet_size": max_fleet_size,
        "default_fleet": default_fleet,
        "hubs": [hub],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": wind_vx, "vy": wind_vy}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": orders,
        "hidden_orders": [],
    }


def _generate_medium_curriculum_scenario(seed: int) -> dict[str, Any]:
    rng = random.Random(int(seed) * 10 + 1)
    max_ticks = 96
    hubs = _pick_hubs(rng, 2)
    budget = rng.randint(430, 560)
    max_fleet_size = 4
    default_fleet = _make_default_fleet(
        rng, hubs, budget, max_fleet_size
    )
    storms = _make_storms(rng, max_ticks)[:1]
    order_count = rng.randint(20, 28)
    hub_ids = [h["id"] for h in hubs]
    orders: list[dict[str, Any]] = []
    last_spawn = max(0, max_ticks - 38)
    for idx in range(order_count):
        hub = hubs[idx % len(hubs)] if idx < 4 else rng.choice(hubs)
        if rng.random() < 0.7:
            theta = rng.uniform(0.0, 2.0 * math.pi)
            radius = rng.uniform(45.0, 280.0)
            ox = max(
                15.0,
                min(MAX_MAP_SIZE - 15.0, hub["x"] + math.cos(theta) * radius),
            )
            oy = max(
                15.0,
                min(MAX_MAP_SIZE - 15.0, hub["y"] + math.sin(theta) * radius),
            )
        else:
            ox = _round_grid(rng, 40.0, 960.0)
            oy = _round_grid(rng, 40.0, 960.0)
        hub_id = hub["id"] if idx < 4 else rng.choice(hub_ids)
        spawn = 0 if idx < 4 else rng.randint(0, last_spawn)
        deadline_span = rng.randint(24, 46)
        priority = rng.choices(
            ["STANDARD", "URGENT", "CRITICAL"],
            weights=[0.32, 0.34, 0.34],
            k=1,
        )[0]
        perishable = rng.random() < 0.25
        orders.append(
            {
                "id": f"O{idx + 1:03d}",
                "x": round(ox, 1),
                "y": round(oy, 1),
                "hub_id": hub_id,
                "origin_hub_id": hub_id,
                "weight": round(rng.uniform(1.0, 9.5), 1),
                "priority": priority,
                "spawn_tick": spawn,
                "deadline_tick": spawn + deadline_span,
                "expire_tick": spawn + deadline_span + rng.randint(20, 32),
                "base_reward": round(rng.uniform(85.0, 210.0), 1),
                "perishable": perishable,
                "decay_rate": (
                    round(rng.uniform(0.020, 0.028), 3) if perishable else 0.0
                ),
            }
        )
    orders.sort(key=lambda o: (int(o["spawn_tick"]), o["id"]))
    for idx, order in enumerate(orders, start=1):
        order["id"] = f"O{idx:03d}"
    wind_schedule = _make_wind_schedule(rng, max_ticks)
    return {
        "id": f"gen_medium_{seed}",
        "name": f"Medium Curriculum {seed}",
        "biome": "coastal_gale",
        "description": "Medium curriculum scenario (two hubs, moderate horizon).",
        "seed": int(seed),
        "max_ticks": max_ticks,
        "fleet_budget": int(budget),
        "max_fleet_size": max_fleet_size,
        "default_fleet": default_fleet,
        "hubs": hubs,
        "storms": storms,
        "wind_schedule": wind_schedule,
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": orders,
        "hidden_orders": [],
    }


def generate_curriculum_scenario(seed: int, level: int) -> dict[str, Any]:
    """Deterministic curriculum scenario: 0=easy, 1=medium, 2+=full."""
    lvl = int(level)
    if lvl <= 0:
        return _generate_easy_curriculum_scenario(seed)
    if lvl == 1:
        return _generate_medium_curriculum_scenario(seed)
    return generate_scenario(seed)


def _clamp_coord(value: float) -> float:
    return round(max(15.0, min(MAX_MAP_SIZE - 15.0, float(value))), 1)


def _v2_order_weight(rng: random.Random, heavy_prob: float = 0.30) -> float:
    r = rng.random()
    if r < heavy_prob:
        return round(rng.uniform(8.0, 14.5), 1)
    if r < heavy_prob + 0.35:
        return round(rng.uniform(4.1, 7.5), 1)
    return round(rng.uniform(1.0, 4.0), 1)


def _v2_priority(rng: random.Random) -> str:
    return rng.choices(
        ["STANDARD", "URGENT", "CRITICAL"],
        weights=[0.30, 0.35, 0.35],
        k=1,
    )[0]


def _v2_surge(
    rng: random.Random,
    radius: float,
    max_ticks: int,
    *,
    warn_lo: int = 8,
    warn_hi: int = 40,
) -> dict[str, Any]:
    warn = rng.randint(warn_lo, warn_hi)
    start = warn + 10
    end = min(max_ticks - 5, start + rng.randint(38, 55))
    if end <= start:
        end = start + 20
        warn = max(0, end - 10 - 30)
        start = warn + 10
    return {
        "warn_tick": warn,
        "start_tick": start,
        "end_tick": end,
        "surge_radius": round(radius + rng.uniform(20.0, 45.0), 1),
    }


def _v2_nfz_between_hubs(
    rng: random.Random,
    hubs: Sequence[dict[str, Any]],
    max_ticks: int,
    zone_id: str = "NFZ-1",
) -> dict[str, Any]:
    radius = round(rng.uniform(65.0, 95.0), 1)
    if len(hubs) >= 2:
        h1, h2 = rng.sample(list(hubs), 2)
        mx = 0.5 * (_clamp_coord(h1["x"]) + _clamp_coord(h2["x"]))
        my = 0.5 * (_clamp_coord(h1["y"]) + _clamp_coord(h2["y"]))
        mx += rng.uniform(-35.0, 35.0)
        my += rng.uniform(-35.0, 35.0)
    elif hubs:
        h = hubs[0]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        mx = h["x"] + math.cos(ang) * rng.uniform(120.0, 240.0)
        my = h["y"] + math.sin(ang) * rng.uniform(120.0, 240.0)
    else:
        mx = rng.uniform(250.0, 750.0)
        my = rng.uniform(250.0, 750.0)
    margin = radius + 40.0
    mx = max(margin, min(MAX_MAP_SIZE - margin, mx))
    my = max(margin, min(MAX_MAP_SIZE - margin, my))
    warn = rng.randint(8, 35)
    start = warn + 15
    end = min(max_ticks + 5, start + rng.randint(45, 70))
    if end <= start:
        end = start + 40
    return {
        "id": zone_id,
        "x": round(mx, 1),
        "y": round(my, 1),
        "radius": radius,
        "warn_tick": warn,
        "start_tick": start,
        "end_tick": end,
    }


def _generate_v2_easy_curriculum_scenario(seed: int) -> dict[str, Any]:
    """V2 easy curriculum: single hub, short horizon, mixed/heavy-capable."""
    rng = random.Random(int(seed) * 10 + 5)
    max_ticks = 48
    hub = {
        "id": "H1",
        "name": "Hub 1",
        "x": round(rng.uniform(350.0, 650.0), 1),
        "y": round(rng.uniform(350.0, 650.0), 1),
        "charge_pads": 2,
    }
    budget = rng.choice([340, 380, 420])
    max_fleet_size = 3
    default_fleet = [
        {"drone_class": "SCOUT", "home_hub": "H1"},
        {"drone_class": "RUNNER", "home_hub": "H1"},
        {"drone_class": "HEAVY", "home_hub": "H1"},
    ]
    order_count = rng.randint(8, 12)
    orders: list[dict[str, Any]] = []
    for idx in range(order_count):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        radius = rng.uniform(55.0, 220.0)
        ox = _clamp_coord(hub["x"] + math.cos(theta) * radius)
        oy = _clamp_coord(hub["y"] + math.sin(theta) * radius)
        deadline = rng.randint(24, 42)
        orders.append(
            {
                "id": f"O{idx + 1:03d}",
                "x": ox,
                "y": oy,
                "hub_id": "H1",
                "origin_hub_id": "H1",
                "weight": _v2_order_weight(rng, heavy_prob=0.30),
                "priority": _v2_priority(rng),
                "spawn_tick": 0,
                "deadline_tick": deadline,
                "expire_tick": deadline + rng.randint(8, 16),
                "base_reward": round(rng.uniform(85.0, 200.0), 1),
                "perishable": False,
                "decay_rate": 0.0,
            }
        )
    wind_vx = round(rng.uniform(-2.0, 2.0), 1)
    wind_vy = round(rng.uniform(-2.0, 2.0), 1)
    return {
        "id": f"gen_v2_easy_{seed}",
        "name": f"V2 Easy Curriculum {seed}",
        "biome": "valley",
        "description": "V2 easy curriculum scenario (single hub, heavy-capable).",
        "seed": int(seed),
        "max_ticks": max_ticks,
        "fleet_budget": int(budget),
        "max_fleet_size": max_fleet_size,
        "default_fleet": default_fleet,
        "hubs": [hub],
        "storms": [],
        "wind_schedule": [{"tick": 0, "vx": wind_vx, "vy": wind_vy}],
        "no_fly_zones": [],
        "hub_blackouts": [],
        "recon_zones": [],
        "orders": orders,
        "hidden_orders": [],
    }


def _generate_v2_medium_curriculum_scenario(seed: int) -> dict[str, Any]:
    """V2 medium curriculum: two hubs, storm-over-hub, early NFZ, recon."""
    rng = random.Random(int(seed) * 10 + 13)
    max_ticks = 120
    hubs = _pick_hubs(rng, 2)
    budget = rng.randint(540, 720)
    max_fleet_size = 5
    default_fleet = _make_default_fleet(rng, hubs, budget, max_fleet_size)
    storm = _make_storms(rng, max_ticks)[0]
    if rng.random() < 0.7:
        hub = hubs[rng.randrange(len(hubs))]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        off = rng.uniform(0.0, float(storm["radius"]) * 0.3)
        storm["x"] = _clamp_coord(hub["x"] + math.cos(ang) * off)
        storm["y"] = _clamp_coord(hub["y"] + math.sin(ang) * off)
        storm["vx"] = round(rng.uniform(-0.5, 0.5), 2)
        storm["vy"] = round(rng.uniform(-0.5, 0.5), 2)
    storm["surges"] = [
        _v2_surge(rng, float(storm["radius"]), max_ticks, warn_lo=10, warn_hi=30)
    ]
    nfz = _v2_nfz_between_hubs(rng, hubs, max_ticks)
    zone_hub = hubs[rng.randrange(len(hubs))]
    z_ang = rng.uniform(0.0, 2.0 * math.pi)
    z_dist = rng.uniform(120.0, 240.0)
    zone_radius = round(rng.uniform(65.0, 95.0), 1)
    zone = {
        "id": "R1",
        "x": _clamp_coord(zone_hub["x"] + math.cos(z_ang) * z_dist),
        "y": _clamp_coord(zone_hub["y"] + math.sin(z_ang) * z_dist),
        "radius": zone_radius,
        "active_tick": rng.randint(0, 12),
        "expire_tick": min(220, max_ticks - 10 + rng.randint(70, 95)),
    }
    hidden_orders: list[dict[str, Any]] = []
    hidden_count = rng.randint(3, 5)
    for idx in range(hidden_count):
        theta = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(0.0, zone_radius * 0.8)
        ox = _clamp_coord(zone["x"] + math.cos(theta) * dist)
        oy = _clamp_coord(zone["y"] + math.sin(theta) * dist)
        hub_id = _nearest_hub_id(hubs, ox, oy)
        perishable = rng.random() < 0.20
        deadline = rng.randint(30, 48)
        hidden_orders.append(
            {
                "id": f"HO{idx + 1:03d}",
                "recon_zone_id": "R1",
                "x": ox,
                "y": oy,
                "hub_id": hub_id,
                "origin_hub_id": hub_id,
                "weight": _v2_order_weight(rng, heavy_prob=0.25),
                "priority": _v2_priority(rng),
                "rel_deadline": deadline,
                "rel_expire": deadline + rng.randint(20, 35),
                "base_reward": round(rng.uniform(85.0, 220.0), 1),
                "perishable": perishable,
                "decay_rate": (
                    round(rng.uniform(0.020, 0.028), 3)
                    if perishable
                    else 0.0
                ),
            }
        )
    order_count = rng.randint(24, 32)
    orders: list[dict[str, Any]] = []
    hub_ids = [h["id"] for h in hubs]
    last_spawn = max(0, max_ticks - 40)
    for idx in range(order_count):
        hub = hubs[rng.randrange(len(hubs))]
        if rng.random() < 0.65:
            theta = rng.uniform(0.0, 2.0 * math.pi)
            radius = rng.uniform(45.0, 260.0)
            ox = _clamp_coord(hub["x"] + math.cos(theta) * radius)
            oy = _clamp_coord(hub["y"] + math.sin(theta) * radius)
        else:
            ox = _clamp_coord(rng.uniform(40.0, 960.0))
            oy = _clamp_coord(rng.uniform(40.0, 960.0))
        hub_id = hub["id"] if idx < 4 else rng.choice(hub_ids)
        spawn = 0 if idx < 4 else rng.randint(0, last_spawn)
        deadline_span = rng.randint(24, 48)
        perishable = rng.random() < 0.25
        orders.append(
            {
                "id": f"O{idx + 1:03d}",
                "x": ox,
                "y": oy,
                "hub_id": hub_id,
                "origin_hub_id": hub_id,
                "weight": _v2_order_weight(rng, heavy_prob=0.30),
                "priority": _v2_priority(rng),
                "spawn_tick": spawn,
                "deadline_tick": spawn + deadline_span,
                "expire_tick": spawn + deadline_span + rng.randint(20, 35),
                "base_reward": round(rng.uniform(85.0, 220.0), 1),
                "perishable": perishable,
                "decay_rate": (
                    round(rng.uniform(0.020, 0.028), 3)
                    if perishable
                    else 0.0
                ),
            }
        )
    orders.sort(key=lambda o: (int(o["spawn_tick"]), o["id"]))
    for idx, order in enumerate(orders, start=1):
        order["id"] = f"O{idx:03d}"
    return {
        "id": f"gen_v2_medium_{seed}",
        "name": f"V2 Medium Curriculum {seed}",
        "biome": "coastal_gale",
        "description": "V2 medium curriculum (storm-over-hub, NFZ, recon, heavy).",
        "seed": int(seed),
        "max_ticks": max_ticks,
        "fleet_budget": int(budget),
        "max_fleet_size": max_fleet_size,
        "default_fleet": default_fleet,
        "hubs": hubs,
        "storms": [storm],
        "wind_schedule": _make_wind_schedule(rng, max_ticks),
        "no_fly_zones": [nfz],
        "hub_blackouts": [],
        "recon_zones": [zone],
        "orders": orders,
        "hidden_orders": hidden_orders,
    }


def generate_v2_scenario(seed: int) -> dict[str, Any]:
    """Targeted v2 domain-randomization profile for training/stress tests.

    Preserves the base `generate_scenario(seed)` RNG stream for all existing
    seeds; applies deterministic targeted edits for v2 training scenarios:
    storm-over-hub/pad with early surge, hub-to-hub NFZ mid-route warning,
    recon zone with hidden orders, and guaranteed heavy-cargo orders.
    """
    scenario = generate_scenario(seed)
    rng = random.Random(int(seed) * 1_000_003 + 977)
    max_ticks = int(scenario.get("max_ticks", 240))
    hubs = scenario["hubs"]

    storms = scenario.get("storms", [])
    if storms:
        storm = storms[0]
        storm["surges"] = []
        if rng.random() < 0.75:
            hub = hubs[rng.randrange(len(hubs))]
            ang = rng.uniform(0.0, 2.0 * math.pi)
            off = rng.uniform(0.0, float(storm["radius"]) * 0.3)
            storm["x"] = _clamp_coord(hub["x"] + math.cos(ang) * off)
            storm["y"] = _clamp_coord(hub["y"] + math.sin(ang) * off)
            storm["vx"] = round(rng.uniform(-0.5, 0.5), 2)
            storm["vy"] = round(rng.uniform(-0.5, 0.5), 2)
        elif len(hubs) >= 2:
            h1, h2 = rng.sample(hubs, 2)
            storm["x"] = _clamp_coord(
                0.5 * (h1["x"] + h2["x"]) + rng.uniform(-25.0, 25.0)
            )
            storm["y"] = _clamp_coord(
                0.5 * (h1["y"] + h2["y"]) + rng.uniform(-25.0, 25.0)
            )
        storm["surges"] = [
            _v2_surge(rng, float(storm["radius"]), max_ticks)
        ]

    nfzs = scenario.get("no_fly_zones", [])
    if nfzs:
        zone = nfzs[0]
        replacement = _v2_nfz_between_hubs(
            rng, hubs, max_ticks, zone_id=str(zone["id"])
        )
        zone.update(replacement)
    else:
        nfzs.append(_v2_nfz_between_hubs(rng, hubs, max_ticks))
    scenario["no_fly_zones"] = nfzs

    recon = scenario.get("recon_zones", [])
    hidden_orders = scenario.get("hidden_orders", [])
    visible_orders = scenario.get("orders", [])
    if recon:
        zone = recon[0]
        zone["active_tick"] = min(
            int(zone.get("active_tick", 0)), rng.randint(0, 15)
        )
        zone["expire_tick"] = max(
            int(zone.get("expire_tick", max_ticks - 10)),
            int(zone["active_tick"]) + 90,
        )
    else:
        hub = hubs[rng.randrange(len(hubs))]
        ang = rng.uniform(0.0, 2.0 * math.pi)
        dist = rng.uniform(120.0, 240.0)
        radius = round(rng.uniform(70.0, 105.0), 1)
        active_tick = rng.randint(0, 15)
        zone = {
            "id": "R1",
            "x": _clamp_coord(hub["x"] + math.cos(ang) * dist),
            "y": _clamp_coord(hub["y"] + math.sin(ang) * dist),
            "radius": radius,
            "active_tick": active_tick,
            "expire_tick": min(220, active_tick + rng.randint(150, 185)),
        }
        n_add = rng.randint(5, 8)
        n_add = max(0, min(n_add, 205 - len(visible_orders) - len(hidden_orders)))
        if n_add > 0 and len(visible_orders) > n_add + 4:
            visible_orders = visible_orders[:-n_add]
            scenario["orders"] = visible_orders
            for idx in range(n_add):
                theta = rng.uniform(0.0, 2.0 * math.pi)
                d = rng.uniform(0.0, radius * 0.8)
                ox = _clamp_coord(zone["x"] + math.cos(theta) * d)
                oy = _clamp_coord(zone["y"] + math.sin(theta) * d)
                hub_id = _nearest_hub_id(hubs, ox, oy)
                heavy = rng.random() < 0.30
                weight = (
                    round(rng.uniform(8.0, 12.0), 1)
                    if heavy
                    else round(rng.uniform(1.0, 4.0), 1)
                )
                priority = _v2_priority(rng)
                perishable = rng.random() < 0.25
                deadline = rng.randint(30, 48)
                hidden_orders.append(
                    {
                        "id": f"HO{idx + 1:03d}",
                        "recon_zone_id": zone["id"],
                        "x": ox,
                        "y": oy,
                        "hub_id": hub_id,
                        "origin_hub_id": hub_id,
                        "weight": weight,
                        "priority": priority,
                        "rel_deadline": deadline,
                        "rel_expire": deadline + rng.randint(20, 35),
                        "base_reward": round(rng.uniform(85.0, 220.0), 1),
                        "perishable": perishable,
                        "decay_rate": (
                            round(rng.uniform(0.020, 0.028), 3)
                            if perishable
                            else 0.0
                        ),
                    }
                )
            scenario["hidden_orders"] = hidden_orders
        recon = [zone]
    scenario["recon_zones"] = recon
    all_orders = visible_orders + hidden_orders
    heavy_count = sum(
        1
        for order in all_orders
        if float(order.get("weight", 0.0)) > float(DRONE_SPECS["RUNNER"]["max_payload"])
    )
    if all_orders and heavy_count / len(all_orders) < 0.28:
        need = int(math.ceil(0.28 * len(all_orders))) - heavy_count
        pool = [
            order
            for order in visible_orders
            if float(order.get("weight", 0.0))
            <= float(DRONE_SPECS["RUNNER"]["max_payload"])
        ]
        rng.shuffle(pool)
        for order in pool[: max(0, need)]:
            order["weight"] = round(rng.uniform(8.0, 14.5), 1)
    early_orders = [
        order for order in visible_orders if int(order.get("spawn_tick", 0)) <= 5
    ]
    if early_orders and all(
        float(order.get("weight", 0.0))
        <= float(DRONE_SPECS["RUNNER"]["max_payload"])
        for order in early_orders
    ):
        early_orders[0]["weight"] = round(rng.uniform(8.0, 14.0), 1)
    if hidden_orders and rng.random() < 0.7:
        hidden_orders[0]["weight"] = round(
            max(float(hidden_orders[0].get("weight", 0.0)), rng.uniform(8.0, 12.0)), 1
        )
    scenario["description"] = "V2 randomized training scenario with targeted hazards."
    return scenario


def generate_v2_curriculum_scenario(seed: int, level: int) -> dict[str, Any]:
    """Deterministic v2 curriculum: 0=easy, 1=medium, 2+=targeted full."""
    lvl = int(level)
    if lvl <= 0:
        return _generate_v2_easy_curriculum_scenario(seed)
    if lvl == 1:
        return _generate_v2_medium_curriculum_scenario(seed)
    return generate_v2_scenario(seed)


def generate_v2_stress_scenarios() -> list[dict[str, Any]]:
    """Fixed v2 stress evaluation suite (separate from validation seeds)."""
    return [generate_v2_scenario(seed) for seed in V2_STRESS_SEEDS]


def draft_mix_mode(seed: int) -> str:
    """Deterministic 50/25/25 v2-recruiter / mixed-heavy / heavy-heavy mix."""
    mod = int(seed) % 4
    if mod in (0, 1):
        return "v2_recruiter"
    if mod == 2:
        return "mixed_heavy"
    return "heavy_heavy"


def _draft_config_from_scenario(scenario: dict[str, Any]) -> dict[str, Any]:
    """Build the static tick-0 config fields used by the runtime recruiter."""
    hidden_orders = [
        o
        for o in list(scenario.get("hidden_orders", []) or [])
        if isinstance(o, dict)
    ]
    hidden_by_zone: dict[str, int] = {}
    for order in hidden_orders:
        zone_id = str(order.get("recon_zone_id", ""))
        hidden_by_zone[zone_id] = hidden_by_zone.get(zone_id, 0) + 1
    recon_zones = []
    for zone in list(scenario.get("recon_zones", []) or []):
        if not isinstance(zone, dict):
            continue
        zone_id = str(zone.get("id", ""))
        recon_zones.append(
            {
                "id": zone_id,
                "x": float(zone.get("x", 0.0)),
                "y": float(zone.get("y", 0.0)),
                "radius": float(zone.get("radius", 0.0)),
                "active_tick": int(zone.get("active_tick", 0)),
                "expire_tick": int(zone.get("expire_tick", 0)),
                "hidden_order_count": int(
                    hidden_by_zone.get(zone_id, 0)
                ),
            }
        )
    wind_forecast = []
    for wind in list(scenario.get("wind_schedule", []) or []):
        if not isinstance(wind, dict):
            continue
        tick = int(wind.get("tick", 0))
        if tick <= 20:
            wind_forecast.append(
                {
                    "tick": tick,
                    "vx": float(wind.get("vx", 0.0)),
                    "vy": float(wind.get("vy", 0.0)),
                }
            )
    blackouts = []
    for blackout in list(scenario.get("hub_blackouts", []) or []):
        if not isinstance(blackout, dict):
            continue
        if int(blackout.get("warn_tick", 10**9)) <= 20:
            blackouts.append(copy.deepcopy(blackout))
    default_fleet = scenario.get("default_fleet") or scenario.get("drones") or []
    return {
        "biome": str(scenario.get("biome", "")),
        "map_size": MAX_MAP_SIZE,
        "max_ticks": int(scenario.get("max_ticks", 240)),
        "hubs": copy.deepcopy(list(scenario.get("hubs", []))),
        "fleet_budget": int(scenario.get("fleet_budget", 1000)),
        "max_fleet_size": int(scenario.get("max_fleet_size", 14)),
        "drone_specs": {
            drone_class: dict(DRONE_SPECS[drone_class])
            for drone_class in ("SCOUT", "RUNNER", "HEAVY")
        },
        "default_fleet": copy.deepcopy(list(default_fleet)),
        "initial_storms": copy.deepcopy(
            list(scenario.get("storms", []) or [])
        ),
        "initial_wind_forecast": wind_forecast,
        "initial_hub_blackouts": blackouts,
        "initial_recon_zones": recon_zones,
    }


def _feasible_draft_compositions(
    budget: int, max_size: int
) -> list[tuple[int, int, int]]:
    costs = {
        dc: int(DRONE_SPECS[dc]["cost"])
        for dc in ("SCOUT", "RUNNER", "HEAVY")
    }
    out: list[tuple[int, int, int]] = []
    for s in range(max_size + 1):
        for r in range(max_size - s + 1):
            for h in range(max_size - s - r + 1):
                total = s + r + h
                if total < 1 or total > max_size:
                    continue
                cost = s * costs["SCOUT"] + r * costs["RUNNER"] + h * costs["HEAVY"]
                if cost <= budget:
                    out.append((s, r, h))
    return out


def sample_training_draft(
    scenario: dict[str, Any],
    seed: int | None = None,
    *,
    mode: str | None = None,
) -> list[dict[str, str]] | None:
    """Training-only deterministic mixed/heavy fleet draft sampler.

    Mode mix by scenario seed mod 4: 0,1 -> final v2 adaptive recruiter draft
    (runtime distribution, config-only); 2 -> mixed heavy (1-2 HEAVY);
    3 -> heavy-heavy (>=50% HEAVY where feasible). The explicit
    ``v1_no_heavy`` control mode remains available via ``mode=``. All
    returned drafts are validated within budget/max size.
    """
    if not isinstance(scenario, dict):
        return None
    seed_value = int(scenario.get("seed", 0) if seed is None else seed)
    chosen_mode = str(mode) if mode is not None else draft_mix_mode(seed_value)
    config = _draft_config_from_scenario(scenario)
    hubs = config["hubs"]
    if not hubs:
        return None
    budget = int(config["fleet_budget"])
    max_size = int(config["max_fleet_size"])
    if chosen_mode == "v2_recruiter":
        return recruit_fleet(config)
    if chosen_mode == "v1_no_heavy":
        # Explicitly disable WP-22 HEAVY soft guarantee/adaptation so this
        # control mode keeps the historical no-HEAVY composition.
        return recruit_fleet(config, NO_HEAVY_RECRUITER_CONFIG)
    feasible = _feasible_draft_compositions(budget, max_size)
    if not feasible:
        return recruit_fleet(config)
    if chosen_mode == "mixed_heavy":
        pool = [
            (s, r, h) for s, r, h in feasible if 1 <= h <= 2 and s + r >= 1
        ]
        if not pool:
            pool = [(s, r, h) for s, r, h in feasible if h >= 1 and s + r >= 1]
    elif chosen_mode == "heavy_heavy":
        pool = [
            (s, r, h)
            for s, r, h in feasible
            if h >= 2 and h * 2 >= (s + r + h)
        ]
        if not pool:
            pool = [(s, r, h) for s, r, h in feasible if h >= 2]
        if not pool:
            pool = [(s, r, h) for s, r, h in feasible if h >= 1 and s + r >= 1]
    else:
        pool = []
    if not pool:
        return recruit_fleet(config)
    max_total = max(s + r + h for s, r, h in pool)
    shortlist = sorted(
        (
            (s, r, h)
            for s, r, h in pool
            if s + r + h >= max_total - 1
        ),
        key=lambda counts: (
            counts[0] + counts[1] + counts[2],
            counts[2],
            counts[0],
            counts[1],
        ),
        reverse=True,
    )
    rng = random.Random(
        seed_value * 1_000_003 + {"mixed_heavy": 31, "heavy_heavy": 67}.get(chosen_mode, 11)
    )
    counts = shortlist[rng.randrange(len(shortlist))]
    recruiter = FleetRecruiter()
    allocations = recruiter.hub_allocations(config, sum(counts))
    for sequence in allocations:
        draft = recruiter.build_draft(config, counts, sequence)
        if not draft:
            continue
        _, errors = validate_fleet_draft(
            draft,
            fleet_budget=budget,
            max_fleet_size=max_size,
            known_hub_ids={str(h["id"]) for h in hubs},
        )
        if not errors:
            return draft
    return recruit_fleet(config)


def train_seed(index: int) -> int:
    """Return the deterministic seed for train scenario index (>=0)."""
    if index < 0:
        raise ValueError("index must be >= 0")
    return TRAIN_SEED_BASE + int(index)


def validation_seed(index: int) -> int:
    """Return the held-out validation seed for index in [0, VALIDATION_SEED_COUNT)."""
    if not (0 <= index < VALIDATION_SEED_COUNT):
        raise ValueError(f"validation index must be in [0, {VALIDATION_SEED_COUNT})")
    return VALIDATION_SEEDS[index]


def generate_train_batch(
    count: int, start_index: int = 0
) -> list[dict[str, Any]]:
    """Generate a deterministic batch of training scenarios."""
    return [
        generate_scenario(train_seed(start_index + i))
        for i in range(int(count))
    ]


def generate_validation_scenarios() -> list[dict[str, Any]]:
    """Generate the fixed held-out validation scenario suite."""
    return [generate_scenario(seed) for seed in VALIDATION_SEEDS]
