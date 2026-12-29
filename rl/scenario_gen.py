"""Randomized scenario generator for training and validation (training-only module).

Generates JSON-compatible scenario dictionaries matching the public scenario
schema and the hidden-map notes (tighter budgets, pad shortages, heavier cargo,
rotating blackouts, relays, larger recon zones, 145–205 orders).

Deterministic: the same seed always produces the exact same scenario.
"""

from __future__ import annotations

import math
import random
from typing import Any, Sequence

from skyfleet.helpers import DRONE_SPECS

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
