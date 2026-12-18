"""Deterministic Clean Held-Out Dataset Generator for Cycle 03 Causal & Mechanism Experiments
(`src/generate_cycle03_dataset.py`).

Uses `seed=20261220` with strictly disjoint entity pools from BOTH Cycle 01 (`seed=20261218`)
and Cycle 02 (`seed=20261219`), and mechanically verifies:
  1. Zero overlap against `data/cycle01_prompts.json.gz` and `data/cycle02_heldout_prompts.json.gz`.
  2. 300/300 (100.0%) `value_ok == syntax_ok == strict_ok == True` on `gold_strict_str`
     under `src/scoring_v2.py` (via `task.replace("-CLEAN", "")`).
  3. Both structural boundary prefixes (`kind == "boundary"`) and non-boundary content control
     prefixes (`kind == "control"`) attached to every item.

Generates 300 prompts (all K=0):
  - JSON-EXT-CLEAN  : 100 prompts (unambiguous single `Client ID: XX-####`, no `Record #NNN`)
  - KV-STRICT-CLEAN : 100 prompts (disjoint `OPS/DBX/API/SEC` codes)
  - TOOL-CALL-CLEAN : 100 prompts (disjoint cities/rooms/currencies/services)

Strict invariant: AST assert == 0.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.scoring_v2 import score_record_v2

SEED = 20261220
C1_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"
C2_PATH = REPO_ROOT / "data" / "cycle02_heldout_prompts.json.gz"
OUT_PATH = REPO_ROOT / "data" / "cycle03_clean_prompts.json.gz"

SYS_PROMPTS = {
    "JSON-EXT-CLEAN": (
        "You are a strict structured-data extractor. "
        "Output ONLY a single-line valid JSON object with exact keys "
        '{"id": "...", "date": "...", "amount": 123, "status": "..."}. '
        'Set "id" to the exact Client ID (e.g., "UV-1234") and "amount" to an integer. '
        "Do NOT output markdown code blocks (no ```), prefixes, explanations, or extra text."
    ),
    "KV-STRICT-CLEAN": (
        "You are a strict log field extractor. "
        "Output ONLY a single line in the exact format: REGION=..., PRIORITY=..., CODE=... "
        'Do NOT include any prefix (such as "Output: "), markdown, or explanation.'
    ),
    "TOOL-CALL-CLEAN": (
        "You are a strict tool invocation router. Available tools:\n"
        '1. get_weather(city: str, unit: "C"|"F")\n'
        "2. book_room(room: str, guests: int, nights: int)\n"
        "3. convert_currency(amount: int, src: str, dst: str)\n"
        '4. create_ticket(service: str, severity: "LOW"|"MED"|"HIGH", code: int)\n'
        'Output ONLY a single-line valid JSON object of the form {"tool": "...", "args": {...}}. '
        "Do NOT output markdown code fences (no ```), prefixes, explanations, or extra lines."
    ),
}


def _gen_json_clean(
    rng: random.Random,
    used_ids: set[str],
    used_dates: set[str],
    used_amts: set[int],
) -> dict[str, Any]:
    prefixes = ["UV", "VW", "WX", "XY", "YZ", "TU", "ST", "RS"]
    while True:
        cust_id = f"{rng.choice(prefixes)}-{rng.randint(1000, 9999)}"
        if cust_id not in used_ids:
            used_ids.add(cust_id)
            break
    while True:
        year = rng.choice([2018, 2019, 2020])
        month = rng.randint(1, 12)
        day = rng.randint(1, 28)
        date_str = f"{year:04d}-{month:02d}-{day:02d}"
        if date_str not in used_dates:
            break
    while True:
        amount = rng.randint(20050, 29950)
        if amount not in used_amts:
            used_amts.add(amount)
            break
    status = rng.choice(["PAID", "PENDING", "CANCELLED"])
    templates = [
        f"Client ID: {cust_id} | Date: {date_str} | Amount: USD {amount} | Status: {status}.",
        f"Billing summary for Client ID {cust_id} on {date_str}: amount USD {amount}, status {status}.",
    ]
    raw_in = rng.choice(templates)
    gold = {"id": cust_id, "date": date_str, "amount": amount, "status": status}
    gstr = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    marker = '"status": "'
    pos = gstr.rfind(marker)
    if pos == -1:
        raise RuntimeError(f"Failed to locate status marker in {gstr}")
    ctrl_prefix = gstr[: pos + len(marker)]
    return {
        "raw_input": raw_in,
        "gold": gold,
        "gold_strict_str": gstr,
        "tf_prefixes": [
            {
                "probe_name": "boundary_eos",
                "kind": "boundary",
                "target_kind": "eos",
                "prefix": gstr,
                "expected_next_str": "",
            },
            {
                "probe_name": "control_status_val",
                "kind": "control",
                "target_kind": "next_str",
                "prefix": ctrl_prefix,
                "expected_next_str": status,
            },
        ],
    }


def _gen_kv_clean(rng: random.Random, idx: int, used_codes: set[str]) -> dict[str, Any]:
    region = rng.choice(["us-east", "us-west", "eu-west", "eu-cent", "ap-east", "ap-south"])
    priority = rng.choice(["P1", "P2", "P3", "P4"])
    while True:
        code = f"{rng.choice(['OPS', 'DBX', 'API', 'SEC'])}-{rng.randint(100, 999)}"
        if code not in used_codes:
            used_codes.add(code)
            break
    node = f"node-{rng.randint(100, 999)}"
    latency = rng.randint(10, 890)
    templates = [
        f"ts=2020-08-14T04:{idx % 60:02d}:22Z node={node} zone={region} prio={priority} code={code} ms={latency}",
        f"[{node}] latency={latency}ms | region: {region} | priority: {priority} | code: {code}",
    ]
    raw_in = rng.choice(templates)
    gold = {"REGION": region, "PRIORITY": priority, "CODE": code}
    gstr = f"REGION={region}, PRIORITY={priority}, CODE={code}"
    return {
        "raw_input": raw_in,
        "gold": gold,
        "gold_strict_str": gstr,
        "tf_prefixes": [
            {
                "probe_name": "boundary_comma_1",
                "kind": "boundary",
                "target_kind": "comma",
                "prefix": f"REGION={region}",
                "expected_next_str": ",",
            },
            {
                "probe_name": "boundary_comma_2",
                "kind": "boundary",
                "target_kind": "comma",
                "prefix": f"REGION={region}, PRIORITY={priority}",
                "expected_next_str": ",",
            },
            {
                "probe_name": "control_region_val",
                "kind": "control",
                "target_kind": "next_str",
                "prefix": "REGION=",
                "expected_next_str": region,
            },
        ],
    }


def _gen_tool_clean(rng: random.Random, idx: int) -> dict[str, Any]:
    kind = idx % 4
    if kind == 0:
        city = rng.choice(
            [
                "Lisbon",
                "Prague",
                "Vienna",
                "Oslo",
                "Helsinki",
                "Warsaw",
                "Athens",
                "Brussels",
                "Budapest",
                "Stockholm",
                "Copenhagen",
                "Reykjavik",
                "Sofia",
                "Zagreb",
                "Tallinn",
                "Riga",
                "Vilnius",
                "Ljubljana",
            ]
        )
        unit = rng.choice(["C", "F"])
        req = f"Fetch the current weather for {city} in unit {unit}."
        gold = {"tool": "get_weather", "args": {"city": city, "unit": unit}}
    elif kind == 1:
        room = rng.choice(["Deluxe", "Executive", "Penthouse", "Terrace"])
        guests = rng.randint(1, 4)
        nights = rng.randint(1, 8)
        req = f"Reserve a {room} room for {guests} guests for {nights} nights."
        gold = {"tool": "book_room", "args": {"room": room, "guests": guests, "nights": nights}}
    elif kind == 2:
        amount = rng.choice([125, 275, 450, 720, 960, 1850, 4200])
        pair = rng.choice([("NOK", "EUR"), ("DKK", "USD"), ("NZD", "JPY"), ("MXN", "USD"), ("PLN", "EUR")])
        req = f"Exchange {amount} {pair[0]} to {pair[1]}."
        gold = {"tool": "convert_currency", "args": {"amount": amount, "src": pair[0], "dst": pair[1]}}
    else:
        service = rng.choice(["billing", "search", "storage", "gateway", "scheduler"])
        severity = rng.choice(["LOW", "MED", "HIGH"])
        code = rng.randint(1000, 1999)
        req = f"Open a {severity} severity ticket for {service} with code {code}."
        gold = {"tool": "create_ticket", "args": {"service": service, "severity": severity, "code": code}}
    gstr = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    return {
        "raw_input": req,
        "gold": gold,
        "gold_strict_str": gstr,
        "tf_prefixes": [
            {
                "probe_name": "boundary_eos",
                "kind": "boundary",
                "target_kind": "eos",
                "prefix": gstr,
                "expected_next_str": "",
            },
            {
                "probe_name": "control_tool_name",
                "kind": "control",
                "target_kind": "next_str",
                "prefix": '{"tool": "',
                "expected_next_str": gold["tool"],
            },
        ],
    }


def _format_user_prompt(task: str, raw_input: str) -> str:
    if task == "JSON-EXT-CLEAN":
        return (
            f"Input: {raw_input}\n"
            'Return ONLY the single-line JSON object {"id": "...", "date": "...", "amount": 123, "status": "..."} '
            'where "id" is the exact Client ID:'
        )
    if task == "KV-STRICT-CLEAN":
        return f"Input: {raw_input}\nReturn ONLY the single line REGION=..., PRIORITY=..., CODE=...:"
    if task == "TOOL-CALL-CLEAN":
        return f"Input: {raw_input}\n" + 'Return ONLY the single-line JSON object {"tool": "...", "args": {...}}:'
    raise ValueError(f"Unsupported Cycle 03 task: {task}")


def main() -> None:
    if not C1_PATH.exists() or not C2_PATH.exists():
        raise FileNotFoundError("Cycle 01 and Cycle 02 datasets must exist before generating Cycle 03.")

    with gzip.open(C1_PATH, "rt", encoding="utf-8") as f:
        c1 = json.load(f)
    with gzip.open(C2_PATH, "rt", encoding="utf-8") as f:
        c2 = json.load(f)

    prior_raws = {p["raw_input"] for p in c1["prompts"]} | {p["raw_input"] for p in c2["prompts"]}
    used_ids = (
        {p["gold"]["id"] for p in c1["prompts"] if p["task"].startswith("JSON-EXT")}
        | {p["gold"]["id"] for p in c2["prompts"] if p["task"].startswith("JSON-EXT")}
    )
    used_dates = (
        {p["gold"]["date"] for p in c1["prompts"] if p["task"].startswith("JSON-EXT")}
        | {p["gold"]["date"] for p in c2["prompts"] if p["task"].startswith("JSON-EXT")}
    )
    used_amts = (
        {p["gold"]["amount"] for p in c1["prompts"] if p["task"].startswith("JSON-EXT")}
        | {p["gold"]["amount"] for p in c2["prompts"] if p["task"].startswith("JSON-EXT")}
    )
    used_codes = (
        {p["gold"]["CODE"] for p in c1["prompts"] if p["task"].startswith("KV-STRICT")}
        | {p["gold"]["CODE"] for p in c2["prompts"] if p["task"].startswith("KV-STRICT")}
    )

    rng = random.Random(SEED)
    prompts: list[dict[str, Any]] = []
    seen_c3_raws: set[str] = set()

    plan = [
        ("JSON-EXT-CLEAN", 100),
        ("KV-STRICT-CLEAN", 100),
        ("TOOL-CALL-CLEAN", 100),
    ]

    for task, count in plan:
        for i in range(count):
            for _attempt in range(50):
                if task == "JSON-EXT-CLEAN":
                    item = _gen_json_clean(rng, used_ids, used_dates, used_amts)
                elif task == "KV-STRICT-CLEAN":
                    item = _gen_kv_clean(rng, i, used_codes)
                else:
                    item = _gen_tool_clean(rng, i)
                if item["raw_input"] not in prior_raws and item["raw_input"] not in seen_c3_raws:
                    seen_c3_raws.add(item["raw_input"])
                    break
            else:
                raise RuntimeError(f"Failed to generate unique raw_input for {task} idx={i}")

            # Mechanical gold verification under Append-Only scoring_v2
            base_task = task.replace("-CLEAN", "")
            sc = score_record_v2(base_task, item["gold_strict_str"], item["gold"])
            if not (sc["value_ok"] and sc["syntax_ok"] and sc["strict_ok"]):
                raise RuntimeError(f"gold_strict_str failed scoring_v2 on {task} idx={i}: {sc}")

            prompts.append(
                {
                    "prompt_id": f"C3_{task}_K0_{i:03d}",
                    "task": task,
                    "base_task": base_task,
                    "shot": 0,
                    "item_idx": i,
                    "raw_input": item["raw_input"],
                    "prompt_text": _format_user_prompt(task, item["raw_input"]),
                    "gold": item["gold"],
                    "gold_strict_str": item["gold_strict_str"],
                    "tf_prefixes": item["tf_prefixes"],
                }
            )

    if len(prompts) != 300:
        raise RuntimeError(f"Expected 300 prompts, got {len(prompts)}")

    # Final mechanical zero-overlap check
    c3_raws = {p["raw_input"] for p in prompts}
    overlap = c3_raws & prior_raws
    if overlap:
        raise RuntimeError(f"Overlap detected with Cycle 01/02: {len(overlap)} items")

    payload = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 03 (Clean Held-Out Causal & Boundary-vs-Control Logit Probing)",
        "seed": SEED,
        "timestamp_utc": "2026-12-18T00:00:00+00:00",
        "total_prompts": len(prompts),
        "task_counts": {t: c for t, c in plan},
        "gold_scoring_v2_verified": f"{len(prompts)}/{len(prompts)}",
        "zero_overlap_vs_cycle01_cycle02": True,
        "system_prompts": SYS_PROMPTS,
        "prompts": prompts,
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    raw_bytes = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    with gzip.GzipFile(filename=str(OUT_PATH), mode="wb", mtime=0) as gz:
        gz.write(raw_bytes)

    sha = hashlib.sha256(OUT_PATH.read_bytes()).hexdigest()
    print(f"Wrote {OUT_PATH}")
    print(f"  total_prompts={len(prompts)} | gold_verified=300/300 (100.0%) | overlap=0")
    print(f"  dataset_sha256={sha}")


if __name__ == "__main__":
    main()
