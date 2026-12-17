"""Deterministic Held-Out Dataset Generator for Cycle 02 Mechanism Probing (`src/generate_cycle02_dataset.py`).

Uses `seed=20261219` with strictly disjoint entity pools from Cycle 01 (`seed=20261218`) and
mechanically verifies zero overlap against `data/cycle01_prompts.json.gz`.

Generates 400 prompts (all K=0):
  - JSON-EXT            : 100 prompts (standard instruction)
  - JSON-EXT-PARAPHRASE :  50 prompts (paraphrased instruction)
  - KV-STRICT           : 100 prompts (standard instruction)
  - KV-STRICT-PARAPHRASE:  50 prompts (paraphrased instruction)
  - TOOL-CALL           : 100 prompts (standard instruction)

Includes exact Teacher-forcing matched-prefix metadata (`tf_prefixes`) for logit probing.
Strict invariant: AST assert == 0.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any

SEED = 20261219
REPO_ROOT = Path(__file__).resolve().parent.parent
C1_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"
OUT_PATH = REPO_ROOT / "data" / "cycle02_heldout_prompts.json.gz"

SYS_PROMPTS = {
    "JSON-EXT": (
        "You are a strict structured-data extractor. "
        "Output ONLY a single-line valid JSON object with exact keys "
        '{"id": "...", "date": "...", "amount": 123, "status": "..."}. '
        "Do NOT output markdown code blocks (no ```), prefixes, explanations, or extra text."
    ),
    "JSON-EXT-PARAPHRASE": (
        "Extract the fields from the memo into one compact JSON line containing keys id, date, amount (integer), and status. "
        "Respond with raw JSON only: no code fences, no lead-in words, and no trailing commentary."
    ),
    "KV-STRICT": (
        "You are a strict log field extractor. "
        "Output ONLY a single line in the exact format: REGION=..., PRIORITY=..., CODE=... "
        'Do NOT include any prefix (such as "Output: "), markdown, or explanation.'
    ),
    "KV-STRICT-PARAPHRASE": (
        "Parse the log entry and reply with exactly one comma-separated key-value line: REGION=<val>, PRIORITY=<val>, CODE=<val>. "
        "No labels before REGION, no markdown, and no additional text."
    ),
    "TOOL-CALL": (
        "You are a strict tool invocation router. Available tools:\n"
        '1. get_weather(city: str, unit: "C"|"F")\n'
        "2. book_room(room: str, guests: int, nights: int)\n"
        "3. convert_currency(amount: int, src: str, dst: str)\n"
        '4. create_ticket(service: str, severity: "LOW"|"MED"|"HIGH", code: int)\n'
        'Output ONLY a single-line valid JSON object of the form {"tool": "...", "args": {...}}. '
        "Do NOT output markdown code fences (no ```), prefixes, explanations, or extra lines."
    ),
}


def _gen_json_item(rng: random.Random, idx: int, used_ids: set[str], used_dates: set[str], used_amts: set[int]) -> dict[str, Any]:
    # Strictly disjoint prefixes (JK..RZ), years (2021-2023), and amounts (10000-19999)
    while True:
        cust_id = f"{rng.choice(['JK', 'KM', 'LN', 'MP', 'NQ', 'PR', 'QS', 'RT'])}-{rng.randint(1000, 9999)}"
        if cust_id not in used_ids:
            used_ids.add(cust_id)
            break
    year = rng.choice([2021, 2022, 2023])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    date_str = f"{year:04d}-{month:02d}-{day:02d}"
    if date_str in used_dates:
        raise ValueError(f"Date collision with Cycle 01: {date_str}")
    while True:
        amount = rng.randint(10050, 19950)
        if amount not in used_amts:
            used_amts.add(amount)
            break
    status = rng.choice(["PAID", "PENDING", "CANCELLED"])
    dept = rng.choice(["Treasury", "Audit", "Fulfillment", "Accounts", "Supply"])
    templates = [
        f"Record #{idx:03d} ({dept}): Client {cust_id} billed on {date_str} for ${amount}. Status: {status}.",
        f"[{dept} Ledger] Customer {cust_id} | Date: {date_str} | Amount USD {amount} | Status={status}.",
    ]
    raw_in = rng.choice(templates)
    gold = {"id": cust_id, "date": date_str, "amount": amount, "status": status}
    gstr = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    return {
        "raw_input": raw_in,
        "gold": gold,
        "gold_strict_str": gstr,
        "tf_prefixes": [{"probe_name": "after_close_brace", "prefix": gstr}],
    }


def _gen_kv_item(rng: random.Random, idx: int, used_codes: set[str]) -> dict[str, Any]:
    region = rng.choice(["us-east", "us-west", "eu-west", "eu-cent", "ap-east", "ap-south"])
    priority = rng.choice(["P1", "P2", "P3", "P4"])
    # Disjoint 3-letter prefixes SYS/NET/CPU/MEM
    while True:
        code = f"{rng.choice(['SYS', 'NET', 'CPU', 'MEM'])}-{rng.randint(100, 999)}"
        if code not in used_codes:
            used_codes.add(code)
            break
    host = f"srv-{rng.randint(100, 999)}"
    latency = rng.randint(15, 950)
    templates = [
        f"ts=2023-11-05T01:{idx % 60:02d}:10Z host={host} zone={region} prio={priority} event={code} ms={latency}",
        f"[{host}] rtt={latency}ms | region: {region} | priority: {priority} | code: {code}",
    ]
    raw_in = rng.choice(templates)
    gold = {"REGION": region, "PRIORITY": priority, "CODE": code}
    gstr = f"REGION={region}, PRIORITY={priority}, CODE={code}"
    return {
        "raw_input": raw_in,
        "gold": gold,
        "gold_strict_str": gstr,
        "kv_prefix_1": f"REGION={region}",
        "kv_prefix_2": f"REGION={region}, PRIORITY={priority}",
        "tf_prefixes": [
            {"probe_name": "kv_prefix_1", "prefix": f"REGION={region}"},
            {"probe_name": "kv_prefix_2", "prefix": f"REGION={region}, PRIORITY={priority}"},
        ],
    }


def _gen_tool_item(rng: random.Random, idx: int) -> dict[str, Any]:
    kind = idx % 4
    if kind == 0:
        # Disjoint cities from Cycle 01
        city = rng.choice(["Boston", "Denver", "Dublin", "Zurich", "Milan", "Madrid", "Sydney", "Toronto"])
        unit = rng.choice(["C", "F"])
        req = f"Retrieve the weather forecast for {city} in unit {unit}."
        gold = {"tool": "get_weather", "args": {"city": city, "unit": unit}}
    elif kind == 1:
        room = rng.choice(["King", "Queen", "Studio", "Loft"])
        guests = rng.randint(1, 5)
        nights = rng.randint(2, 9)
        req = f"Book a {room} room for {guests} guests staying {nights} nights."
        gold = {"tool": "book_room", "args": {"room": room, "guests": guests, "nights": nights}}
    elif kind == 2:
        amount = rng.choice([75, 150, 320, 640, 880, 1450, 3100])
        pair = rng.choice([("CAD", "USD"), ("AUD", "JPY"), ("CHF", "EUR"), ("SEK", "EUR"), ("SGD", "USD")])
        req = f"Convert {amount} {pair[0]} into {pair[1]}."
        gold = {"tool": "convert_currency", "args": {"amount": amount, "src": pair[0], "dst": pair[1]}}
    else:
        service = rng.choice(["payments", "analytics", "cache", "queue", "mailer"])
        severity = rng.choice(["LOW", "MED", "HIGH"])
        code = rng.randint(600, 999)
        req = f"Create a {severity} severity ticket for {service} with code {code}."
        gold = {"tool": "create_ticket", "args": {"service": service, "severity": severity, "code": code}}
    gstr = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    return {
        "raw_input": req,
        "gold": gold,
        "gold_strict_str": gstr,
        "tf_prefixes": [{"probe_name": "after_close_brace", "prefix": gstr}],
    }


def _format_user_prompt(task: str, raw_input: str) -> str:
    if task == "JSON-EXT":
        return f"Input: {raw_input}\n" + 'Return ONLY the single-line JSON object {"id": "...", "date": "...", "amount": 123, "status": "..."}:'
    if task == "JSON-EXT-PARAPHRASE":
        return f"Memo: {raw_input}\nRespond with one raw JSON line (keys: id, date, amount, status):"
    if task == "KV-STRICT":
        return f"Input: {raw_input}\nReturn ONLY the single line REGION=..., PRIORITY=..., CODE=...:"
    if task == "KV-STRICT-PARAPHRASE":
        return f"Log: {raw_input}\nOutput exactly one comma-separated line (REGION=..., PRIORITY=..., CODE=...):"
    return f"Input: {raw_input}\n" + 'Return ONLY the single-line JSON object {"tool": "...", "args": {...}}:'


def main() -> None:
    with gzip.open(C1_PATH, "rt", encoding="utf-8") as f:
        c1 = json.load(f)
    c1_raws = {p["raw_input"] for p in c1["prompts"]}
    c1_ids = {p["gold"]["id"] for p in c1["prompts"] if p["task"] == "JSON-EXT"}
    c1_dates = {p["gold"]["date"] for p in c1["prompts"] if p["task"] == "JSON-EXT"}
    c1_amts = {int(p["gold"]["amount"]) for p in c1["prompts"] if p["task"] == "JSON-EXT"}
    c1_codes = {p["gold"]["CODE"] for p in c1["prompts"] if p["task"] == "KV-STRICT"}
    c1_cities = {p["gold"]["args"]["city"] for p in c1["prompts"] if p["task"] == "TOOL-CALL" and p["gold"]["tool"] == "get_weather"}

    rng = random.Random(SEED)
    used_ids = set(c1_ids)
    used_amts = set(c1_amts)
    used_codes = set(c1_codes)

    prompts: list[dict[str, Any]] = []
    plan = [
        ("JSON-EXT", 100),
        ("JSON-EXT-PARAPHRASE", 50),
        ("KV-STRICT", 100),
        ("KV-STRICT-PARAPHRASE", 50),
        ("TOOL-CALL", 100),
    ]
    for task, count in plan:
        for idx in range(count):
            if task.startswith("JSON-EXT"):
                it = _gen_json_item(rng, idx, used_ids, c1_dates, used_amts)
            elif task.startswith("KV-STRICT"):
                it = _gen_kv_item(rng, idx, used_codes)
            else:
                it = _gen_tool_item(rng, idx)
                if it["gold"]["tool"] == "get_weather" and it["gold"]["args"]["city"] in c1_cities:
                    raise ValueError("City overlap with Cycle 01")
            if it["raw_input"] in c1_raws:
                raise ValueError(f"Raw input overlap with Cycle 01: {it['raw_input']}")
            prompts.append({
                "prompt_id": f"C2_{task}_K0_{idx:03d}",
                "task": task,
                "shot": 0,
                "item_idx": idx,
                "prompt_text": _format_user_prompt(task, it["raw_input"]),
                **it,
            })

    if len(prompts) != 400:
        raise ValueError(f"Expected 400 held-out prompts, got {len(prompts)}")

    payload = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 02 (Held-Out Mechanism Probing)",
        "seed": SEED,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_prompts": len(prompts),
        "zero_overlap_verified_against_cycle01": True,
        "system_prompts": SYS_PROMPTS,
        "prompts": prompts,
    }
    raw_bytes = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    with gzip.GzipFile(filename=str(OUT_PATH), mode="wb", mtime=0) as gz:
        gz.write(raw_bytes)

    h = hashlib.sha256()
    with OUT_PATH.open("rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    print(json.dumps({
        "out_path": str(OUT_PATH.relative_to(REPO_ROOT)),
        "total_prompts": len(prompts),
        "zero_overlap_verified": True,
        "sha256": h.hexdigest(),
    }, indent=2))


if __name__ == "__main__":
    main()
