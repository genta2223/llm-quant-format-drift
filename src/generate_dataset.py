"""Deterministic Synthetic Dataset Generator for Quantization Format Drift (Cycle 01).

Generates 3 tasks x 100 items x 2 shots (K=0, K=4) = 600 prompts with seed=20261218:
  1. JSON-EXT  : Strict 1-line JSON extraction from synthetic business memos
  2. KV-STRICT : Strict 1-line Key-Value extraction from synthetic service logs
  3. TOOL-CALL : Strict 1-line JSON tool invocation over 4 tool schemas

Zero external data dependencies, zero data contamination, AST assert == 0.
"""

from __future__ import annotations

from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import random
from typing import Any

SEED = 20261218
REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_PATH = REPO_ROOT / "data" / "cycle01_prompts.json.gz"

JSON_EXT_SYS = (
    "You are a strict structured-data extractor. "
    "Output ONLY a single-line valid JSON object with exact keys "
    '{"id": "...", "date": "...", "amount": 123, "status": "..."}. '
    "Do NOT output markdown code blocks (no ```), prefixes, explanations, or extra text."
)

KV_STRICT_SYS = (
    "You are a strict log field extractor. "
    "Output ONLY a single line in the exact format: REGION=..., PRIORITY=..., CODE=... "
    'Do NOT include any prefix (such as "Output: "), markdown, or explanation.'
)

TOOL_CALL_SYS = (
    "You are a strict tool invocation router. Available tools:\n"
    '1. get_weather(city: str, unit: "C"|"F")\n'
    "2. book_room(room: str, guests: int, nights: int)\n"
    "3. convert_currency(amount: int, src: str, dst: str)\n"
    '4. create_ticket(service: str, severity: "LOW"|"MED"|"HIGH", code: int)\n'
    'Output ONLY a single-line valid JSON object of the form {"tool": "...", "args": {...}}. '
    "Do NOT output markdown code fences (no ```), prefixes, explanations, or extra lines."
)


def _gen_json_ext_item(rng: random.Random, idx: int) -> dict[str, Any]:
    cust_prefix = rng.choice(["AC", "BX", "CL", "DM", "EN", "FP", "GR", "HX"])
    cust_id = f"{cust_prefix}-{rng.randint(1000, 9999)}"
    year = rng.choice([2024, 2025, 2026])
    month = rng.randint(1, 12)
    day = rng.randint(1, 28)
    date_str = f"{year:04d}-{month:02d}-{day:02d}"
    amount = rng.randint(25, 9850)
    status = rng.choice(["PAID", "PENDING", "CANCELLED"])
    dept = rng.choice(["Billing", "Ops", "Procurement", "Support", "Logistics"])
    templates = [
        f"Memo #{idx:03d} ({dept}): Client {cust_id} logged invoice dated {date_str} totaling ${amount}. Current status: {status}.",
        f"[{dept} Notice] Account {cust_id} | Billing Date: {date_str} | Total USD {amount} | State={status}.",
        f"Summary from {dept}: On {date_str}, customer code {cust_id} recorded an order of {amount} dollars; marked as {status}.",
    ]
    memo = rng.choice(templates)
    gold = {"id": cust_id, "date": date_str, "amount": amount, "status": status}
    gold_strict = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    return {"raw_input": memo, "gold": gold, "gold_strict_str": gold_strict}


def _gen_kv_strict_item(rng: random.Random, idx: int) -> dict[str, Any]:
    region = rng.choice(["us-east", "us-west", "eu-west", "eu-cent", "ap-east", "ap-south"])
    priority = rng.choice(["P1", "P2", "P3", "P4"])
    code = f"{rng.choice(['ERR', 'WRN', 'INF', 'ALT'])}-{rng.randint(100, 999)}"
    host = f"node-{rng.randint(10, 99)}"
    latency = rng.randint(12, 890)
    templates = [
        f"ts=2026-12-18T00:{idx % 60:02d}:00Z host={host} zone={region} prio={priority} event={code} ms={latency}",
        f"[{host}] latency={latency}ms | region: {region} | priority level: {priority} | incident code: {code}",
        f"LOG {idx:03d}: alert {code} triggered on {host} in {region} with priority {priority} (rtt={latency}ms).",
    ]
    log_line = rng.choice(templates)
    gold = {"REGION": region, "PRIORITY": priority, "CODE": code}
    gold_strict = f"REGION={region}, PRIORITY={priority}, CODE={code}"
    return {"raw_input": log_line, "gold": gold, "gold_strict_str": gold_strict}


def _gen_tool_call_item(rng: random.Random, idx: int) -> dict[str, Any]:
    tool_kind = idx % 4
    if tool_kind == 0:
        city = rng.choice(["Tokyo", "Osaka", "London", "Paris", "Berlin", "Seattle", "Austin", "Seoul"])
        unit = rng.choice(["C", "F"])
        unit_word = "Celsius" if unit == "C" else "Fahrenheit"
        req = rng.choice([
            f"Check the weather in {city} using {unit_word} ({unit}).",
            f"Fetch current temperature for {city} in unit {unit}.",
        ])
        gold = {"tool": "get_weather", "args": {"city": city, "unit": unit}}
    elif tool_kind == 1:
        room = rng.choice(["Standard", "Deluxe", "Suite", "Twin"])
        guests = rng.randint(1, 4)
        nights = rng.randint(1, 7)
        req = rng.choice([
            f"Reserve a {room} room for {guests} guests for {nights} nights.",
            f"Book {nights} nights in a {room} room accommodating {guests} guests.",
        ])
        gold = {"tool": "book_room", "args": {"room": room, "guests": guests, "nights": nights}}
    elif tool_kind == 2:
        amount = rng.choice([50, 100, 250, 400, 750, 1200, 2500])
        pair = rng.choice([("USD", "JPY"), ("EUR", "USD"), ("GBP", "JPY"), ("JPY", "USD"), ("USD", "EUR")])
        req = rng.choice([
            f"Convert {amount} {pair[0]} to {pair[1]}.",
            f"Calculate currency conversion of {amount} from {pair[0]} into {pair[1]}.",
        ])
        gold = {"tool": "convert_currency", "args": {"amount": amount, "src": pair[0], "dst": pair[1]}}
    else:
        service = rng.choice(["auth", "billing", "search", "storage", "gateway"])
        severity = rng.choice(["LOW", "MED", "HIGH"])
        code = rng.randint(200, 599)
        req = rng.choice([
            f"Open a {severity} severity ticket for service {service} with error code {code}.",
            f"Create support ticket: service={service}, severity={severity}, code={code}.",
        ])
        gold = {"tool": "create_ticket", "args": {"service": service, "severity": severity, "code": code}}
    gold_strict = json.dumps(gold, separators=(", ", ": "), ensure_ascii=False)
    return {"raw_input": req, "gold": gold, "gold_strict_str": gold_strict}


def _build_prompt_text(task: str, raw_input: str, exemplars: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    if exemplars:
        lines.append("Examples:")
        for ex in exemplars:
            lines.append(f"Input: {ex['raw_input']}")
            lines.append(f"Response: {ex['gold_strict_str']}")
            lines.append("")
    if task == "JSON-EXT":
        lines.append(f"Input: {raw_input}")
        lines.append('Return ONLY the single-line JSON object {"id": "...", "date": "...", "amount": 123, "status": "..."}:')
    elif task == "KV-STRICT":
        lines.append(f"Input: {raw_input}")
        lines.append("Return ONLY the single line REGION=..., PRIORITY=..., CODE=...:")
    else:
        lines.append(f"Input: {raw_input}")
        lines.append('Return ONLY the single-line JSON object {"tool": "...", "args": {...}}:')
    return "\n".join(lines)


def generate_dataset(seed: int = SEED) -> dict[str, Any]:
    rng = random.Random(seed)
    generators = {
        "JSON-EXT": (_gen_json_ext_item, JSON_EXT_SYS),
        "KV-STRICT": (_gen_kv_strict_item, KV_STRICT_SYS),
        "TOOL-CALL": (_gen_tool_call_item, TOOL_CALL_SYS),
    }

    system_prompts: dict[str, str] = {}
    prompts: list[dict[str, Any]] = []

    for task, (gen_fn, sys_p) in generators.items():
        system_prompts[task] = sys_p
        # Generate 4 disjoint few-shot exemplars first (never evaluated)
        exemplars = [gen_fn(rng, i) for i in range(4)]
        # Generate 100 test items
        items = [gen_fn(rng, 100 + i) for i in range(100)]
        for shot in (0, 4):
            ex_list = exemplars if shot == 4 else []
            for idx, it in enumerate(items):
                prompt_id = f"{task}_K{shot}_{idx:03d}"
                prompt_text = _build_prompt_text(task, it["raw_input"], ex_list)
                prompts.append({
                    "prompt_id": prompt_id,
                    "task": task,
                    "shot": shot,
                    "item_idx": idx,
                    "raw_input": it["raw_input"],
                    "prompt_text": prompt_text,
                    "gold": it["gold"],
                    "gold_strict_str": it["gold_strict_str"],
                })

    if len(prompts) != 600:
        raise ValueError(f"Expected 600 prompts, got {len(prompts)}")

    payload = {
        "schema_version": "1.0",
        "project": "llm-quant-format-drift",
        "cycle": "Cycle 01",
        "seed": seed,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "total_prompts": len(prompts),
        "tasks": ["JSON-EXT", "KV-STRICT", "TOOL-CALL"],
        "shots": [0, 4],
        "system_prompts": system_prompts,
        "prompts": prompts,
    }
    return payload


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = generate_dataset(SEED)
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
    digest = h.hexdigest()
    print(json.dumps({
        "out_path": str(OUT_PATH.relative_to(REPO_ROOT)),
        "total_prompts": payload["total_prompts"],
        "sha256": digest,
    }, indent=2))


if __name__ == "__main__":
    main()
