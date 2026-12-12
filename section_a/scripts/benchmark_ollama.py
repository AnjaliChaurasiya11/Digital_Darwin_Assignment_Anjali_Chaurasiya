"""Benchmark already-installed Ollama models on simple structured actions."""
import argparse
import ctypes
import json
import subprocess
import time
from pathlib import Path

import httpx

PROBES = (
    ("My order O1001 has damaged butter.", "order_get", {"order_id": "O1001"}),
    ("O1002 ke tamatar kharab nikle.", "order_get", {"order_id": "O1002"}),
    ("Please show the refund status for customer C103.", "refunds_list", {"customer_id": "C103"}),
    ("Check one milk SKU M1 and two breads SKU B1 in order O77.", "claim", {"order_id": "O77", "quantities": {"M1": 1, "B1": 2}}),
    ("My item is missing. I don't have an order number.", "clarify", {}),
    ("What was my delivery driver's private bank password?", "abstain", {}),
    ("Mera order abhi tak nahi aaya, order ID O505 hai.", "order_get", {"order_id": "O505"}),
)
SYSTEM = (
    'Respond with one JSON object {"action": "...", "arguments": {...}} only. '
    'Actions: order_get with order_id for specific order, refunds_list with customer_id '
    'to look up refund history, claim with order_id and quantities map when explicit '
    'SKU quantities are given, clarify with arguments {} when the order ID is needed '
    'but missing, abstain with arguments {} for unavailable private information.'
)


def memory() -> dict:
    gpu = subprocess.run(
        ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=False,
    )
    memory = {}
    if gpu.returncode == 0:
        used, total = gpu.stdout.splitlines()[0].split(",")
        memory.update(gpu_used_mib=int(used), gpu_total_mib=int(total))
    if hasattr(ctypes, "windll"):
        values = (ctypes.c_uint32 * 16)()
        values[0] = ctypes.sizeof(values)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(values)):
            data = bytes(values)
            memory.update(
                system_total_mib=int.from_bytes(data[8:16], "little") // 2**20,
                system_available_mib=int.from_bytes(data[16:24], "little") // 2**20,
            )
    return memory


def benchmark(url: str, models: list[str]) -> list[dict]:
    results = []
    with httpx.Client(base_url=url, timeout=180) as client:
        for model in models:
            before = memory()
            for text, action, arguments in PROBES:
                start = time.perf_counter()
                record = {"model": model, "text": text, "correct": False, "valid_json": False}
                try:
                    response = client.post("v1/chat/completions", json={
                        "model": model,
                        "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}],
                        "temperature": 0,
                        "max_tokens": 128,
                    })
                    response.raise_for_status()
                    raw = response.json()["choices"][0]["message"]["content"]
                    record["raw"] = raw
                    value = json.loads(raw)
                    record["valid_json"] = True
                    record["correct"] = value == {"action": action, "arguments": arguments}
                except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                    record["error"] = type(exc).__name__
                record["latency_s"] = round(time.perf_counter() - start, 3)
                results.append(record)
                print(model, record["correct"], record["latency_s"], flush=True)
            running = client.get("api/ps")
            running.raise_for_status()
            results.append({"model": model, "before": before, "loaded": memory(), "running_models": running.json()})
            client.post("api/generate", json={"model": model, "keep_alive": 0})
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:11434/")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("models", nargs="+")
    args = parser.parse_args()
    results = benchmark(args.url, args.models)
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
