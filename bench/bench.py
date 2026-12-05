#!/usr/bin/env python3
"""Benchmark Magic's local models (llama.cpp llama-server) on this machine.

Measures, per model, against the servers Magic already runs on localhost:
  - time to first token (TTFT) for a short and a long prompt
  - prompt processing speed (prefill, tokens/s)
  - generation speed (decode, tokens/s)
  - embeddings per second (embedding model)
  - model size: parameters and weight bytes held in (unified) GPU memory

Standard library only. Nothing leaves the machine: every request goes to 127.0.0.1.

    ./magic models            # start the model servers (from the Magic app folder)
    python3 bench/bench.py    # run the benchmark, write bench/results/<date>.{md,json}
"""

import argparse
import datetime as dt
import json
import platform
import statistics
import subprocess
import time
import urllib.request
from pathlib import Path

MODELS = [
    # role, port, file name (matched against the llama-server command line), what it does in Magic
    ("brain", 7803, "Qwen3.6-35B-A3B-UD-IQ4_XS.gguf", "Extraction, coaching, synthesis"),
    ("fast", 7801, "Qwen3-4B-Instruct-2507-Q4_K_M.gguf", "Chat, quick labels, fallback for brain"),
    ("embed", 7802, "Qwen3-Embedding-0.6B-Q8_0.gguf", "Search and graph links"),
]

SHORT = "In two sentences, what is a knowledge graph?"
# About 1,500 tokens of context, similar to what Magic sends when it extracts ideas from an episode.
LONG_CONTEXT = (
    "[10:02] READ 'Attention Is All You Need' on arxiv.org. Highlighted: scaled dot-product attention, "
    "multi-head attention, positional encodings.\n"
    "[10:15] ASKED an AI chat: why divide by sqrt(d_k) in attention?\n"
    "[10:31] WATCHED a lecture on KV caching and why decode is memory-bandwidth bound.\n"
    "[10:48] SEARCHED: 'mixture of experts active parameters vs total parameters'.\n"
) * 18
LONG = LONG_CONTEXT + "\nList the five most important ideas this person met, one line each."


def http_json(url, body=None, timeout=600):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def hold_background(seconds):
    """Ask Magic (if it is running) to pause background learning on the models, so they aren't
    busy with it while we measure. seconds=0 resumes it. Returns True if Magic answered."""
    try:
        http_json("http://127.0.0.1:7777/api/hold", {"seconds": seconds}, timeout=5)
        return True
    except Exception:
        return False


def healthy(port):
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def chat_run(port, prompt, max_tokens):
    """Stream one completion. Returns TTFT and llama-server's own prefill/decode timings."""
    body = {
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "stream": True,
        "chat_template_kwargs": {"enable_thinking": False},
        "cache_prompt": False,  # measure a cold prefill every run
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    ttft, timings, n_chunks = None, None, 0
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            chunk = json.loads(line[5:])
            if chunk.get("timings"):
                timings = chunk["timings"]
            delta = (chunk.get("choices") or [{}])[0].get("delta", {})
            if delta.get("content"):
                n_chunks += 1
                if ttft is None:
                    ttft = time.perf_counter() - t0
    total = time.perf_counter() - t0
    out = {"ttft_s": ttft, "total_s": total}
    if timings:
        out.update(
            prompt_tokens=timings.get("prompt_n"),
            prefill_tps=timings.get("prompt_per_second"),
            gen_tokens=timings.get("predicted_n"),
            decode_tps=timings.get("predicted_per_second"),
        )
    else:  # older servers: estimate from streamed chunks (about one token each)
        out.update(gen_tokens=n_chunks, decode_tps=n_chunks / max(total - (ttft or 0), 1e-9))
    return out


def embed_run(port, n=64):
    texts = [f"Moment {i}: read about attention, KV caches and quantization on a laptop." for i in range(n)]
    t0 = time.perf_counter()
    http_json(f"http://127.0.0.1:{port}/v1/embeddings", {"input": texts})
    dt_s = time.perf_counter() - t0
    return {"texts": n, "seconds": dt_s, "embeds_per_s": n / dt_s}


def model_meta(port):
    """Parameter count and weight size as llama-server reports them. Weights are memory-mapped onto
    the GPU, so process RSS under-counts them; this is the real footprint before the KV cache."""
    try:
        m = http_json(f"http://127.0.0.1:{port}/v1/models", timeout=10)["data"][0]["meta"]
        return {"params_b": m["n_params"] / 1e9, "weights_gb": m["size"] / 2**30, "n_ctx": m.get("n_ctx")}
    except Exception:
        return {}


def sysctl(key):
    try:
        return subprocess.run(["sysctl", "-n", key], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def machine():
    mem = sysctl("hw.memsize")
    gpu = ""
    try:
        sp = subprocess.run(["system_profiler", "SPDisplaysDataType"], capture_output=True, text=True).stdout
        cores = [l.split(":")[1].strip() for l in sp.splitlines() if "Total Number of Cores" in l]
        gpu = f"{cores[0]}-core GPU" if cores else ""
    except Exception:
        pass
    llama = ""
    try:
        v = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
        llama = next((l for l in (v.stdout + v.stderr).splitlines() if l.startswith("version")), "")
    except Exception:
        pass
    return {
        "chip": sysctl("machdep.cpu.brand_string") or platform.processor(),
        "memory_gb": round(int(mem) / 2**30) if mem else None,
        "gpu": gpu,
        "os": f"{platform.system()} {platform.mac_ver()[0] or platform.release()}",
        "llama_cpp": llama,
    }


def med(runs, key):
    vals = [r[key] for r in runs if r.get(key) is not None]
    return statistics.median(vals) if vals else None


def fmt(v, nd=1):
    return "–" if v is None else f"{v:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=3, help="runs per prompt (median is reported)")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--only", choices=[m[0] for m in MODELS], action="append")
    ap.add_argument("--no-save", action="store_true", help="print only; don't write bench/results")
    args = ap.parse_args()

    if hold_background(900):
        print("Paused Magic's background learning while benchmarking.")
        time.sleep(1)  # a background request in flight is cancelled within about a second
    try:
        run(args)
    finally:
        hold_background(0)


def run(args):
    info = machine()
    print(f"Machine: {info['chip']}, {info['memory_gb']} GB, {info['gpu']}, {info['os']}")
    print(f"Runtime: llama.cpp llama-server {info['llama_cpp']}\n")

    results = []
    for role, port, file, purpose in MODELS:
        if args.only and role not in args.only:
            continue
        if not healthy(port):
            print(f"{role:6} port {port}: not running, skipped (start it with ./magic models)")
            continue
        row = {"role": role, "model": file, "purpose": purpose}
        if role == "embed":
            embed_run(port, 8)  # warm-up
            runs = [embed_run(port) for _ in range(args.runs)]
            row["embeds_per_s"] = med(runs, "embeds_per_s")
            print(f"{role:6} {row['embeds_per_s']:.0f} embeddings/s")
        else:
            chat_run(port, "Say hi.", 8)  # warm-up: load weights into memory
            for name, prompt in (("short", SHORT), ("long", LONG)):
                runs = [chat_run(port, prompt, args.max_tokens) for _ in range(args.runs)]
                for k in ("ttft_s", "prefill_tps", "decode_tps", "prompt_tokens"):
                    row[f"{name}_{k}"] = med(runs, k)
                print(
                    f"{role:6} {name:5} prompt {fmt(row[f'{name}_prompt_tokens'], 0):>5} tok | "
                    f"TTFT {fmt(row[f'{name}_ttft_s'], 2)} s | prefill {fmt(row[f'{name}_prefill_tps'], 0)} tok/s | "
                    f"decode {fmt(row[f'{name}_decode_tps'])} tok/s"
                )
        row.update(model_meta(port))
        results.append(row)

    if not results:
        print("\nNo model servers are running. From the Magic folder run: ./magic models")
        return

    total_mem = sum(r.get("weights_gb") or 0 for r in results)
    md = [
        f"Measured {dt.date.today()} on {info['chip']}, {info['memory_gb']} GB unified memory, {info['gpu']}, "
        f"{info['os']}, llama.cpp `llama-server` ({info['llama_cpp']}). Median of {args.runs} runs, "
        f"temperature 0, cold prompt cache, all layers on the GPU (Metal).",
        "",
        "| Model | Params | Weights | Role in Magic | TTFT, short prompt | TTFT, ~2k-token prompt | Prefill tok/s | Decode tok/s |",
        "|---|---:|---:|---|---:|---:|---:|---:|",
    ]
    for r in results:
        if r["role"] == "embed":
            md.append(f"| `{r['model']}` | {fmt(r.get('params_b'))}B | {fmt(r.get('weights_gb'))} GB | {r['purpose']} | | | {fmt(r['embeds_per_s'], 0)} embeddings/s | |")
        else:
            md.append(
                f"| `{r['model']}` | {fmt(r.get('params_b'))}B | {fmt(r.get('weights_gb'))} GB | {r['purpose']} | "
                f"{fmt(r['short_ttft_s'], 2)} s | {fmt(r['long_ttft_s'], 2)} s | {fmt(r['long_prefill_tps'], 0)} | {fmt(r['short_decode_tps'])} |"
            )
    md.append(f"\nAll models together: {total_mem:.1f} GB of weights in memory, plus KV cache for each context window.")

    print("\n" + "\n".join(md))
    if args.no_save:
        return
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    stamp = dt.date.today().isoformat()
    (out / f"{stamp}.json").write_text(json.dumps({"machine": info, "runs": args.runs, "results": results}, indent=2))
    (out / f"{stamp}.md").write_text("\n".join(md) + "\n")
    print(f"\nSaved bench/results/{stamp}.md and .json")


if __name__ == "__main__":
    main()
