#!/bin/zsh
# A 90-second, on-camera walkthrough of Magic's local AI stack.
# Run it from a terminal while screen recording (Cmd+Shift+5). Press Enter to move to each step.
#
#   ./bench/demo.sh                                   # default question
#   ./bench/demo.sh "What have I learned about RAG?"  # your own question
#
# Needs Magic's models running first: from the Magic app folder, ./magic models
set -u
Q=${1:-"What have I been learning about local AI models, and what should I do next?"}
DIR=${0:A:h}
B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; R=$'\e[31m'; N=$'\e[0m'
step() { print; print -n "${D}── press Enter ──${N}"; read -r; clear; print "${B}$1${N}\n"; }

clear
print "${B}Magic: a private AI that runs entirely on this laptop${N}\n"
print "Chip     $(sysctl -n machdep.cpu.brand_string)"
print "Memory   $(( $(sysctl -n hw.memsize) / 1073741824 )) GB unified (CPU and GPU share it)"
print "GPU      $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2 "-core, Metal"; exit}')"
print "Runtime  llama.cpp llama-server $(llama-server --version 2>&1 | awk '/^version/{print $2, $3, $4}')"

step "1. Offline: no internet, so nothing can go to the cloud"
if curl -s -m 3 -o /dev/null https://www.google.com; then
  print "${R}Internet is ON.${N} Turn Wi-Fi off for the recording, then run this again."
else
  print "${G}No internet connection.${N} Everything below runs on this machine."
fi

step "2. The models Magic runs, all on the GPU, listening only on localhost"
python3 - <<'PY'
import json, urllib.request
total = 0
for port, role in ((7803, "brain"), (7801, "fast "), (7802, "embed")):
    try:
        d = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5))["data"][0]
    except Exception:
        print(f"  {role}  not running"); continue
    m = d["meta"]; gb = m["size"] / 2**30; total += gb
    print(f"  {role}  {m['n_params']/1e9:5.1f}B params  {gb:5.1f} GB  {d['id'].split('/')[-1]}")
print(f"  {'':5}  {'':13}  {total:5.1f} GB of weights in unified GPU memory")
PY
print "\n${D}Speech (separate process, when recording is on): NVIDIA Parakeet TDT 0.6B + Whisper large-v3 + Silero VAD${N}"
print "\nOpen ports:"
lsof -nP -iTCP -sTCP:LISTEN 2>/dev/null | awk '/llama-ser|magicd/ {print "  " $1, $9}' | sort -u

step "3. Ask Magic about your own memories (local RAG: embed → search → 35B model answers)"
print "Q: $Q\n"
python3 - "$Q" <<'PY'
import json, sys, time, urllib.request
t = time.perf_counter()
req = urllib.request.Request("http://127.0.0.1:7777/api/ask", json.dumps({"q": sys.argv[1]}).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
print(r["answer"].strip(), "\n")
print("\033[2mFrom your memories:\033[0m")
for i, m in enumerate(r["memories"][:3], 1):
    print(f"  [{i}] {m['when']} · {m['kind']} · {m['text'][:90]}")
print(f"\n\033[2mSearched {len(r['memories'])} memories and answered in {time.perf_counter()-t:.1f} s, fully offline\033[0m")
PY

step "4. Raw speed: the 4B model streaming tokens on this laptop"
python3 - <<'PY'
import json, sys, time, urllib.request
body = {"messages": [{"role": "user", "content": "In 80 words, why do small quantized models matter for private AI?"}],
        "max_tokens": 160, "temperature": 0.3, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:7801/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
t, first, tim = time.perf_counter(), None, {}
for raw in urllib.request.urlopen(req, timeout=300):
    line = raw.decode().strip()
    if not line.startswith("data:") or line.endswith("[DONE]"): continue
    c = json.loads(line[5:]); tim = c.get("timings") or tim
    d = (c.get("choices") or [{}])[0].get("delta", {}).get("content")
    if d:
        first = first or time.perf_counter() - t
        sys.stdout.write(d); sys.stdout.flush()
print(f"\n\n\033[2mFirst token {first:.2f} s · {tim.get('predicted_per_second', 0):.0f} tokens/s\033[0m")
PY

step "5. Benchmark: the 35B mixture-of-experts model vs the 4B model"
python3 "$DIR/bench.py" --runs 1 --only brain --only fast --max-tokens 128 --no-save | grep -vE "^$"

print "\n${B}Code and numbers: github.com/psinglap/magic-site${N}"
