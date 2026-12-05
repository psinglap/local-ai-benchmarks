#!/bin/zsh
# A 90-second, on-camera walkthrough of Magic's local AI stack.
# Press Enter to move to each step. bench/record.sh turns it into media/local-ai-demo.{mp4,gif}.
#
#   ./bench/demo.sh                                   # default question
#   ./bench/demo.sh "What have I learned about RAG?"  # your own question
#
# Needs Magic's models running first: from the Magic app folder, ./magic models
set -u
Q=${1:-"What have I learned about knowledge graphs?"}
DIR=${0:A:h}
B=$'\e[1m'; D=$'\e[2m'; G=$'\e[32m'; R=$'\e[31m'; N=$'\e[0m'
# DEMO_AUTO=<seconds>: move to the next step on its own after that pause (used by record.sh).
step() {
  print
  if [[ -n ${DEMO_AUTO:-} ]]; then sleep $DEMO_AUTO; else print -n "${D}── press Enter ──${N}"; read -r; fi
  clear; print "${B}$1${N}\n"
}

# Give the demo the GPU: pause Magic's background learning until the demo ends.
curl -s -m 5 -X POST 127.0.0.1:7777/api/hold -H 'Content-Type: application/json' -d '{"seconds":900}' >/dev/null
trap "curl -s -m 5 -X POST 127.0.0.1:7777/api/hold -H 'Content-Type: application/json' -d '{\"seconds\":0}' >/dev/null" EXIT

clear
print "${B}Magic: a private AI that runs entirely on this laptop${N}\n"
print "Chip     $(sysctl -n machdep.cpu.brand_string)"
print "Memory   $(( $(sysctl -n hw.memsize) / 1073741824 )) GB unified (CPU and GPU share it)"
print "GPU      $(system_profiler SPDisplaysDataType 2>/dev/null | awk -F': ' '/Total Number of Cores/{print $2 "-core, Metal"; exit}')"
print "Runtime  llama.cpp llama-server $(llama-server --version 2>&1 | awk '/^version/{print $2}')"

step "1. Private: Magic's processes talk only to this machine"
conns=$(lsof -nP -a -iTCP -sTCP:ESTABLISHED -c llama-ser -c magicd 2>/dev/null | awk 'NR>1 {print $9}')
outside=$(print -r -- "$conns" | grep -v '^$' | grep -vE '(^|->)(127\.0\.0\.1|\[::1\]):[0-9]+(->(127\.0\.0\.1|\[::1\]):[0-9]+)?$')
print "Open connections from magicd and the model servers: $(print -r -- "$conns" | grep -c .)"
print -r -- "$conns" | grep -v '^$' | sort -u | head -4 | sed 's/^/  /'
if [[ -z $outside ]]; then
  print "\n${G}All of them are to 127.0.0.1. Nothing goes to the internet.${N}"
else
  print "\n${R}Connections outside this machine:${N}"; print -r -- "$outside"
fi
curl -s -m 3 -o /dev/null https://www.google.com || print "${G}(Wi-Fi is off too.)${N}"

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
import json, os, re, shutil, sys, textwrap, time, urllib.request
w = min(shutil.get_terminal_size((100, 30)).columns, 110) - 2
t = time.perf_counter()
req = urllib.request.Request("http://127.0.0.1:7777/api/ask", json.dumps({"q": sys.argv[1]}).encode(),
                             {"Content-Type": "application/json"})
r = json.load(urllib.request.urlopen(req, timeout=600))
for para in re.sub(r"\*\*(.+?)\*\*", "\033[1m\\1\033[0m", r["answer"].strip()).split("\n\n"):
    print(textwrap.fill(para, w), "\n")
print("\033[2mFrom your memories:\033[0m")
for i, m in enumerate(r["memories"][:3], 1):
    line = f"  [{i}] {m['when']} · {m['text']}"
    print(line if len(line) <= w else line[: w - 1] + "…")
if os.environ.get("DEMO_LOG"):  # record.sh checks what was shown before publishing
    with open(os.environ["DEMO_LOG"], "w") as f:
        f.write(r["answer"] + "\n" + "\n".join(m["text"] for m in r["memories"][:3]))
print(f"\n\033[2mSearched {len(r['memories'])} memories and answered in {time.perf_counter()-t:.1f} s, fully offline\033[0m")
PY

step "4. Raw speed: the 4B model streaming tokens on this laptop"
python3 - <<'PY'
import json, shutil, sys, time, urllib.request
w = min(shutil.get_terminal_size((100, 30)).columns, 110) - 2
body = {"messages": [{"role": "user", "content": "In 80 words, why do small quantized models matter for private AI?"}],
        "max_tokens": 160, "temperature": 0.3, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}
req = urllib.request.Request("http://127.0.0.1:7801/v1/chat/completions", json.dumps(body).encode(),
                             {"Content-Type": "application/json"})
col, word = 0, ""
def flush():  # print the finished word, wrapping at word boundaries
    global col, word
    if word:
        if col and col + 1 + len(word) > w:
            sys.stdout.write("\n"); col = 0
        sys.stdout.write((" " if col else "") + word); col += len(word) + (1 if col else 0)
        sys.stdout.flush(); word = ""
t, first, tim = time.perf_counter(), None, {}
for raw in urllib.request.urlopen(req, timeout=300):
    line = raw.decode().strip()
    if not line.startswith("data:") or line.endswith("[DONE]"): continue
    c = json.loads(line[5:]); tim = c.get("timings") or tim
    d = (c.get("choices") or [{}])[0].get("delta", {}).get("content")
    if d:
        first = first or time.perf_counter() - t
        for ch in d:
            if ch.isspace():
                flush()
            else:
                word += ch
flush()
print(f"\n\n\033[2mFirst token {first:.2f} s · {tim.get('predicted_per_second', 0):.0f} tokens/s\033[0m")
PY

step "5. Benchmark: the 35B mixture-of-experts model vs the 4B model"
python3 - "$DIR" <<'PY'
import glob, json, sys
f = sorted(glob.glob(f"{sys.argv[1]}/results/*.json"))[-1]
d = json.load(open(f)); m = d["machine"]
print(f"\033[2mbench/bench.py on {m['chip']}, {m['memory_gb']} GB · median of {d['runs']} runs · {f.rsplit('/', 1)[-1][:10]}\033[0m\n")
print(f"  {'model':<22}{'params':>8}{'weights':>10}{'first token':>13}{'first token':>13}{'generation':>13}")
print(f"  {'':<22}{'':>8}{'':>10}{'short':>13}{'2k prompt':>13}{'tok/s':>13}")
for r in d["results"]:
    if r["role"] == "embed":
        continue
    name = {"brain": "35B MoE (3B active)", "fast": "4B dense"}[r["role"]]
    print(f"  {name:<22}{r['params_b']:>7.1f}B{r['weights_gb']:>8.1f} GB{r['short_ttft_s']:>12.2f}s{r['long_ttft_s']:>12.2f}s{r['short_decode_tps']:>13.1f}")
PY
print "\n${D}The 35B model has 8.7x the parameters of the 4B but generates almost as fast:"
print "only about 3B of its parameters are active for each token (mixture of experts).${N}"
print "${D}Run it live: python3 bench/bench.py${N}"

print "\n${B}Code and numbers: github.com/psinglap/local-ai-benchmarks${N}"
