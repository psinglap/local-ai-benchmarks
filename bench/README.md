# Benchmark and demo

Both scripts talk only to Magic's model servers on `127.0.0.1`. Start them first from the Magic app folder:

```sh
./magic models      # brain :7803, fast :7801, embed :7802, portal :7777
```

## Benchmark

```sh
python3 bench/bench.py                 # all models, median of 3 runs, writes results/<date>.md and .json
python3 bench/bench.py --only fast     # one model
python3 bench/bench.py --no-save       # print only
```

It reports time to first token for a short prompt and a ~2k-token prompt, prefill and generation speed (from llama-server's own timings), embeddings per second, and each model's parameter count and weight size. Standard library only.

Magic's background learning shares the same model servers. While it is busy, it roughly halves the speed you'd measure. So both scripts first call Magic's `POST /api/hold` endpoint, which pauses background work and cancels any request already running. They release the hold when they finish. If Magic isn't running, nothing needs pausing.

## Demo video

[`media/local-ai-demo.mp4`](../media/local-ai-demo.mp4) is rendered from [`demo.tape`](demo.tape) with [VHS](https://github.com/charmbracelet/vhs), which runs the demo in a virtual terminal and records it. Timings in the video are real.

```sh
brew install vhs
./magic models          # from the Magic app folder; wait about a minute for the models
vhs bench/demo.tape     # from magic-site; writes media/local-ai-demo.mp4 and .gif
```

To present it live, run `./bench/demo.sh "your question"` and press Enter between steps:

| Step | What's on screen | What to say |
|---|---|---|
| Intro | Chip, memory, GPU, runtime | "Magic runs entirely on this M5 MacBook with 32 GB." |
| 1 | Every connection Magic's processes have is to 127.0.0.1 | "Nothing goes to the internet." |
| 2 | Three models, 19 GB of weights, ports bound to 127.0.0.1 | "A 35B mixture-of-experts model, a 4B model and an embedding model, all on the GPU. Speech uses NVIDIA Parakeet." |
| 3 | A question answered from my own memories, with citations | "Local RAG: embed the question, search my knowledge graph, and the 35B model answers." |
| 4 | Tokens streaming | "That's the 4B model at about 40 tokens a second." |
| 5 | Benchmark | "The 35B model generates nearly as fast as the 4B, because only about 3B parameters are active per token." |

Step 3 answers from real personal data, so choose a question whose answer you're comfortable showing.
