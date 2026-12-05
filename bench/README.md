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

For clean numbers, nothing else should be using the GPU. Magic's background pipeline shares the same servers, and while it is busy the numbers drop by about half. The published results were taken with Magic stopped and the three servers started by hand with the same flags as `magicd`.

## Recording the demo (about 90 seconds)

1. Run `./magic models` about 10 minutes before recording, so Magic finishes any background backlog and the GPU is free.
2. Turn Wi-Fi off.
3. Open a large-font terminal and, beside it, Activity Monitor's GPU History (Window → GPU History).
4. Start a screen recording with Cmd+Shift+5, then run:

   ```sh
   ./bench/demo.sh "What have I been learning about local AI, and what should I do next?"
   ```

5. Press Enter to move between steps:

| Step | What's on screen | What to say |
|---|---|---|
| Intro | Chip, memory, GPU, runtime | "Magic runs entirely on this M5 MacBook with 32 GB." |
| 1 | No internet | "Wi-Fi is off, so nothing can reach the cloud." |
| 2 | Three models, 19 GB of weights, ports bound to 127.0.0.1 | "A 35B mixture-of-experts model, a 4B model and an embedding model, all on the GPU. Speech uses NVIDIA Parakeet." |
| 3 | A question answered from my own memories, with citations | "Local RAG: embed the question, search my knowledge graph, and the 35B model answers." |
| 4 | Tokens streaming | "That's the 4B model at about 40 tokens a second." |
| 5 | Benchmark | "The 35B model generates nearly as fast as the 4B, because only about 3B parameters are active per token." |

Step 3 answers from real personal data, so pick a question whose answer you're comfortable showing, and run it once beforehand.
