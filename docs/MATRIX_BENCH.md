# matrix_bench: one speed pass per server

`tools/matrix_bench.py` fills one MATRIX row against any OpenAI-compatible URL (core server or an old engine). Standard library only (python 3.9+), greedy, per-event SSE arrival times.

```
python3 tools/matrix_bench.py run --base-url http://127.0.0.1:PORT/v1 --model NAME --max-ctx 32768 \
    --machine "Strix" --model-label "ERNIE 5.5" --engine core --pack-info "pack/quant" --out DIR
python3 tools/matrix_bench.py report DIR/matrix_bench.json        # re-print the MATRIX rows
```

`--engine old` puts the numbers in the "Old best" column (measure an old engine once, cache it in MATRIX.md). `--max-ctx` 32768 is the routine value; the model's true max only nightly.
Family-lane ports and the DS4.1 Mac lane are refused by the tool.

## What one pass does
1. NATURAL text from a fixed local corpus (`tools/matrix_bench_corpus/`: ~275 KB public-domain prose paragraphs + ~128 KB permissively licensed Python source, see its README): whole units, seeded shuffle (same text every run), never repeated, never word salad (it kills speculative decoding) and never cyclic (it changes MoE routing). A pass key sits in unit 2. Prose = the full chain below; code = decode and prefill at `--code-bands` (default 1K,8K), reported as a separate row (`--text prose,code`). A context needing more text than the corpus holds is a cell error (`--corpus-dir` for a larger one).
2. **Chain** (default): one request per band 1K -> 8K -> (32K) -> max. Each prompt = the previous prompt + the text the server generated + new lines, so any server (also ring / recurrent state that cannot rewind) can reuse its kept session and prefills only the NEW part. TTFT gives prefill tok/s of the new tokens, the 32 streamed tokens give decode. `--no-chain` sends a separate prefill and decode request on the same prompt (needs a rewindable cache).
3. At 8K: 4 parallel requests on the cached prefix -> aggregate decode tok/s (sum of per-user rates, plus the wall rate).
4. At the max band: the question "what is the pass key" -> correct yes/no.
5. Cold 8K prefill (a unique first line defeats any prefix cache) = the clean "prefill @8K" number (`--no-cold` skips it).
6. `cache:` in the output = prefix (every band reused >= 90 % of the kept tokens) / partial / none (cache-less fallback: every band prefilled in full, slower).

Decode ms/token = median and p90 of the gaps between content events (events carrying several tokens, e.g. speculative, are divided by their token count); `ms_avg` = (last - first event) / (tokens - 1).

## Decode A/B arms (flags via the admin route, no reload)
`--arm NAME=KYOJIN_X=0,KYOJIN_Y=1` (repeatable; `base` is always arm 0), `--reps 3` (ABBA order; < 12 reps = SCAN). The server needs `KYOJIN_ADMIN_FLAGS=1` and a loopback client: run the tool on the server host. Only the decode segments re-run, on the band prompts; every other arm's flags go back to their pre-run value. The greedy text of each arm is compared with the base arm (`match_vs_base`). `--prefill-arm` also re-runs the cold 8K prefill per arm rep. `--ref OLD.json` compares greedy text with an earlier run.

## Known limits
- The 4-user branches replace the kept session of a server that cannot rewind: the band after them re-prefills unless the server keeps several sessions (`cache: partial`).
- Arm reps re-send a band prompt that the kept session already extended with 32 generated tokens: a no-rewind server prefills it again per rep (decode timing unaffected, the run is slower). Use a small `--max-ctx` for arm scans there.
- Token ids are not exposed by the OpenAI API: "greedy match" compares generated text.
- A server with one slot serves the 4 users one after the other (rising `ttft_s`, `agg_wall_tok_s` far below `agg_decode_tok_s`): the aggregate is then not a multi-user number. A user whose reply has < 2 content events is listed in `short_users` and left out of the aggregate (`note`); transport errors are in `errors`.
- A stream flushed in bursts (a proxy, or a server that buffers) is flagged `buffered`: only the span average is reported, p90 is unknown.
- Engine identity: for `--engine core` the tool reads `engine`, `engine_sha`, `engine_backend` from `GET /health` (stored in the JSON as `identity`). If any is missing every MATRIX row is INVALID (a number must say which build made it). `--engine old` needs none.
- A core row is also INVALID when `engine` is not `kyojin_core`. Every row source carries `engine=kyojin_core <sha> backend=<x>`; old-engine rows carry `engine=old <tree>` (`--engine old --engine-tree PATH`).
- Long contexts: the prose corpus (`prose.txt` + `prose_more.txt`, ~760 KB) covers ~131K tokens without repeating a paragraph. Past it the tool starts a new pass (units reshuffled, no repeated window) and writes `corpus_passes` / `corpus_chars` in the JSON. The text of a short context never depends on how long a context is asked for later.
- Speculation: the core server's final SSE chunk carries `timings.draft_n / draft_n_accepted / tau`; they are stored per decode cell (`spec`: draft_n, draft_acc, accept_rate, tau) and printed as a row "spec accepted/proposed, tau @bands". Tokens accepted by one verify step leave together, so with spec counters present a bursty stream is timed first token -> last token (`approx`, no p90) instead of being flagged. `--spec-arm` adds the arm `spec_off` (`KYOJIN_SPEC=0` through the admin flags) at the 8K band (`--arm-band` picks other bands): base vs spec_off shows the speculation gain, with `tau_mean` per arm.
- SPEC cell (default on, `--no-spec-cell` skips; `--spec-bands 1K,8K,32K`, `--spec-tokens 128`): what a chat user sees. One user message per band = corpus filler of the band size, two newlines, then the ask (prose: printing-press essay; code: LRU cache class), chat endpoint whatever `--api` says, chat template added by the server, T=0, natural end allowed. Reports tok/s + accepted/proposed + tau per kind and band (rows "SPEC cell, chat prose/code ..."). Corpus cells keep their completion-style text (draft acceptance there is ~0 by construction). Override the asks with `--spec-prompt-prose / --spec-prompt-code`.
