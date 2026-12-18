# DeepSeek-V4.1-Flash-1017 on 2× DGX Spark (GB10) — EXL3 2.75 bpw, 1M context

A ready-to-run setup for **[DeepSeek-V4.1-Flash-1017](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)** on
**two DGX Spark / GB10** nodes with tensor parallelism 2: our EXL3 quantization
([HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark),
**KLD 0.0201** against the native 1017 on sudoingX's KLD panel), a complete vLLM serving image, 1M context, image
input, tool calling and DSpark speculative decoding. Every number below was measured on this exact setup.

Since 15.12. the same setup (same flags; image v38, since 16.12. v39) also serves **DeepSeek-V4.1-Flash-1214**
([HeNryous/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark),
KLD 0.0159 on the same panel); see "DeepSeek-V4.1-Flash-1214 (15.12.)" below. Unless a section says otherwise, the
numbers are for 1017.

## Hardware

- 2× GB10 (DGX Spark class), 128 GB unified memory each
- the two nodes connected through their ConnectX-7 port (RoCE); head = rank 0, worker = rank 1
- ~420 GB free disk on **each** node (the model reads its Engram tables from local NVMe)

## Quick start

```bash
# 1) The serving image (linux/arm64, CUDA 13, ~25 GB unpacked) — on both nodes:
docker pull ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v24

# 2) Model + the two Engram shards into ONE folder (~402 GB). On the head node, then copy to the worker:
git clone https://github.com/HeNryous/deepseek-v41-1017-dgx-spark && cd deepseek-v41-1017-dgx-spark
bash scripts/download_model.sh ~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark <worker-host>

# 3) The launcher comes from the sudoingX recipe (v1.1):
git clone https://github.com/sudoingX/dgx-spark-deepseek-v41 ~/dgx-spark-deepseek-v41
git -C ~/dgx-spark-deepseek-v41 checkout cc59c36

# 4) Once per image, on both nodes: build the plugin's JIT kernels (TensorFold experts, exl3_mrow, RDMA ring, mHC boundary,
#    router, routed-expert decode, L2 prefetch) BEFORE the first start (building them next to the loaded weights can run
#    the node out of memory and leave a stale lock that blocks every later start). serve/serve_example.sh runs the same
#    before each start; once built, it only loads them. EXL3_SMOE_FLAGS must match the launcher's: like the source hash,
#    it is part of the module name.
mkdir -p ~/.cache/dsv41-serve && docker run --rm --gpus all -v $HOME/.cache/dsv41-serve:/root/.cache \
  -e TORCH_EXTENSIONS_DIR=/root/.cache/torch_extensions -e MAX_JOBS=4 -e EXL3_SMOE_FLAGS=-DSMOE_RUNFLAGS=1 \
  --entrypoint python3 ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v24 \
  -c 'from vllm_exl3_moe import tf_experts as t, mrow, rdma, mhc, router, smoe, l2pf; t._ext(); mrow.ext(); rdma.ext(); mhc.ext(); router.ext(); smoe.ext(); l2pf.ext()'

# 5) Start on the head node (network devices default to the DGX Spark names; see the script):
HEAD=<head-host> WORKER=<worker-host> bash serve/serve_example.sh
```

**About the Engram shards:** DeepSeek-V4.1 reads two n-gram tables (~95 GiB each) as-is (FP8, not re-quantized) from the base checkpoint.
They are not re-uploaded here; the script takes them straight from `deepseek-ai/DeepSeek-V4.1-Flash-1017`. Without the
script it is just two commands into the same folder:

```bash
hf download HeNryous/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark --local-dir ~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark
hf download deepseek-ai/DeepSeek-V4.1-Flash-1017 model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1017-EXL3-2.75bpw-DGX-Spark
```

> ⚠️ Take them from the **1017** repo. The older `deepseek-ai/DeepSeek-V4.1-Flash` has files with the same names and the
> same sizes but different content.

**Image and release.** The steps above use image `:v24`, the last image of the measurements in "Expected results".
The newest image is `:v39` (what we run since 16.12.; see "What is in the image" and the dated sections); to use it,
replace the tag in steps 1 and 4 and set `IMAGE`. `serve/serve_example.sh` reads `IMAGE`, `MODEL_DIR` and `SERVED`
from the environment: `MODEL_DIR` (the model folder) and `SERVED` (the served model name) select 1017 or 1214. For
1214 we use `:v39`, the 1214 folder with the two **1214** Engram shards and
`SERVED=DeepSeek-V4.1-Flash-1214-EXL3-Spark-TP2`; download and numbers are in "DeepSeek-V4.1-Flash-1214 (15.12.)".

The server is ready after ~6 minutes (OpenAI-compatible API on port 8000):

```bash
curl http://localhost:8000/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "model": "DeepSeek-V4.1-Flash-1017-EXL3-Spark-TP2", "temperature": 1.0, "top_p": 1.0,
  "messages": [{"role": "user", "content": "Write a binary search in Python."}]}'
```

Sampling as recommended by DeepSeek (temperature 1.0, top_p 1.0). Thinking is on by default. The deepseek_v41 reasoning
parser reads the mode only from `chat_template_kwargs`: `{"thinking": false}` or `{"reasoning_effort": "none" | "low" |
"high" | "xhigh" | "max"}`; a top-level `reasoning_effort` does not reach the parser.

## Expected results

Measured on 2× GB10, TP2, GPU clock locked on both nodes (2000 MHz unless noted), no other clients on the server.

**Quality** (sudoingX KLD panel against the native 1017 run through DeepSeek's reference code)

| | KLD ↓ | top-1 ↑ |
|---|---|---|
| this quant (routed experts 2.75 bpw per expert, dense 5 bpw, head 6 bpw) | **0.0201** | **95.96 %** |
| same with dense/head K4 (0xSero's dense layout) | 0.0225 | — |
| 0xSero 1017 EXL3 2.7 bpw (as reported, same panel, 95 % CI 0.0268–0.0343) | 0.0304 | 94.95 % |

Same pipeline as 0xSero's quant; the gap is budget (more bits in the target model, smaller drafter) and calibration
(sudoingX's V4.1-written texts vs native 1017 replies), see the model card.

**Decode and prefill** with Elevatormusic's TensorFold test scripts (`tests/v41_suite.py` speed group and
`tests/v41_bench.py` from [their repo](https://github.com/Elevatormusic/DeepSeek-V4.1-Flash-1017-EXL3-TensorFold-2x-DGX-Spark),
unchanged), image v5 with the switches `serve/serve_example.sh` had on 20.10. Each cell is the median of three suite
runs or two bench runs (20.10.). The TensorFold numbers are their own from thread 386125; their clock is not recorded
and their logs show ~2.4 GHz:

| tok/s, median | v5, 2000 MHz | v5, 2400 MHz | v12, 2400 MHz ⁵ | TensorFold, ~2.4 GHz | vs TensorFold |
|---|---|---|---|---|---|
| prose, 1 stream (suite) | 54.6 | 56.6 | 56.0 | 56.8 | −0.4 % (v5) / −1.4 % (v12) at 2400 MHz |
| code, 1 stream (suite) | 91.5 | 88.9 | 91.1 | 92.2 | −0.8 % at 2000 / −1.2 % (v12) at 2400 MHz ¹ |
| prose, aggregate 2 / 3 / 4 streams (bench) | 71.9 / 85.3 / 94.4 | – ² | 71.5 / 85.1 / 95.3 | – / 82 / 94 | +3.7 / +1.4 % (v12, 2400 MHz) |
| code, aggregate 2 / 3 / 4 streams (bench) | 112.6 / 136.1 / 155.9 | – ² | 117.0 / 135.4 / 154.0 | – / 124 / 140 | +9.2 / +10.0 % (v12, 2400 MHz) |
| prose / code, 1 stream (bench) | 49.4 / 84.8 | – ² | 51.5 / 86.1 | – | |
| prefill, cold 8K / 32K | 2,203 ³ / 2,270 ⁴ | | 2,470 ³ / – | 2,166 / 2,179 | +1.7 % at 2000 / +14 % at 2400 MHz / – |
| decode with thinking on, prose / code (suite) | 52.8 / 78.8 | 54.6 / 59.2 | 52.2 / 64.6 | | |

¹ Single-stream code at T = 1 moves by up to ±10 % between runs (the three 2400 MHz runs: 88.4 / 88.9 / 94.4).
² At 2400 MHz the repeated bench runs heated the GPUs to 76 °C, and our thermal guard (80 °C GPU / 90 °C board sensor)
capped first one node, then both, to 2000 MHz mid-run; those runs are not a 2400 MHz measurement. One earlier single
run at 2400 MHz, before the guard engaged, gave prose 83.8 / 98.0 and code 134.4 / 161.6 tok/s at 3 / 4 streams.
³ Only the first suite run is cold; the later runs read the 8K prompt from the prefix cache. An earlier cold run the
same morning gave 2,326.
⁴ The suite's 32K run starts with its 8K prompt and hits the prefix cache; 2,270 tok/s is our cold measurement of 19.10.
(image v4i, fresh `cache_salt` per request).
⁵ 21.10. at night, image v12 (= v5 + KV patches, same decode path): before each run both GPUs cooled to ≤ 56 °C, the
clock logged every 5 s; all five runs stayed at ≥ 2,366 MHz without the thermal guard, so this is a clean 2400 MHz
measurement (three suite / two bench runs). Single-stream code at T = 1 again moved by ±5 % between runs.

The scripts sample at T = 1, so single-stream numbers move by several percent between runs. Our production image of
19.10. (v4i + 0040–0046, not published) reached 87.7 (prose) and 143.7 (code) tok/s at 4 streams with the same scripts
at 2000 MHz (single runs). Contexts above 320K: see "From v22 to v24" below (1M in use since 22.10.).

Image v12 (21.10.) = v5 + patches 0051–0061, of which only the KV page layout (0057 + 0060) is switched on. Each of
them was A/B-tested against the image before it (cost per decode round within ±0.5 %), so the decode rows above stand
for v12 as well. Since the night of 21.10. we run image v22 = v12 + patches 0064, 0066, 0067, 0071, 0072, 0073 and
0074, with the switches listed in "From v12 to v22" below. Since the evening of 22.10. we run image v24 = v22 +
0075–0081 at max-model-len 1,048,576 with the KV offload across both nodes (see "From v22 to v24"). v6–v11, v13–v21
and v23 were internal builds and are not published. The images after v24 are described in their dated sections:
v29 = v24 + 0084, 0085b, 0074b, v30 = v29 + 0091 and 0090, v32 = v30 + the exllamav3 1.6.4 wheel (all 25.10.),
v35 = v32 + 0095 + 0096 (15.11.), v36 = v35 + 0097 (16.11.), v37 = v36 + 0098 (28.11.), v38 = v37 + 0099 (02.12.)
and v39 = v38 + 0100, which we run since 16.12. Published: v29, v30, v32, v38 and v39; the tags between them were
internal or test builds.

**Long context, fairness and memory** (image v4i unless noted; the later changes are mainly in decode-time paths, the
other rows were not re-measured)

| | |
|---|---|
| time to first token, cold 18.5K-token prompt | 8.4 s (~2,200 tok/s) |
| time to first token, cold 314K-token prompt | 152 s (2,066 tok/s); 3 of 3 needles found (10/50/90 % depth, T=0) |
| foreground stream next to 1 / 2 long background prefills | ~29 / ~23 tok/s, first token ≤ 3.8 s; image v22: 58.5 / 59.1 tok/s, first token 1.3–2.4 s (see "Foreground next to background prefills") |
| KV pool (3.75 GiB per rank), image v12 with 0057 + 0060 | 1,531,258 tokens = 4.67 full 320K requests at once (v5: 989,460) |
| lowest free memory over these runs (incl. the 314K prefill) | ~3.1 GiB head, ~4.2 GiB worker (watchdog stops at 1.5) |

**KV cache capacity** (image v12, patches 0057–0061; 3.75 GiB KV pool per rank, A/B in one window per step, 2000 MHz)

| | v5 | + 0057 paired pages | **+ 0060 three pages (in use)** | 0057 + 0059 NVFP4 records | 0060 + 0061 NVFP4 compressed only |
|---|---|---|---|---|---|
| KV pool, max-model-len 320K (tokens) | 989,460 | 1,346,928 | **1,531,258** | 2,013,868 | 1,837,489 |
| bytes per token, charged for a max-length request | 4,069 | 2,989 | 2,630 | 1,999 | 2,191 |
| bytes per token, live (250K-token prompt, `kv_cache_usage_perc`) | 3,267 | 2,187 | 1,827 | 1,574 | 1,522 |
| cost per verify round, geometric mean | – | −0.3 % | −0.5 % | −0.9 % | −0.7 % (tok/s −2.8 %) |
| KV-KLD against FP8 records, KL / top-1 ¹ | – | format unchanged | format unchanged | 0.028 / 95.0 % | 0.0146 / 96.6 % |
| adopted | | yes (v8) | **yes (v12)** | no (KLD) | no (KLD, tok/s) |

Charged per token (v5): 1,800 B data (1,462.5 B fp8_ds_mla records of the four KV-source layers + 337.5 B FP8 indexer
keys), 1,440 B allocator padding and 829 B sliding-window admission reserve. vLLM packs all KV groups into one block pool
whose stride is the widest group's page sum (138,240 B per 128 tokens for the ratio-2 group); the ratio-1 group paid that
stride for 46,080 B of data. 0057 pairs its pages, 0060 takes three, which is exactly the stride: no padding left. 0057
and 0060: T=0 texts identical 8/8, needles at 250K 6/6, corruption test (8K–100K, 4 each) 0 hits.

¹ Teacher-forced prompt logprobs over 44K positions (top-5). Two identical requests with FP8 records already differ by
KL ~0.008 / top-1 ~97.5 % from position 128 on (bit-identical before), so that is the floor of this measurement.

**What each step brought** (decode tok/s, each A/B in one window, 2000 MHz, T = 1 unless noted, prose / JSON / code
prompts at 1, 3 and 4 streams). Rows 1–2 against the same image without the new switches (v4i behaviour), row 3
against row 2, rows 4–6 against rows 2 + 3. v5 runs rows 2–6.

| | 1 stream | prose 3 / 4 streams | JSON 3 / 4 | code 3 / 4 | geometric mean |
|---|---|---|---|---|---|
| 1. 0045 + 0046 | +1.6 % | – | – | – | +1.0 % |
| 2. 0045 + 0046 + 0040 (variant B) + 0042 | +1…+2 % | +9.4 / +6.4 % | +3.6 / +2.4 % | −0.6 / +1.2 % | +4.0 % |
| 3. recipe switches `VLLM_MOE_GATE_FIRST`, `VLLM_EXL3_MOE_SMOE_SHARED` | T=0: prose −1.5, code +4.6, JSON +9.5 % ¹ | – | – | – | +2.6 % |
| 4. 0042b ring kernel from 9 rows | T=0: prose −0.2, code −2.1 % ¹ | +1.6 / +6.6 % | +5.1 / +3.4 % | +5.0 / +7.7 % | +2.35 % |
| 5. 0042b ring from 9 rows + 0047 (same window as row 4) | T=0: prose +5.1, code −1.9 % ¹ | −0.3 / +9.3 % | +3.4 / +3.3 % | +3.7 / +5.0 % | +2.01 % |
| 6. 0048 + 0050 | 0048 alone: +0.2…+0.8 % | +0.0 / +4.6 % | +1.3 / −0.1 % | +1.7 / +3.9 % | +1.86 % |

¹ These switches change the rounding order, so T = 0 produces a different text; our reading is that these cells
measure the other text, not a change in speed. "–": not recorded for that run. Corruption test (30K and 100K
contexts): 0 hits after steps 2 and 3 and for the v5 configuration as a whole.

**From v12 to v22** (21.10., 2000 MHz unless noted). In steps 1–4 each candidate ran from a fresh start against a
stored reference run of the setup before it (also a fresh start, the same day): 11 decode cells of 256 tokens (prose /
code / JSON at 1 stream with T = 0 and T = 1 and at 4 streams with T = 1, prose and code at 1 stream after a 64K-token
prefix with T = 0); "sustained" is kit_bench set b with 4 streams for 90 s, measured against the previous setup running
in the same window. We gate on the cost per decode round and on sustained throughput: two reference runs gave sustained
118.1 / 117.8 tok/s but 4-stream concurrent 113.4 / 118.5, and tok/s at T = 1 moves with the accepted drafts. Steps 5
and 6 were switched live through the depth file, steps 7 and 8 measured with a fairness bench (both below).

| step (adopted) | cost per round, geometric mean | tok/s, geometric mean | other |
|---|---|---|---|
| 1. 0051 (`VLLM_DSV41_INDEXER_DEFER=1`) + the RDMA ring over both PCIe functions of the ConnectX port (`EXL3_RDMA_DEVICES=rocep1s0f0,roceP2p1s0f0`) | −1.20 % | +1.31 % | 4 streams: prose −4.2 %, JSON −3.2 % per round; T=0 identical; shares of the two not separated |
| 2. k = 5 also at 3–4 streams (0040 `[[1,4,5]]`, up to 24 verify rows) | +1.23 % | +1.27 % | tokens per round +2.37 %; 4 streams: JSON +5.2 %, code +2.6 %, prose +0.7 % tok/s; 1 stream unchanged; T=0 identical |
| 3. 0064 (`VLLM_EXL3_MOE_SPLIT_MAX_TOKENS=63`) + `EXL3_CPU_PIN=5-9,15-19` (image v16) | −0.62 / −0.24 % (two runs) | −2.6 / −3.1 % ¹ | sustained 118 → 129 tok/s (+9 %); corruption test 0 hits; shares of the two not separated |
| 4. 0066 `VLLM_DSV41_MARKOV_FUSED=1` + 0067 `VLLM_DSV41_VOR_FUSED=1` (image v18) | −0.66 % | −0.78 % ² | T=0 identical |
| 5. 0071 `VLLM_DSV41_BG_DEPTH=0` (image v19) | – | – | foreground next to background requests +29…+56 % (below) |
| 6. 0072 `VLLM_DSV41_BG_PAUSE_PRIO=10` (image v20) | – | – | foreground next to background requests another +25…+56 % (below) |
| 7. 0031 cadence `VLLM_PREFILL_EVERY_N_STEPS=100000` (was 24) + 0073 `VLLM_DSV41_FG_WAIT_THROTTLE=1` (image v21) | – | – | foreground next to one / two 60K-token background prefills 31.3 / 22.5 → 57.4 / 56.5 tok/s, first token next to two 3.7–3.8 → 1.3–2.4 s; shares of the two not separated (below) |
| 8. 0074 `VLLM_DSV41_BG_LPT_SOLO=1` (image v22) | – | – | first token next to one background prefill 2.1–4.0 → 1.4 s; a 60K-token background prefill alone 92 → 112 s (below) |

0066's `VLLM_DSV41_MARKOV_TRIM=1` measured −0.42 % per round alone against step 3 (tok/s −0.42 % ²), but +0.04 % on
top of step 4; T=0 identical in both; not adopted. Steps 1 and 2 need no new image (0051 is in v12). Not adopted on
21.10.: 0062, 0063, 0065, 0066's trimmed Markov loop and drafter L2 prefetch, a re-measured depth cost table,
all-reduces up to 3 MB on the RDMA ring, the ring's flag-write mode and a higher X925 clock (see "Tried").

¹ Steps with 33–63 rows (short prompts, last prompt chunks) now round as exl3_smoe does: 7 of 8 T=0 texts identical to
before, two runs of the new setup identical to each other. The JSON cell at T=0 wrote another text (tokens per round
−16.7 % at −2.6 % ms per round); that is the tok/s mean.
² The tok/s loss is in the 64K-context cells (step 4: code at 64K −18.5 % at −3.3 % ms per round). At 64K, T=0 texts
are not reproducible (see "How we A/B"), so these cells compare two different texts.

**Foreground next to background requests (0071, 0072)**: one foreground request (`priority` 0, 384 tokens, T = 0)
next to one or two background streams (`priority` 10, long outputs, T = 0), the switches set live through the depth
file, arms interleaved, two runs per cell. First run on the v19 setup at 2190 MHz (0071: cap off / `bg=0` / `bg=1`,
percentages against cap off), second run on v20 (`bg=0` again, then with 0072's `bgpause=10`, percentages against that
`bg=0`):

| foreground tok/s | cap off | `bg=0` | `bg=1` | `bg=0`, 2nd run | `bg=0` + 0072 |
|---|---|---|---|---|---|
| prose + 1 background stream | 31.3 | 42.5 (+36 %) | 38.0 (+21 %) | 42.9 | 53.9 (+26 %) |
| prose + 2 background streams | 22.2 | 34.7 (+56 %) | 30.3 (+36 %) | 34.4 | 53.8 (+56 %) |
| code + 1 background stream | 50.9 | 65.7 (+29 %) | 61.3 (+20 %) | 66.4 | 83.3 (+25 %) |
| code + 2 background streams | 40.2 | 57.6 (+43 %) | 51.3 (+28 %) | 57.5 | 83.2 (+45 %) |

First token 0.22–0.31 s in every arm (0.23–0.29 s with 0072). Capped at `bg=0`, a background stream gets one token per
round, at more rounds per second (one background stream: 15.7 → 22.2); with 0072 it pauses while the foreground request
decodes (0–0.1 rounds with output per second) and keeps its KV blocks and drafts. No errors in either run. Both patches
need clients that send `priority` (our proxy: interactive 0, subagents 5, memory service 10) and do nothing without it.

**Foreground next to background prefills (0031 cadence, 0073, 0074)**, `tests/fair_bench.py`: one foreground stream
(600 tokens, T = 1) next to 0 / 1 / 2 background streams with 60K-token uncached prompts and 400 output tokens
(`priority` 10), three foreground runs per cell; 0071 (`bg=0`) and 0072 on in every row:

| foreground tok/s (first token next to background) | alone | + 1 background | + 2 background |
|---|---|---|---|
| background prefill every 24th step (0031 as before), v20 | 55.9 | 31.3 (3.4–4.9 s) | 22.5 (3.7–3.8 s) |
| every 96th step, v20 | 56.0 | 45.8 (2.9–4.8 s) | 40.1 (2.5–3.7 s) |
| v21: `VLLM_PREFILL_EVERY_N_STEPS=100000` + 0073 | 57.9 | 57.4 (2.1–4.0 s) | 56.5 (1.3–2.4 s) |
| v22: + 0074 | 57.2 | 58.5 (1.4 s) | 59.1 (1.3–2.4 s) |

With the cadence at 100000, background prefill runs only while no foreground request runs; 0073 keeps it out of the
step that admits a waiting foreground request, 0074 keeps its chunks at the long-prefill threshold (1,024 tokens here)
when it runs alone. The price of 0074: a 60K-token background prompt alone prefills in 112 s instead of 92 s (v21).
Corruption test on v22 (30K/100K, 2 each, with and without thinking): 0 hits. Between the v20 rows and the v21 row both
nodes were rebooted: after ~20 restarts that day the head node had only ~1.9 GiB free after a start instead of
~2.7 GiB, and 3.4 GiB after the reboot, so the 100000 row is not from the same boot as the 24 / 96 rows.

**Against TensorFold's Zig build** (kit_bench set b, the same client in every column). Ours: image v16 (= step 3 above),
2200 MHz, no other clients on the engine. [TensorFold](https://github.com/bertholomus/TensorFold) at `629c524a` with
[Mia-AiLab's 1017 EXL3 EAQ 2.9 bpw quant](https://huggingface.co/Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw),
built with the [MiaAI-Lab recipe](https://github.com/MiaAI-Lab/DeepSeek-v4.1-Flash-1017-2x-DGX-Sparks) and run on the
same two nodes the night before (2190 MHz, 512K context). Last column: bertholomus's published TP2 numbers for the Zig
build v0.6.0 (Mia's quant of the non-1017 model; we do not know the clock).

| tok/s | this setup (v16) | Zig + Mia 1017, our nodes | Zig v0.6.0, published |
|---|---|---|---|
| code / prose / structured, 1 stream | 99.8 / 55.5 / 139.4 | 97.0 / 59.6 / 145.5 | 103.1 / 64.1 / 143.2 |
| aggregate 2 / 4 streams ¹ | 77.7 / 119.7 | 87.4 / 125.7 | 83.1 / 118.9 |
| 4 streams, sustained 90 s | 129.6 | 136.8 | 142.0 |
| prefill 8K / 32K / 128K | 2,183 / 2,207 / 2,192 | 901 / 1,631 / 1,211 ² | 2,433 / 2,495 / 2,354 |
| decode after a 128K prompt ³ | 118.8 | 27.5 | 100.1 |

¹ kit_bench divides the tokens of all streams by the time of the slowest one; at 2 streams that is the prose stream
(ours per stream: code 66.2, prose 39.6 tok/s).
² kit_bench's prefill uses fresh random words, so the Engram rows are read cold; the head node held only 2–3 GiB of page
cache during the Zig run. Probably NVMe-bound; not re-measured.
³ The continuation of a 128K random-word prompt without EOS. The number depends on whether the continuation falls into
repetition (Zig accepted 4 of 168 drafts in that run), so it is not an engine number, ours neither.

A run on v20 under the same conditions gave the same numbers within noise: code / prose / structured 99.5 / 55.3 /
138.9, aggregate 2 / 4 streams 77.7 / 122.3, sustained 129.1, prefill 8K / 32K / 128K 2,165 / 2,164 / 2,149 (decode
after a 128K prompt 73.7, see ³). kit_bench sends no `priority`, so 0071–0074 do not act there.

**From v22 to v24** (22.10.). Each step ran from a fresh start against a fresh start of the setup before it, on
adjacent starts in the same window. spark2's thermal guard caps its GPU at 2000 MHz under sustained prefill; in the
last two windows it ran capped from the start, so both sides of every A/B had the same clock (the cap alone cost
3.05 % decode, v22 against v22). Correctness of anything that touches prefill or the KV cache was checked with needle
prompts: three codes in the context, the first answer token has p ~ 1, so the first-token KL between two fresh
computes of the same prompt is 0.0009–0.0037, and a wrong KV shows up at once.

| step (adopted) | what | result |
|---|---|---|
| 1. 0077 (`VLLM_DSV41_OFFLOAD_MULTINODE=1`) | KV offload across two nodes: one copy per chunk on rank 0, copied to rank 1 over gloo before each load (both ranks' CPU tiers were byte-identical after the same stores) | 3 × 75K-token prefixes from the file tier after a restart in 1.3–2.1 s instead of 33.8 s, codes right, first-token KL 0.0003–0.0035; two background requests with JSON schema next to it fine; decode +0.27 % against v22 measured right after; corruption test 0 hits |
| 2. 0081 (`VLLM_DSV41_OFFLOAD_LOAD_FRACTION=0.45`, `VLLM_DSV41_OFFLOAD_IO_CPUS=0-4,10-13`) | per-request load cap from the CPU tier size (a prefix larger than the CPU tier used to hang forever), file-tier I/O threads on the A725 cores | a 252K-token prefix (the 256 MiB CPU tier holds ~148K tokens): 66,432 tokens from the file tier, the rest computed, 84.3 s instead of 111.2 s, codes right |
| 3. 0075 (`VLLM_DSV41_REPLAY_SKIP=1`) | no decoder replay on intermediate prefill chunks | prefill of a 478K-token prompt +4.9 / +5.9 % (two windows), 949K tokens +6.5 %; first-token KL 0.0017 (noise 0.0015); 26K-token prompts unchanged |
| 4. 0076 (B1–B4: indexer buffer factor 4, `VLLM_DSV41_DROP_MTP_BUFFER=1`, `VLLM_EXL3_TF_PROMPT_TRANSIENT=1`, `VLLM_EXL3_TF_PROMPT_ALIAS=1`) | head-node buffers that were never read or held for the whole run | +813 MiB free under a 478K-token needle; decode +0.03 %; T=0 identical |
| 5. max-model-len 1,048,576 (with 4) | 1M context | needle at 948,733 tokens 3/3 in 454.7 s (2,087 tok/s), cached re-ask 2.5 s; lowest free memory 2,250 / 3,390 MiB (without step 4 the serve was killed by our watchdog at 1,333 MiB) |
| 6. 0078 lookahead (`VLLM_DSV41_ENGRAM_LOOKAHEAD=4096`) | the next chunk's Engram rows read ahead by a second reader on the A725 cores | prefill +9.4 % (131K tokens, new text) / +8.3 % (32K, repeated text), 478K needle +1.3 %, decode −0.04 %, T=0 identical |
| all of it (image v24) against v24 without switches | | decode −0.49 % (geometric mean, worst cell −2.7 %), T=0 8/8 identical, first-token KL 0.0016 |

Tried on top of it, not adopted: 0078's reader pool on the A725 cores (+9.9 % prefill, but every decode round
0.6–1.1 % slower), the pool on all 20 cores (prefill +2.7 %), 0079 (−0.32 %, inside the noise) and 0080 (the startup
reservation lowers the floor instead of flattening it: 1,970 instead of 2,250 MiB under the 949K needle). A repeat of
the reference at the end of that window moved decode by −0.58 % and prefill by +0.86 %: that is the noise of these
comparisons. Prefill and decode were weighted equally; 0078's lookahead alone came out +2.5 % overall (prefill +9.0 %,
decode −0.04 %).

**KV offload across two nodes, what went wrong first.** With vLLM's OffloadingConnector and a file-system tier,
each node has its own CPU tier (a shared-memory file), and the scheduler, which runs on the head node only, reads and
writes the file tier through its own node's copy. vLLM allows the one-copy layout only for single-node TP, so with
two nodes every rank kept a per-rank slot, both ranks used slot 0 (device index 0 on each node), the files held rank
0's pages plus zeros, and after a load from disk rank 1 read whatever its CPU slot held last. On 22.10. that ran in
production for nine hours (garbage text, NaN logits, finally an illegal memory access on rank 1) before we caught it;
our first reload test had passed because rank 1's CPU tier was still zero after the restart and the model's summary
of the 57K-token document stayed plausible. A second, independent failure: a prefix that needs more chunks than the
CPU tier holds evicts its own promoted chunks and waits forever. 0077 and 0081 fix both. The CPU tier's
shared-memory files also stay in /dev/shm after every stop; `serve_prod`-style scripts should remove unused ones
before a start (ours does).


## What is in the image

The serving image of the [sudoingX recipe](https://github.com/sudoingX/dgx-spark-deepseek-v41) v1.1 (vLLM pin
`6e517b15` + patches 0001–0021 + the `vllm_exl3_moe` plugin with TensorFold prompt kernels) plus:

| patch | what it does | effect |
|---|---|---|
| 0022 | from the recipe's `patches/experimental/`, unchanged: DSpark verify rows through the plugin's Triton sparse attention (`VLLM_DSV41_TRITON_VERIFY=1`) | off; not measured here |
| 0030 | 1017 reference parity: wo_a FP8 activation quant-dequant; tool rounds kept together in the encoder | matches the 1017 reference |
| 0031 + 0031c | priority-aware prefill throttling: requests with `priority` ≥ `VLLM_PREFILL_THROTTLE_MIN_PRIO` (request field `priority` or header `X-Vllm-Priority`, default 0) count as background; while a foreground request runs, their prefills run only every `VLLM_PREFILL_EVERY_N_STEPS`-th step, capped at `--long-prefill-token-threshold` | foreground stream next to one / two 60K background prefills ~29 / ~23 tok/s, first token ≤ 3.8 s (stock vLLM in an earlier config: ~5 / ~2.6 tok/s); background prefills take longer. We ran every 24th step until 21.10., since then 100000 (background prefill only while no foreground request runs; with 0073 + 0074: 58.5 / 59.1 tok/s, first token 1.3–2.4 s) |
| 0032 | the 0030 quant-dequant as one Triton kernel instead of 9 eager kernels, bit-exact (`VLLM_DSV41_WOA_QDQ_TRITON=0` = old path) | faster; not measured on its own |
| 0033 | RoPE cache only up to max-model-len + 2048; indexer prefill buffer factor 8 instead of 40 (no change to the math) | ~0.5 GiB less per rank at model load |
| 0034 | backport of vLLM #59894: layer 20 (last KV source) writes its KV for all rows, then runs as the first replay layer on the replay rows only (`VLLM_DSV41_REPLAY_TRIM_CUT=0` = old path) | with 0035/0036: 18.5K TTFT 9.04 → 8.42 s, 314K prefill 171 → 152 s; cold-prefill A/B 5/5 identical texts, corruption test 0 hits |
| 0035 | dense prompt path without three copies (group-major fp8 quant output fed straight to the GEMM), bit-exact (40/40) | part of the above |
| 0036 | backport of vLLM #54951 + #61647: indexer prefill rows split over both TP ranks from `VLLM_INDEXER_TP_SHARD_MIN_ROWS` rows on (we use 2048) | part of the above, grows with context |
| 0040 | configuration only ([patches/0040](patches/0040-dsv41-dynamic-sd-config.md)): vLLM's dynamic speculation `num_speculative_tokens_per_batch_size`; until 21.10. `[[1,2,5],[3,4,4]]` (DSpark k = 5 at 1–2 streams, k = 4 at 3–4 streams, at most 20 verify rows), since then `[[1,4,5]]` (k = 5 at 1–4 streams, at most 24 rows) | see steps 2 and 4–5 above; `[[1,4,5]]`: step 2 of "From v12 to v22" |
| 0041 | joint DSpark depth choice for all requests of a step (`confb:` / `confr:` policy strings, `cal=1`, `ctx=`), live via the depth file | off by default; did not beat the stock rule `conf` (see "Tried") |
| 0042 / 0042b | `exl3_mrow` for 17–32 verify rows (`VLLM_EXL3_MROW_MAX_ROWS=32`) instead of exllamav3's GEMM. 0042b, which is in the image, rewrites the 17–32-row kernel (`EXL3_MROW32_VARIANT`, default `ring`); `EXL3_MROW32_MIN_ROWS=9` sends 9–16 rows to it as well | dense time per round at 18 / 24 rows: 20.7 / 21.0 ms before, 18.4 / 19.6 with 0042, 13.2 / 13.7 with 0042b (micro-benchmark); ring from 9 rows: step 4 |
| 0043 | prompt-lookup drafts layered on DSpark (Triton suffix match; replaces drafts only where its measured acceptance beats the confidence head), `lookup=` | off by default; +0.6…+4.4 % on copy-heavy prompts at T=1, −1…−3 % elsewhere |
| 0045 | the decode round's TP all-gathers (DSpark Markov pairs, Engram rows, logits) over the plugin's RDMA ring instead of NCCL (`EXL3_RDMA_AG=1`, `EXL3_RDMA_AG_MAX_KB=3072`); a pure copy, bit-exact | step 1 (with 0046) |
| 0046 | a row limit of its own for the LM head on `exl3_mrow` (`VLLM_EXL3_HEAD_MROW=1 EXL3_HEAD_MROW_MAX_ROWS=8`): 1 stream on mrow, from 2 streams on exllamav3 as before | head pass at 1 / 6 rows 1,113 / 1,160 → 994 / 1,052 µs (micro-benchmark) |
| 0047 | adaptive verify window with two regimes: for steps with ≤ `VLLM_DSV41_AK_MAX_REQS` requests the scheduler sets k from the requests' accepted drafts (EMA + `VLLM_DSV41_AK_MARGIN`); requests whose EMA reaches `VLLM_DSV41_AK_HI` keep the full window (`VLLM_DSV41_ADAPTIVE_K=1`) | step 5: prose at 1 and 4 streams up, code and JSON at 3–4 streams 1–3 % below step 4 |
| 0048 | mHC sublayer boundary (post + input collapse + RMSNorm) in one launch, bit-identical to the two TileLang kernels (`VLLM_DSV41_MHC_FUSED_POST=2`) | 6.4 → 3.6 µs per boundary in the decode graph; T=0 texts identical (8/8); step 6 |
| 0049 | router GEMV prefetch depth and x staging as build flags (`EXL3_ROUTER_FLAGS`) | no faster build found; we run the default (= as before) |
| 0050 | mHC overlap path up to 24 rows (`VLLM_DSV41_MHC_OVERLAP_MAX_TOKENS=24`), so 4-stream windows (20 rows) take it too | step 6 (4-stream cells) |
| 0051 | the indexer's `weights_proj` GEMV (hidden → 32 heads, 56–61 µs on GB10) no longer makes the main stream wait right after the fused QKV GEMM: the join moves to the first read, and with short contexts, where every candidate is selected and the weights are never read, the GEMV is skipped (`VLLM_DSV41_INDEXER_DEFER=1`); bit-identical | **in use** since 21.10., measured together with the RDMA ring over both PCIe functions (cost per round −1.20 %, step 1 of "From v12 to v22"); on top of 0054 alone it measured +0.2 % (within noise) |
| 0053 | KV cache backed by the GB10 display reservation (1,792 MiB per node, DRM dumb buffer + `cuMemHostRegister`) with pinned ordinary memory behind it (`VLLM_DSV41_DISPLAY_KV_MIB`) | off: KV pool +47 %, but ~1 GB less free memory under load and +1.5 % per round (see "Tried") |
| 0054 | token embedding (631 MiB per rank) and the DSpark Markov cache (505 MiB) in the display reservation, copied bit-exact (`VLLM_DSV41_DISPLAY_TENSORS=1`) | off: decode −1.7 % (geometric mean), 64K code −6.7 % |
| 0055 | draft mode per request from the 0047 regime: requests that plan the full window draft probabilistically, the others greedy with a one-hot draft distribution, so their verification stays exact (`VLLM_DSV41_HYBRID_DRAFT=1`) | off: +0.75 % at T=1 (code at 1 stream +5.0 %), but prose at 1 stream −1.6 % |
| 0056 | CRC-32 sidecar for every block of vLLM's file-system KV offload tier, checked after each load; a bad block is deleted and recomputed (`VLLM_DSV41_KV_CRC=1`) | **in use again** since 22.10. with image v24, together with 0058, 0077 and 0081. Off 02:08–21:40 that day: with TP across two nodes vLLM's tiering spec kept rank 1's pages on a node nothing reads them back from, so a load from disk gave rank 1 stale blocks (garbage text, NaN logits, an illegal memory access); 0077 fixes that. The CRC cannot see such a case, the bytes on disk are fine; it guards the files themselves. |
| 0057 | paired KV pages: the ratio-1 compressed-KV group takes 128-token blocks made of two 64-state kernel pages and stops paying the ratio-2 group's block stride (`VLLM_DSV41_KV_PAIR=1`; `VLLM_DSV41_KV_SWA_FILL=1` fills the sliding-window groups up to the stride) | KV pool 989,460 → 1,346,928 tokens (+36 %), live 3,267 → 2,187 B per token, cost per round −0.3 %, T=0 identical 8/8, corruption test 0 hits |
| 0058 | vLLM's OffloadingConnector next to `expandable_segments:True` (`VLLM_DSV41_OFFLOAD_EXPANDABLE_OK=1`) | needed for 0056; in use with it |
| 0059 | NVFP4 KV records on GB10: FlashInfer's 384 B SM120 record (e2m1 with an e4m3 scale per 16, RoPE in BF16) for the window and the compressed KV, written with FlashInfer's own quantize-append; SWA indices padded to 512 for DSpark's 192-wide non-causal verify (`VLLM_DSV41_KV_NVFP4=1`) | off: KV pool +49.5 %, but KV-KLD 0.028 / top-1 95.0 % against FP8 records (see "KV cache capacity") |
| 0060 | three 64-state kernel pages per manager block for the ratio-1 KV group: 3 × 46,080 B = the ratio-2 block stride, no padding left (`VLLM_DSV41_KV_PAIR=3`, on top of 0057) | **in use:** KV pool 1,346,928 → 1,531,258 tokens (+13.7 %), live 2,187 → 1,827 B per token, cost per round −0.5 %, T=0 identical 8/8, corruption test 0 hits |
| 0061 | FP8 sliding window + NVFP4 compressed KV (as vLLM's SM100 format does): two FlashInfer calls with `return_lse`, merged in Triton (base-2 LSE, sink in the merge) (`VLLM_DSV41_KV_NVFP4=2`) | off: KV pool 1,837,489 with 0060, but KV-KLD 0.0146 / top-1 96.6 % and tok/s −2.8 % (fewer drafts accepted) |
| 0062 | the DSpark verify step's sampling phase on the live rows only: the LM head (where it runs on exl3_mrow), the logits all-gather and the rejection sampler skip the rows past each request's depth, same tokens by construction (`VLLM_DSV41_EXACT_VERIFY=1`; `count` only logs the dead rows per round) | off, not in the image: expected 0.03–0.25 % per round, not measured; a forward of exact width does not fit this stack (see "Tried") |
| 0063 | the dense L2 prefetch also for 17–32-row verify windows (`EXL3_L2PF_MAX_ROWS=32`) | off, not in the image: tok/s −2.2 %, at 4 streams JSON −6.2 % and code −3.0 % |
| 0064 | the routed experts of 33–63-row calls (mixed steps under load, short prompts, last prompt chunks) as exl3_smoe row chunks of ≤ 42 rows, instead of exllamav3's prefill tiers with a host read of the expert counts per layer (`VLLM_EXL3_MOE_SPLIT_MAX_TOKENS=63`) | **in use** (with `EXL3_CPU_PIN`): sustained 118 → 129 tok/s (+9 %), cost per round −0.24 %, corruption test 0 hits; 33–63-row steps round as exl3_smoe does (deterministic) |
| 0065 | mixed prefill + decode steps of up to 32 tokens (40 with the coop limit raised) as breakable PIECEWISE CUDA graphs next to the FULL decode graphs (`cudagraph_mode` FULL_AND_PIECEWISE, `VLLM_DSV41_PW_SIZES`, `VLLM_DSV41_PW_TWINS`, `VLLM_DSV41_PW_MAX_ROWS`) | off, not in the image: sustained +0.0 % after 0064, first token of short arrivals −30 ms, 446 MiB less free on the head node |
| 0066 | DSpark drafter: each greedy Markov step in three kernels and one all-gather instead of ~13 kernels, same drafts (`VLLM_DSV41_MARKOV_FUSED=1`); the Markov loop only as deep as the next step verifies (`VLLM_DSV41_MARKOV_TRIM=1`); L2 prefetch of the drafter's dense weights (`VLLM_DSV41_DRAFT_L2PF=next`) | `MARKOV_FUSED` **in use** (with 0067: cost per round −0.66 %, T=0 identical); `MARKOV_TRIM` −0.42 % alone but +0.04 % on top of `MARKOV_FUSED`, off; `DRAFT_L2PF` −0.01 %, off |
| 0067 | the eager phase between the drafter graph and the target graph: the decode SWA metadata of all 15 sliding-window groups in one launch instead of 45, the `replay_start` upload only when it changes (`VLLM_DSV41_VOR_FUSED=1`); same bits | **in use**, measured together with 0066's `MARKOV_FUSED` |
| 0071 | background verify-depth cap: while a foreground request decodes in the step, requests with `priority` ≥ `VLLM_DSV41_BG_MIN_PRIO` (default 10) verify at most `VLLM_DSV41_BG_DEPTH` drafts, switchable live through the depth file (`bg=`, `bgprio=`); outputs unchanged | **in use** (`VLLM_DSV41_BG_DEPTH=0`): foreground decode next to one / two background streams +29…+56 %, first token unchanged |
| 0072 | background decode pause: while a request with `priority` < `VLLM_DSV41_BG_PAUSE_PRIO` runs, the scheduler skips decoding requests at or above it; they keep their KV blocks and drafts and continue once no foreground request runs; prefill chunks stay with 0031; live through the depth file (`bgpause=`); outputs unchanged | **in use** (`VLLM_DSV41_BG_PAUSE_PRIO=10`): foreground decode next to one / two background streams +25…+56 % on top of 0071 `bg=0` (prose 34.4 → 53.8, code 57.5 → 83.2 tok/s next to two), first token unchanged |
| 0073 | the 0031 prefill throttle also holds while a foreground request (`priority` below `VLLM_PREFILL_THROTTLE_MIN_PRIO`) waits, so the step that admits it carries no background chunk (`VLLM_DSV41_FG_WAIT_THROTTLE=1`) | **in use**, measured together with the 0031 cadence 100000: foreground next to two 60K-token background prefills 22.5 → 56.5 tok/s, first token 3.7–3.8 → 1.3–2.4 s (shares not separated) |
| 0074 | background prefill chunks keep `--long-prefill-token-threshold` also when they are the only eligible request (vLLM drops it then); a foreground request alone still gets the whole budget (`VLLM_DSV41_BG_LPT_SOLO=1`) | **in use**: first token next to one background prefill 2.1–4.0 → 1.4 s; a 60K-token background prompt alone prefills in 112 instead of 92 s |
| 0075 | no decoder replay on intermediate prefill chunks: layers 20–39 ran again on each prefilling request's last 128 rows in every step, read by nothing unless the chunk is the last one (`VLLM_DSV41_REPLAY_SKIP=1`) | **in use** (v24): prefill of a 478K-token prompt +4.9 / +5.9 %, 949K tokens +6.5 %; first-token KL against the same image without it 0.0017 (two fresh computes: 0.0015); 26K-token prompts unchanged |
| 0076 | head-node memory: no MTP residual buffer for DSpark (`VLLM_DSV41_DROP_MTP_BUFFER=1`), TensorFold prompt scratch per call and aliased (`VLLM_EXL3_TF_PROMPT_TRANSIENT=1`, `VLLM_EXL3_TF_PROMPT_ALIAS=1`), memory probe (`VLLM_DSV41_MEMPROBE`), plus `VLLM_INDEXER_PREFILL_BUFFER_FACTOR=4` | **in use** (v24): +813 MiB free under a 478K-token needle, decode +0.03 %, T=0 identical; this makes 1M fit |
| 0077 | KV offload with TP across two nodes: one copy per chunk (every offloaded layer is one latent head, identical on both ranks: the two CPU tiers were byte-identical after the same stores), rank 0 stores, before each load the chunks go from rank 0's CPU tier to rank 1's over a gloo group (`VLLM_DSV41_OFFLOAD_MULTINODE=1`) | **in use** (v24): 75K-token prefixes from the file tier after a restart in 1.3–2.1 s instead of 33.8 s, first-token KL 0.0003–0.0035 against a fresh compute, decode +0.27 % |
| 0078 | Engram reads in prefill: lookahead reader for the next chunk's rows (`VLLM_DSV41_ENGRAM_LOOKAHEAD=4096`), reader pool CPUs (`VLLM_DSV41_ENGRAM_POOL_CPUS`) | lookahead **in use** (v24): prefill +9.4 % (131K tokens of new text), +8.3 % (32K repeated), decode −0.04 %; the pool on the A725 cores slows every decode round by 0.6–1.1 %: off |
| 0079 | decode fixed costs: global top-k indices reused across layers with the same inputs, no zero output for the shared expert (`VLLM_DSV41_GTOPK_REUSE=1`, `VLLM_EXL3_MOE_SHARED_ZEROS=1`) | off: decode −0.32 % (noise ±0.6 %), the estimated 0.35–0.6 % not measurable |
| 0080 | reserve the late memory peaks at startup (dummy prefill at full context, mixed step, vision encoder; `VLLM_DSV41_PREALLOC=1`) | off: the floor does not become flat; lowest free memory under a 949K-token needle 1,970 instead of 2,250 MiB |
| 0081 | KV offload: per-request load cap from the CPU tier size (a prefix needing more chunks than the CPU tier holds evicted its own promoted chunks and waited forever) and the file tier's I/O threads off the decode cores (`VLLM_DSV41_OFFLOAD_LOAD_FRACTION=0.45`, `VLLM_DSV41_OFFLOAD_IO_CPUS=0-4,10-13`) | **in use** (v24): with a 256 MiB CPU tier (~148K tokens) at most 66,432 tokens per request come from the file tier; a 252K-token prefix: 84.3 s instead of 111.2 s, no hang |
| 0082 | DSpark round trace for measurements: per verify round and request the window, the chosen depth, the confidence head's values, the drafts, the target's argmax and p_T of each draft, the kept tokens and the round's GPU time; written by rank 0 behind a CUDA event (pinned buffers + writer thread), only while `<prefix>.on` exists (`VLLM_DSV41_SPEC_TRACE=<prefix>`) | off, not in the image; the measurement tool of "Prose decode" below; outputs are the same with it on |
| 0083 | long-run depth rule: d = argmax (1 + S_d) − λ · ms(d) with λ = the stream's own rate (EMA of tokens kept / table ms), instead of each round's own rate (`VLLM_DSV41_DEPTH_LAMBDA=<alpha>`, depth-file token `lam=`) | off, not in the image: live code −0.4 / −0.5 %, JSON +0.2 / +0.4 % (two runs each, same texts; run-to-run ±0.7 %), simulated over all prose rounds ±0.5 % |
| 0084 | a prefix larger than the 0081 cap comes back from the KV offload in rounds of up to 66,432 tokens (`VLLM_DSV41_OFFLOAD_ROUNDS=1`); admission control: at most two requests with offload work in flight (`VLLM_DSV41_OFFLOAD_MAX_LOADS`, `VLLM_DSV41_OFFLOAD_ADMIT_WAIT_S`) | **in use** since v29: a 944K-token prefix after a restart in 11.2 s instead of 440 s, KL to a cold compute 0.00001; three 300K reloads at once in 5.3–7.0 s (see "Long prefixes come back from the KV offload in rounds") |
| 0085b | the allocator's unused cache goes back to the system once the engine has been idle for 5 s after long prefills (`VLLM_DSV41_RELEASE_FILE`, `VLLM_DSV41_RELEASE_TOKENS`) | **in use** since v29 (131072): free memory at idle 5.7 vs 3.9 GiB on the head node, corruption test 0 (same section) |
| 0074b | background prefill chunks grow while no foreground request is present (`VLLM_DSV41_BG_IDLE_FILE`, a file with the tokens per step) | **in use** since v29 (2048): a lone 300K-token background prefill 225 → 147 s; an interactive request that arrives meanwhile gets its first token after 1.6–2.1 s instead of 0.7 s (same section) |
| 0090 | three pieces of the sudoingX recipe v2.0 engine (`EXL3_L2PF_ORDER`, `VLLM_SM12X_BMM_STREAMS`, `VLLM_DSPARK_MAIN_PROJ_ROWPAR`) | in v30, off: nothing at 1 stream, −2.5 % at 4 streams (see "Upstream fixes and recipe v2.0 pieces") |
| 0091 | upstream vLLM fixes backported onto 6e517b15: #59096, #59880, #61174, #63165 + #61000, #59504 | in v30, no switch: T=0 text identical to v29, no speed change (same section) |
| 0095 | tool-call parser: `<｜DSML｜ tool_calls>` is a second start of a tool block (backport of vLLM #62517) | in v35, no switch: the opener no longer leaks into `content` (see "Parser fix, faster chat rendering, …") |
| 0096 | chat rendering without quadratic work in tool loops, and a bounded segment token cache in the API server (`VLLM_DSV41_SEGMENT_CACHE_MB`, default 64, 0 = off) | in v35, on by default: prompt and token ids identical to v32; preparing the next step of a 500-turn agent loop (269K tokens) 567 → 20 ms, measured offline (same section) |
| 0097 | near-tie acceptance of DSpark drafts: a draft token with p ≥ k · max p is accepted without the exact test (`VLLM_DSV41_NEAR_TIE_K`, or per request with `VLLM_DSV41_NEAR_TIE_REQ=1` and `vllm_xargs {"near_tie_k": k}`); not exact at T > 0 | in v36, off by default. k 0.7: +25–29 % decode on thinking text and code, but repetition loops in long agent sessions (17 of 32 replays, exact 3 of 56); in use for background requests only from 03.12. to 17.12., **off for all requests since 17.12.** (same section) |
| 0098 | KV offload: when a request's chunks exceed the CPU tier, the chunks that fit are stored and the rest is offered again (backport of vLLM #66719; `VLLM_DSV41_OFFLOAD_PARTIAL`, default on) | in v37, on by default: 68,435 "cannot store chunks" warnings in 24 h before, 0 in the first 10 minutes after; reload of a 298K-token prefix as before (4.2 s, KL 0.00001) (same section) |
| 0099 | offload admission control (0084): a slot is held only by live offload work, and the 120 s wait limit is checked at every scheduler step (`VLLM_DSV41_ADMIT_FIX`, default on; `VLLM_DSV41_ADMIT_HOLD_S`) | in v38, on by default: after two waiting requests had held both slots for 289 s (same section) |
| 0100 | prefill throttle (0031c, 0073, 0074b): a throttled request that holds a loaded KV no longer ends the scheduling pass, a waiting foreground request switches the throttle on only when it can use the pause, and a guard ends a pause without progress after 15 s (`VLLM_DSV41_DEFER_FIX`, default on; `VLLM_DSV41_DEFER_STALL_S`) | in v39, on by default: after seven stalls of 30–110 s without any token in one night; in the same state a second foreground request now gets its first token after 0.4 s ("The prefill throttle no longer stalls the engine") |
| recipe switches | `VLLM_MOE_GATE_FIRST=1` (recipe patch 0018: the router GEMM before the shared-expert fork) and `VLLM_EXL3_MOE_SMOE_SHARED=1` (the shared expert inside the routed-expert kernel as one more pick per token, instead of its own launches); since 21.10. also `EXL3_CPU_PIN=5-9,15-19` (the plugin pins every thread of the vLLM processes to the Cortex-X925 cores) | step 3; `EXL3_CPU_PIN`: with 0064 in step 3 of "From v12 to v22" |

Up to 0090 all new switches are off by default; without them the image behaves like v4i. The later steps act without a
switch: 0091 and 0095 are fixes, 0096, 0098, 0099 and 0100 are on by default (their switches turn them off); 0097 is off
by default. `serve/serve_example.sh` sets the switches we used with v24; the settings added since are named in the dated
sections. `docker/Dockerfile` rebuilds the image from a locally built recipe image (its `docker/files/` are the files of
v39); `patches/` holds the diffs, each with what, why, measurements and switches in its header.

**Rule for 0031:** keep `long-prefill-token-threshold × (max-num-seqs − 1) < max-num-batched-tokens` (we use
max-num-batched-tokens / 8 with 8 seqs since 23.10., / 4 with 4 seqs before). vLLM stops throttling once a request is left waiting after a release step
(`prefill_capacity_bound`). If background chunks can fill a whole step, a new foreground request starves until the
background prefill is done (we measured 150 s). Without priorities from your clients everything is foreground. Since
19.10. we also start vLLM with `--scheduling-policy priority`, so its waiting queue is ordered by the same `priority`
field (lower first). Since 21.10. we run `VLLM_PREFILL_EVERY_N_STEPS=100000` instead of 24, so background prefill runs
only while no foreground request runs, together with 0073 (no background chunk in the step that admits a waiting
foreground request) and 0074 (background chunks keep the threshold when they run alone); the rule above still sets
how much of a step's budget background chunks can take.

## Where the time goes

**How we A/B.** All variants of a comparison in one window at a locked clock (2000 MHz unless noted), no other clients
(`Running: 0`), T = 1 with a fixed seed, prose / code / JSON prompts at 1, 3 and 4 streams. Variants that need a restart
run one after the other, live-switchable ones (depth policy) interleaved as A/B/…/B/A. Gates are written down before the
run (no cell below −1.5 %, 1 stream not worse on average; ranking by the geometric mean over all cells), then a
corruption test on the winner. Single-stream cells at T = 1 move by several percent between runs because a different
sample writes a different text; for those we compare tokens per round or use T = 0. T = 0 texts are only reproducible for
short contexts: from position 128 on (the first ratio-128 compressed entries) two identical requests to the same
process differ by KL ~0.008 / top-1 ~97.5 % in their prompt logprobs, with the change of the actual token's NLL
centred on zero. Above that we compare logprobs against this floor, not texts.

**Round cost by verify depth** (all requests at the same fixed depth, short context, ms per decode round, before
0040–0050):

| streams | depth 0 | depth 5 | per live row ¹ |
|---|---|---|---|
| 1 | 32.3 | 48.1 | 3.2 |
| 2 | 44.5 | 70.3 | 2.6 |
| 3 | 59.1 | 94.6 | 2.4 |
| 4 | 68.8 | 109.2 | 2.0 |

¹ (depth 5 − depth 0) / (5 × streams).

Now a decode round costs 24.8 ms fixed + 3.6 ms per request + 2.8 ms per live verify row (fit over fixed depths at
1–4 streams, profile of 21.10., image v19, 2000 MHz); the live-row part is almost entirely routed experts. On 19.10.
(the table above) a fit over all cells gave ~9.6 ms of fixed cost per request even at depth 0 (+1.6 ms at 32K context):
each request paid for its whole verify window (k + 1 rows through the dense layers and attention; rows past the depth
only skip the routed experts) and for its drafter rows, while a live row next to other streams was cheap. That is what
0040 (fewer drafts per stream at 3–4 streams) and 0047 (narrower windows for requests that accept little) act on, and
why verifying fewer drafts when more streams ran did not help (0041, see "Tried").

**Profile, 1 stream** (38.9 ms per round, before 0045–0050; kernel time per group, the groups overlap): MoE + router
25.3 ms · dense 11.8 · mHC / norm / Engram 5.4 · attention + indexer 4.9 · DSpark drafter 3.6 · communication 2.4 (of
which NCCL, 10 calls: 0.51) · sampler 1.6 · idle / host 0.4. The round is GPU-bound.

- **Routed experts** are bandwidth-bound: the expert kernels stream at ~225 GB/s, and their 24.2 ms of kernel time
  overlap to ~15.4 ms of wall time per round. By live rows 1 / 2 / 3 / 4 / 6 / 12 / 20 the routed MoE costs 9.1 / 12.1 /
  15.4 / 19.4 / 25.5 / 47.7 / 78.8 ms per round (micro-benchmark); deeper pipelining or folded stages changed this by
  −1 ms at 1 row and by ±2 % elsewhere.
- **Dense layers above 16 verify rows** (micro-benchmark, one rank, the 43 dense layers incl. the drafter, ms per round):

  | rows | 16 | 18 | 20 | 24 |
  |---|---|---|---|---|
  | exllamav3 GEMM above 16 rows (before 0042) | 15.1 | 20.7 | – | 21.0 |
  | 0042 | 15.0 | 18.4 | – | 19.6 |
  | 0042b `ring` (separate run, in which 0042 measured 14.8 / 18.2 / 18.4 / 19.0) | 14.8 (12.7 through ring) | 13.2 | 13.3 | 13.7 |

  Ring from 9 rows on was measured twice in the serve: +2.7 % and +2.35 % geometric mean, most 2–4-stream cells
  between +3 and +8 % (step 4 is the second run); ring for 17–32 rows only: +0.2 %.
- **mHC boundaries** (80 per round): two TileLang kernels on the main stream at each overlapped boundary; 0048 does the
  same work in one launch with the same bits (6.4 → 3.6 µs per boundary in the decode graph). At 4 streams (20 rows)
  the overlap path was not taken (its bound was 16 rows) and mHC cost 3.35 ms per round on the main stream; 0050 raises
  the bound to 24.
- **Sampler phase** (1.6 ms): mostly bytes, the K6 LM head (248 MB per rank) takes ~1.1 ms; by our estimate, fusing the
  small kernels around it would save ≤ 0.1 ms.

**GPU clock** (against 2000 MHz): 2200 / 2300 / 2400 MHz shorten a decode round by 1.1 / 2.0 / 2.2 % and the time to
first token of an 18.5K prompt by 9 / 11 / 12 %. At 2400 MHz the GPU peaked at 76 °C (hottest ACPI sensor 83 °C) at a
median GPU power of 59 W (47 W at 2200 MHz). Deep CPU idle states off (LPI-2/3): −0.09 %, no effect.

**Per round against TensorFold** (greedy, kit_bench set b; TensorFold from Elevatormusic's run logs of 18.10., ~2.4 GHz;
ours from a probe on 17.10. with the image before 0040–0050):

| | tokens per round, TensorFold / this setup | ms per round, TensorFold / this setup |
|---|---|---|
| code | 4.34 / 4.51 | 43.9 / 46.6 |
| prose | 1.92 / 2.13 | 33.4 / 40.5 |
| structured | 5.88 / 5.98 | 42.2 / 45.6 |

More of our drafts are accepted, but TensorFold's rounds are cheaper; the clock explains at most ~2 % of that. Our
reading, not measured directly: TensorFold's rounds are flat and sized to the drafts it verifies, while our fixed window
carries rows past the accepted depth.

**Window width.** A fixed narrower window at one stream (k = 4 / 3 / 2 instead of 5) decoded prose +1.3 / +4.0 / +5.7 %
faster (T = 0) at the same 2.0 tokens per round, while code lost 3 / 7 / 18 % and JSON 6 / 9 / 19 %. 0047 sizes the
window per step from each request's accepted drafts. With one regime (the window always follows the average) prose
gained 7.7 % at 1 stream (T = 0), but code lost 3.8 % (T = 0) and JSON 10.6 % (T = 1). With a threshold of 2.0
accepted drafts, above which a request keeps the full window, code and JSON held at T = 0, but JSON at T = 1 still fell
from 3.98 to 3.49 tokens per round. At 1.6, JSON keeps 4.05 of 4.11 tokens per round and prose gains 5.1 % at 1 stream
(T = 0) and 9.3 % at 4 streams (step 5).

## Prose decode: the limit is the drafter (23.10.)

Prose is our slowest decode case (DSpark 1.9–2.0 tokens per round, code ~4). We measured why, with the round trace
(0082) at 1 stream and 2000 MHz on synthetic prompts: English prose, German answers, German / English summaries of a
given text, German / English thinking text (effort high), code, JSON; T = 0 and T = 1 (our agent client runs T 1.0,
top_p 1.0, top_k 0). Arm A ran production rounds (0047 window + `conf` depth). Arm B verified all 5 drafts in every
round (`VLLM_DSV41_ADAPTIVE_K=0`, depth `fixed:5`), which gives the outcome of every draft position, so depth rules can
be simulated offline against the same rounds. Live counters of our own client over 4,195 rounds: 2.53 tokens per round.

| prompts | T | tokens / round (A) | acceptance at draft position 0 / 1 / 2 / 3 | draft = target's top-1 | target's top-1 p (mean) | AUC of the confidence head (position 0) |
|---|---|---|---|---|---|---|
| English prose | 0 | 1.95 | 0.59 / 0.53 / 0.48 / 0.42 | (same) | 0.93 | 0.85 |
| English prose | 1 | 2.03 | 0.62 / 0.59 / 0.55 / 0.57 | 0.62 / 0.59 / 0.57 | 0.93 | 0.85 |
| German thinking text | 1 | 2.13 | 0.59 / 0.58 / 0.60 / 0.64 | 0.69 / 0.66 / 0.64 | 0.71 | 0.83 |
| German summary | 1 | 3.36 | 0.87 / 0.77 / 0.72 / 0.76 | 0.88 / 0.77 / 0.72 | 0.98 | 0.89 |
| code | 1 | 4.03 | 0.87 / 0.84 / 0.85 / 0.81 | 0.90 / 0.85 / 0.87 | 0.94 | 0.95 |

(acceptance conditional on reaching the position)

- **The drafter, not the temperature.** At prose positions the target is 93 % sure of its top token, and the drafter
  matches that token in 59–62 % of cases. T = 1 costs nothing (position 0: 0.62 at T = 1, 0.59 at T = 0). Acceptance
  falls only a little along the block (0.62 → 0.55), so the Markov part keeps the drafts consistent; the limit is the
  single-token hit rate. The target's top-2 tokens together hold 0.99, so two candidates per position would have a
  high ceiling, but that needs tree verification through the V4.1 sparse attention, indexer and compressor.
- **Round cost** (1 stream, 2000 MHz): ms = 25.7 + 0.33 · (W + 1) + 3.34 · L, with W the verify window and L the live
  rows (rows that run the routed experts); a live row costs ~3.3 ms, a dead row 0.3–0.6 ms. Prose spends ~0.9 live
  rows per round on drafts that are then rejected, thinking text ~1.2: 8–11 % of a round.
- **Depth policy headroom** (offline over Arm B's rounds, measured costs, against the production rule), prose at T = 1:
  +15.8 % if the outcome were known, +11.2 % with the true acceptance probabilities, but every rule that has only the
  information available at draft time stays within ±1 %: a re-measured cost table −0.1 %, isotonic calibration of the
  confidence head ±0.0 %, the long-run rule 0083 +0.2 %, no 0047 window −0.3 % (live: prose 52.5 against 55.4 tok/s, so
  the window stays). A second signal, the target's confidence at the anchor row from the round before, does not raise
  the AUC (0.821 → 0.821). Thinking text: +10.7 / +7.5 % as the limits, the same ±1 % in practice.
- **Prompt lookup (0043):** the oracle of the better chain (lookup vs DSpark) gives +9.2 % tokens per round on German
  summaries, +2.8 % on German thinking text and 0 on English prose; realistic rules +1–2 %, against +0.6–1.3 % cost per
  round. Live, 0043 gained nothing measurable.
- **Measurement note:** at T = 0 two runs of the same prompt in the same serve diverge after ~128 positions (see the
  KV-KLD floor in "KV cache capacity"), so paired T = 0 text comparisons only work for short outputs; the offline
  simulation against fully verified rounds was the sharper tool here.

Without a better-trained drafter or tree verification, prose decode is at its limit on this stack. 0082 and 0083 are
in `patches/` (both off, not in the published image, which stays v24).

## Eight slots with strict priority (23.10.)

Goal: no client should time out while it waits, and several agents should be able to work at once. We tried two ways.

**Fair sharing does not work on GB10.** With the strict separation off (8 slots, `VLLM_PREFILL_EVERY_N_STEPS=1`, no 0071
cap, no 0072 pause, `VLLM_DSV41_BG_LPT_SOLO=0`), background prefill chunks run in every step next to the foreground
decode. A 512-token chunk costs ~240 ms, a decode round ~40 ms, so the foreground waits for a chunk on every token.
`bench/fair_bench.py`: one priority-0 stream (three 600-token answers) next to background jobs that each summarize ~60K
uncached tokens:

| foreground tok/s | strict (v24) | background priority 10, no separation | everything priority 0 |
|---|---|---|---|
| alone | 58.2 | 57.5 | 55.9 |
| next to 1 background job | 57.7 | 8.5 | 7.2 (first token up to 55 s) |
| next to 2 background jobs | 56.1 | 5.4 | 3.4 (first token up to 47 s) |

The background finishes 3–5× more jobs in the same time, but the interactive stream becomes unusable.

**Priority does not free a slot.** vLLM's priority policy orders the waiting queue and preempts the lowest-priority
request only when KV blocks run out. Once `max-num-seqs` requests are running, the waiting loop stops
(`if num_running >= self.max_num_active_reqs: break` in `v1/core/sched/scheduler.py`). With 4 slots full of background
prefills, a priority-0 request waited 228 s for its first token.

**What we run now:** the strict separation unchanged (0071 `bg=0`, 0072 `bgpause=10`, 0073, 0074,
`VLLM_PREFILL_EVERY_N_STEPS=100000`) with 8 slots: `MAX_SEQS=8`, DSpark k = 5 at 1–4 and k = 3 at 5–8 streams, long-prefill
threshold `MAX_BATCH / 8` (`serve/serve_example.sh`). Same load on both, `bench/par_test.py`: one priority-0 stream with
six 500-token turns and 3 s pauses, plus 7 priority-10 requests with ~30K uncached tokens and 300-token answers, all
started together, thinking off:

| | 4 slots | 8 slots |
|---|---|---|
| foreground decode | 56.9 tok/s | 56.3 tok/s |
| foreground first token, worst turn | 228 s | 3.2 s |
| background requests finished | 7 / 7 | 7 / 7 |
| longest gap without data on a background stream | 390 s | 283 s |
| wall time | 392 s | 287 s |

Next to 1 / 2 background jobs the foreground keeps 56.5 / 57.7 tok/s (`bench/fair_bench.py`). 8 streams reach 141.8 tok/s
together (`bench/tput.py`; 4 streams 107–112). Lowest free memory under this load: 2,380 MiB on the head node; the 1M
needle with 8 slots: 3/3 found, 3,103 MiB free. GPU clock 2000–2200 MHz (thermal guard), not locked.

A background stream's longest gap is roughly its prefill time behind everything else, so set client and proxy inactivity
timeouts above it (we use 1,800 s for background). If a proxy in front caps background concurrency (ours did, at 1),
raise the cap together with `max-num-seqs` and keep slots free for interactive requests (we allow 4 background requests).

## Long prefixes come back from the KV offload in rounds (24.10.)

0081 caps a load from the KV offload at 66,432 tokens (0.45 of the 256 MiB CPU tier) because a larger load hung the
tiering manager. Everything past the cap was computed again, so a 950K-token prefix after a restart cost a full
prefill even though it sat on the NVMe. Patch 0084 (`VLLM_DSV41_OFFLOAD_ROUNDS=1`) loads such a prefix in rounds of up
to 66,432 tokens: after each load the request keeps its blocks and its exact boundary and is looked up again from there.

Each follow-up round is admitted by a check without side effects that mirrors `allocate_slots` after the round's
preparation (blocks below the sliding window freed, block tables padded with null blocks, the layout a first-time
allocation produces). The full-ISL gate stays on. Our first version allocated the whole round for the sliding-window
groups and kept those blocks into the next full-ISL check, which then refused forever (the engine ran zero-token steps
with a request blocking the head of the queue); an adversarial review found that.

`restore_kl.py` builds the same needle prompt from a label, computes it cold, then again after an engine restart (GPU
cache empty, file tier kept), and compares the top-20 logprobs of the first 8 tokens (cold against cold: KL 0.00025):

| prefix | cold, priority 0 | cold, priority 10 | back from the offload | KL to cold | top-1 |
|---|---|---|---|---|---|
| 943,928 tokens | 440 s | 770 s | 11.2 s (15 rounds) | 0.00001 | 8/8 |
| 297,832 tokens | 136 s | 222 s | 4.0 s (5 rounds) | 0.00002 | 8/8 |

**Several reloads at once.** The CPU tier holds two 66K loads at a time. Without care, a third reload whose first
lookup came while two loads were in flight got MISS from the tiering manager (it returns MISS both for "not stored"
and for "stored, but the CPU tier is full") and was computed again: 227 s for 300K. Retrying that MISS inside the
manager livelocked three reloads (each partial promotion evicted the others' unpinned chunks). What works is
admission control before the lookup: at most two requests may have offload work in flight
(`VLLM_DSV41_OFFLOAD_MAX_LOADS`); another request whose next chunk sits in the file tier waits without promoting
anything, priority first, for at most 120 s (`VLLM_DSV41_OFFLOAD_ADMIT_WAIT_S`); a fresh prompt never waits.
Three 300K reloads started together at priority 10, interactive requests and a fresh 20K prompt in between:

| | before admission control | with it |
|---|---|---|
| reloads back from the offload | 2 of 3 (third computed, 227 s) | 3 of 3, 5.3 / 5.3 / 7.0 s |
| KL to cold, top-1 | ≤ 0.00001, 8/8 | ≤ 0.00012, 8/8 |
| interactive first token | 0.6–1.5 s | 0.1 s |
| fresh 20K prompt meanwhile | – | 8.8 s (its normal prefill) |

The third reload waited 1.7 s for a slot.

Aborting a request 5 s into its rounds leaves no request behind and the pool empty.

Two smaller changes in the same image, both switched by a file so they can be compared on one running engine:
- **0085b** gives the allocator's unused cache back once the engine has been idle for 5 s after at least 131,072
  prefill tokens (`VLLM_DSV41_RELEASE_FILE`). Ten alternating batteries (a cold 300K prefill plus our corruption test at
  T=1, MemAvailable sampled every 0.5 s): corruption 0 in all ten; free memory at idle 5.7 vs 3.9 GiB on the head node and
  6.5 vs 4.7 GiB on the worker (one release of 1,748 MiB per battery on each rank); the lowest free memory during the
  next 300K prefill on the head node 3,804 vs 3,269 MiB; first token of that prefill unchanged (130–132 s both ways).
- **0074b** lets background prefill chunks grow while no foreground request is present (`VLLM_DSV41_BG_IDLE_FILE`,
  we use 2048 tokens per step shared by the background requests). A lone 300K background prefill (priority 10):

  | | threshold only (512) | 0074b, 2048 |
  |---|---|---|
  | first token of the background request | 224.5 / 225.5 s | 146.9 / 146.5 s |
  | first token of an interactive request arriving meanwhile | 0.66–0.71 s | 1.63–2.09 s |

  The interactive request waits for up to two larger chunks already in flight (async scheduling). With four or more
  background requests the threshold applies as before.

The three patches (`patches/0084-*`, `0085b-*`, `0074b-*`, all off by default) are in the images
`ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v29` (= v24 + these three) and `:v30` (+ 0091, 0090 off). Our serve settings: `VLLM_DSV41_OFFLOAD_ROUNDS=1`, `VLLM_DSV41_RELEASE_FILE` with 131072,
`VLLM_DSV41_BG_IDLE_FILE` with 2048.

## Upstream fixes and recipe v2.0 pieces (25.10.)

We stayed on vLLM 6e517b15. Latest main needs torch 2.14 and Triton 3.8 (since #52183), the recipe's build environment has
torch 2.13, and upstream's DeepSeek-V4.1 speed work since then targets SM90/SM100. Instead we backported the fixes that
can hit this setup (patch 0091, image `ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v30`): #59096 (file-tier assert that
kills the EngineCore when a load fails), #59880 (spec-decode blocks reserved for one KV cache group instead of all 18),
#61174 (stale block-table rows), #63165 + #61000 (head-node shm_broadcast growth), #59504 (KV zeroing next to async loads).
If you rebase later, v0.32.0rc0 (fe341a53d) is the last tag with the same toolchain.

We also ported three pieces of the sudoingX recipe v2.0 engine (prefetch order with LM-head prefetch, its 0032, its 0030;
patch 0090, all off). Same window, fresh boots, two interleaved runs per arm, T=1 German prose:

| | v29 | v30 (0091) | v30 + 0090 on |
|---|---|---|---|
| 1 / 4 / 8 streams, tok/s | 55.9 / 107.3 / 144.6 | 55.9 / 110.2 / 144.8 | 56.0 / 107.4 / 146.0 |
| sustained 4 x 90 s (kit_bench set b) | 130.0 | 131.1 | 131.9 |
| 300K prefill | 135 s | 131 s | 130.5 s |
| T=0 text vs v29 | – | identical 8/8 | 7/8 |
| corruption batteries | 0/3 | 0/6 | 0/6 |

The fixes cost nothing. The recipe pieces give nothing at 1 stream and lose 2.5 % at 4 streams (the extra prefetch
competes with the routed experts' reads), so they stay off. The recipe's numbers (+4–6 %) are 1 stream, English, T=0.

Steps 2–4 of the recipe v2.0 engine, same method (fresh boots, two interleaved runs per arm, T=1 German prose):
its 0029 rowmm and 0028 Engram row-parallel: 1 / 4 / 8 streams and sustained within noise of off (rowmm 56.0 / 109.2 /
146.5 vs reference 56.4 / 108.1 / 146.3), T=0 6/8 resp. 5/8 (rounding class) — left off. Its 0026 own K4 drafter head
(our K4 head already existed from the dense pass): tokens per round 2.072 vs 2.075, sustained +0.9 % (below our 1.5 %
gate), +158 MiB per rank — not taken. Its 0036 depth-model feature capture changed T=0 text (5/8) although it should not;
rolled back, cause open. On this workload the recipe's engine gains are already covered by our own patches.

exllamav3 1.6.0 → 1.6.4 (image `:v32` = v30 + the new wheel, built in the recipe's build environment, 291 s): the EXL3
GEMM/GEMV/MoE kernel sources are unchanged, T=0 text identical 8/8 to v30, 1 stream 55.1 tok/s over 7 runs (v30 55.9 over
6, same spread), corruption 0. The gain is robustness: a CUDA error inside exllamav3 now raises instead of exit().

## Parser fix, faster chat rendering, near-tie acceptance, offload partial store, slot release (image v38, 15.11.–02.12.)

Five patches on top of v32, all of them Python (0097 adds a branch to the Triton rejection kernel): v35 = v32 + 0095
+ 0096 (15.11.), v36 = v35 + 0097 (16.11.), v37 = v36 + 0098 (28.11.), v38 = v37 + 0099 (02.12.). Published is
`ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v38`. 0095 has no switch, 0096, 0098 and 0099 are on by default, 0097
is off by default. A T=0 probe on v37 gave 4 of 4 texts identical to v32.

**0095: the tool-call parser no longer leaks a `<｜DSML｜ tool_calls>` opener (no switch).** Backport of vLLM #62517
(merged 06.11.). The model sometimes writes V4's wrapper name `tool_calls` with V4.1's spacing. The parser knew only
`<｜DSML｜ calls>` as the start of a tool block, so that opener went into `content`; the invoke block behind it was
still parsed. Tested without the engine: the PR's 7 new tests fail on v32 and pass on v35. In our own cases (500
records, thinking on / off, streamed in pieces and non-streamed) the 360 normal records are identical to v32, and in
the leak cases the opener never reaches `content`. As upstream: a literally quoted `<｜DSML｜ tool_calls>` in an answer
is now swallowed as the start of a block, as `<｜DSML｜ calls>` already was.

**0096: chat rendering and tokenizing for long tool loops (`VLLM_DSV41_SEGMENT_CACHE_MB`, default 64, 0 = off).**
After spark-ds41f PR #973 (open on 15.11.), rewritten for this code; the patch header lists what was taken and
what was not. Rendering: `find_last_user_index` runs once per request instead of once per rendered message (it was
quadratic in tool loops), and the conversation is no longer deep-copied twice. Tokenizing: the prompt is cut after
`<eos>` and before `<User>` / `<Assistant>`, the pieces are tokenized one after another and kept in an LRU per
tokenizer, bounded by estimated bytes, so a request that continues an earlier conversation tokenizes only its new
pieces. With 0 the whole prompt is encoded in one call as in v32. The cache lives in the API server process on the
head node and grows to ~64 MB.

Identity, v32 code against v35 code in one process: 420 conversations (1–500 turns, 0–24 tools, thinking on / off,
special tokens as text), 34,828 comparisons of prompt string and token ids with the cache cold, warm and off, 27.1M
tokens, 0 different. Time per request for an agent loop (one user turn, the request ends with a tool result),
measured without the engine on two throttled CPU cores (ms, v32 → v35):

| | render | render + tokenize, empty cache | next step of the loop | the same request again |
|---|---|---|---|---|
| 100 turns (60K tokens) | 12.3 → 2.1 | 110 → 91 | – | 110 → 4.0 |
| 250 turns (134K) | 49.4 → 4.7 | 253 → 190 | 253 → 10.5 | 253 → 9.2 |
| 500 turns (269K) | 176.9 → 9.6 | 567 → 336 | 567 → 20.2 | 567 → 17.5 |

With a user turn every 50 steps the next step costs 5.9 / 9.5 / 19.3 ms instead of 98 / 213 / 433, and 92 / 204 / 416
with the cache off (the render gain alone). These are offline numbers; we did not measure the effect in the serve.

**0097: near-tie acceptance of DSpark drafts (off by default; not exact).** The "typical" rule of
[rsvbitrix/spark-ds41f-near-tie-acceptance](https://github.com/rsvbitrix/spark-ds41f-near-tie-acceptance), ported
into the Triton rejection kernel this image verifies with: a draft token x is accepted outright when
p(x) ≥ k · max p in the processed target distribution (after grammar mask, logits processors, temperature, top-k /
top-p); otherwise the exact test runs as before. At T > 0 this moves the output distribution towards greedy.
T = 0 requests and block verification are untouched. `VLLM_DSV41_NEAR_TIE_K=k` (0 < k ≤ 1) sets a level for the
whole engine; `VLLM_DSV41_NEAR_TIE_REQ=1` lets a request name its own level with `vllm_xargs {"near_tie_k": k}`
(without that switch the field is ignored). With both unset the kernel compiles to the same PTX code section as in
v35, and 480 offline comparisons of the switched-off kernel against the v35 kernel showed 0 differences. The
decision depends only on the target logits row, the draft token and the level, which every TP rank has, so nothing
is broadcast.

- **Gain.** A first window on 15.11. (T 1.0, thinking on): +25–29 % decode on thinking text and code at k 0.5 and
  0.7, no loss of quality that we could see, but more 32-gram loops in English thinking text (off 0 of 6, k 0.5
  2 of 6, k 0.7 1 of 6). A loop test on 16.11. (144 single answers to long prompts) found nothing, and from then on
  our proxy sent k 0.7 with the requests of all clients.
- **Caveat: with k 0.7, long interactive agent sessions fell into repetition loops.** Between 29.11. and 03.12. our
  agent client cut 35 turns because the reasoning had turned into a runaway repetition loop; before 29.11. there
  were none, also not in the first twelve days with k 0.7. We replayed the request at two real cut-off points (the
  same request sent again and again):

  | request | k 0.7 | k 0.9 | exact |
  |---|---|---|---|
  | agent session at 203,541 tokens | 11 of 22 loop | 1 of 12 | 0 of 26 |
  | agent session at 95,843 tokens | 6 of 10 | – | 3 of 30 |
  | together | **17 of 32** | | **3 of 56** |

  A lower reasoning effort (high instead of max) did not help: 5 of 10 with k 0.7, 0 of 10 exact. Our reading: once
  the reasoning circles around one point, the draft that repeats it is within k of the best token every time and is
  accepted without a draw, so sampling cannot leave the loop. In both sessions the trigger was a task that came
  again and again with nothing new to do. The test of 16.11. could not see this: it had single answers, no agent
  history with tool calls and recurring tasks.
- **What we ran from 03.12. to 17.12.:** `VLLM_DSV41_NEAR_TIE_REQ=1`, and our proxy added k 0.7 only to background
  requests (mainly the memory service: JSON extraction, thinking off, T 0.1). Interactive agent requests were
  verified exactly again, which cost the agent the gain (172 → 139 characters/s at 3 streams). For the memory
  service we found no harm: of 19,622 memory-service requests with k 0.7 none ran into the length limit (before,
  without it: 39 of 31,860). Eight pairs k 0.7 / exact on a loaded engine gave speed ratios of 1.71 / 1.54 / 1.09 /
  1.11 / 1.05 / 0.91 / 1.27 / 1.13, median 1.12. k 0.9 is not a safe middle (1 of 12 looped). If you try near-tie,
  test it on long agent histories, not on single answers.
- **Since 17.12. no request uses near-tie.** The background class was wider than we had in mind: our scheduled agent
  jobs (thinking on, tools, histories of 160K–260K tokens) also ran in it, so they still got k 0.7. With the 1017
  weights we saw little of it: from 04.12. to 15.12. 6 of 702 runs of four scheduled jobs had a turn cut for a
  repetition loop. With the 1214 weights (15.12.–17.12.) it was 9 of 111 runs, and 7 of 20 runs of one job. The agent
  temperature changed together with the weights (1.0 → 0.6), so the two periods differ in more than the weights. On
  17.12. we replayed three real cut-off points of that job on 1214 (the same request sent again and again, T 1.0,
  effort max, 2 streams):

  | request | k 0.7 | exact |
  |---|---|---|
  | scheduled agent job at 248,461 tokens | 5 of 20 loop, 1 of 20 hits the length limit | 0 of 20 |
  | the same job at 163,557 tokens | 0 of 10 (T 0.6: 0 of 10) | 0 of 10 |
  | the same job at 258,520 tokens | 0 of 10 | 0 of 10 |

  At the first point the reasoning was three times as long with k 0.7 (median 6,834 against 2,214 characters), so
  the turn took longer although each token was cheaper (median 62 s against 23 s; the engine served other requests
  during the test, so the times are rough). A higher temperature did not prevent it: on 17.12. we had set the
  agent back to T 1.0 to test that, and the cut at this point happened in service at T 1.0. Limits of the test: the
  loop came back at one of three points, and the replay is not the original request (26 tools instead of 22, the
  rebuilt history has 83–86 % of the characters). So this is one more case, not a rate. It agrees with the table of
  03.12. above.

  Our proxy now sends no `near_tie_k` for any client (the engine switch `VLLM_DSV41_NEAR_TIE_REQ=1` is still set;
  without the field the exact test runs). The price is the gain of the memory service (median 1.12 above). What we
  take from it: near-tie is a risk for every request with thinking on and a long history, not only for the
  interactive ones, and in our service 1214 looped more often with it than 1017 did.

  "Thinking off" alone is not a safe rule either. The source project measured that side (1017, T 1, k 0.5): with
  thinking off, 3 of 72 hard tasks ran to the 65,536-token limit and its repetition detector cut one more (exact
  mode: none). With thinking on it saw no harm, but its test had no long agent session. Our only data without harm
  is the memory service: thinking off, T 0.1, JSON answers of a few hundred tokens. If you use near-tie, decide per
  request, not per client class, and keep it to requests of that kind: low temperature and short answers.

**0098: the KV offload stores the chunks that fit (`VLLM_DSV41_OFFLOAD_PARTIAL`, default on, 0 = as v36).** Backport
of vLLM #66719 (merged 22.11.; its issue #66696 is 4× GB10 with this model and the tiering offload), adapted to our
tree. The scheduler offers all not-yet-stored chunks of a request to the CPU tier in one call. When they were more
than the tier could take, the CPU manager refused the whole offer, the scheduler logged "cannot store chunks" and
did not advance, so the same offer came again on every step and the request was never offloaded. On v36 that made
68,435 warnings in 24 h from 390 requests (up to 1,659 per request; the CPU tier has 1,927 chunks). The likely
trigger, derived from code and log and not shown on a single request: a long prompt whose prefix was a GPU
prefix-cache hit (no offload load, so the store cursor stays at 0) and whose chunks are no longer in the CPU tier.
With the patch the CPU manager stores the lowest token positions that fit and reports the rest, which is offered
again on the next step. Only the compute-store path asks for a partial store; promotions and boundary hand-offs stay
all-or-nothing, and 0077, 0081 and 0084 are untouched.

Tests without the engine (the real offload packages, stubs for torch): 18 of 18 own tests, among them the production
symptom (50 chunks offered to a tier of 24: v36 stores nothing and warns on every step, v37 stores them in three
steps without a warning); the 9 upstream tests the PR changed pass only with the switch on. In the serve (28.11.):
no "cannot store chunks" warning in the first 10 minutes. A 297,832-token needle prompt: cold 3/3 codes, first token
after 130 s; after a restart back from the file tier in 4.2 s (five rounds, 4 × 66,432 + 31,872 tokens), 3/3 codes,
KL to a fresh compute ≤ 0.00001 (two fresh computes: 0.00002), top-1 8/8. The price is more store work (GPU → CPU
copies, file writes); we have not measured it on its own.

A trap for tests: `usage.prompt_tokens_details.cached_tokens` reports only the first load round (66,432 tokens), not
the whole reload. Take the first-token time or the engine log's 0084 lines as evidence.

**0099: admission slots of the KV offload are released from live state (`VLLM_DSV41_ADMIT_FIX`, default on, 0 = as
v37).** 0084 lets at most two requests have offload work in flight; another request whose next chunk is offloaded
waits for a slot, for at most 120 s. On 01.12. the engine log showed "in flight: 2 of 2" for five minutes while one
request ran and eight were deferred: two waiting requests that the scheduler no longer scanned held both slots for
289 s, and the wait limit did not end it because it was checked only when a waiter was scanned. Now a slot is held
only by an in-flight load job, by pending 0084 rounds or, while the request is not running, by a deferred lookup
that was refreshed within `VLLM_DSV41_ADMIT_HOLD_S` (15 s); a hit that was never turned into a load holds nothing.
The wait limit is enforced at every scheduler step for all waiters. Tests without the engine: 9 of 9, the 0098 tests
still 18 of 18. By our analysis the patch would not have shortened the stall of 01.12. itself, whose cause was
outside the admission control; it repairs the bookkeeping and the limit. For scale: in the four days on v37 the log
had 249 / 33 / 96 / 110 waits for a slot per day and 1 / 0 / 0 / 4 waiters that gave up.

## The prefill throttle no longer stalls the engine (image v39, 16.12.)

One patch on top of v38: v39 = v38 + 0100 (16.12.), Python only. Published is
`ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v39`. 0100 is on by default; `VLLM_DSV41_DEFER_FIX=0` gives the
behaviour of v38.

**What we saw.** In the night of 16.12. the engine produced no token for 30 to 110 s, seven times, although requests
waited. Each time the log showed `KV fetch: 1 completed waiting`, and after that the scheduler admitted nothing. The
load was three parallel foreground agent runs beside background work at priority 10.

**Cause.** The stall needs `--scheduling-policy priority`, the prefill throttle (`VLLM_PREFILL_THROTTLE_MIN_PRIO=5`),
`VLLM_DSV41_FG_WAIT_THROTTLE=1` (0073) and the KV offload. It is in the fairness patches 0031c, 0073 and 0074b, not in
the offload code.

1. A background request (priority 5 or higher) has finished its KV load. It waits in the queue of KV holders, which
   the scheduler reads before the normal waiting queue (0074b).
2. A foreground request waits in the normal queue. With 0073 a waiting foreground request switches the throttle on.
3. The throttle stops the background request, and the code ended the whole scheduling pass at that point (`break`).
   The foreground request was never read, so it kept the throttle on.
4. Only the release step ended this: every `VLLM_PREFILL_EVERY_N_STEPS` engine steps one pass runs without the
   throttle. With our value of 100000 and about 1 ms per idle step that is up to about 110 s.

The same fault has a second form: all seats are taken by throttled background prefills while a foreground request
waits.

**0100.**

- (a) A throttled request in the queue of KV holders is skipped for this pass and keeps its place. The scan goes on,
  so the foreground request behind it is scheduled in the same step.
- (b) A waiting foreground request switches the throttle on only when it can use the pause: a seat is free, or a
  running request is not a throttled prefill.
- (c) A guard: when the throttle held back work and for `VLLM_DSV41_DEFER_STALL_S` (15 s) no token was scheduled and
  no KV load was in flight, one pass runs without the throttle and logs one WARNING (at most one per 60 s).

The throttle itself is unchanged: a background prefill still does not compute beside a foreground request.

| Check | v38 | v39 |
|---|---|---|
| scheduler test on CPU with the production classes `Scheduler` and `AsyncScheduler` and a fake KV connector, 7 scenarios | blocks in 4 of 7 (also v39 with the switch off) | passes 7 of 7 |
| live, two runs: a foreground request decodes, a background request has loaded its KV and waits, a second foreground request arrives; its time to first token | not measured live; the log of 16.12. shows 30–110 s in this state | 0.43 s and 0.39 s; the background request starts after the first foreground request has finished |
| T=0 probe, 4 texts | – | 4 of 4 identical to v38 |
| WARNING lines of the guard (c) after the start | – | 0 |

How to count such stalls in a vLLM log: count the intervals of the throughput lines with 0 tokens/s while requests
wait. Counting `Running: 0` misses most of them, because a throttled prefill is listed as running. With that mistake
we first counted 3 stalls instead of 7.

## DeepSeek-V4.1-Flash-1214 (15.12.)

The same recipe, the same image (v38) and the same flags serve the 1214 release; no engine change was needed. Since
16.12. we run it on v39 ("The prefill throttle no longer stalls the engine"). Our
quant: [HeNryous/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark](https://huggingface.co/HeNryous/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark)
(198.8 GB; EXL3 at 2.75 bpw, 87.33 GiB per rank, dense K5 / head K6, native drafter with dense K5 and experts K2),
served with TP 2, max-model-len 1,048,576 and a KV pool of 2,346,339 tokens (4.5 GiB per rank, see "Tips";
`serve/serve_example.sh` sets 3.5 GiB). 1214 has the same architecture files as 1017 (`config.json` and
`tokenizer_config.json` identical, 96,085 tensors with the same names, dtypes and shapes), but no shard shares a
sha256 with 1017: full download (48 shards, 510 GB), full quantization, nothing reusable. On the two Sparks that
took 20 h from the start of the download to serving, 14 h 04 min of it the expert encode.

```bash
hf download HeNryous/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark --local-dir ~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark
hf download deepseek-ai/DeepSeek-V4.1-Flash-1214 model-00047-of-00048.safetensors model-00048-of-00048.safetensors \
  --local-dir ~/models/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark
# same path on both nodes, then on the head node (image v39 also in Quick start steps 1 and 4):
IMAGE=ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v39 SERVED=DeepSeek-V4.1-Flash-1214-EXL3-Spark-TP2 \
  MODEL_DIR=$HOME/models/DeepSeek-V4.1-Flash-1214-EXL3-2.75bpw-DGX-Spark \
  HEAD=<head-host> WORKER=<worker-host> bash serve/serve_example.sh
```

> ⚠️ The two Engram shards (47 and 48, 101.5 GB each) have the same file names and the same sizes as in 1017, and
> different content. Compare the sha256 (1214: shard 47 `d2f2b00b…14dc7bf`, shard 48 `56f2a0e3…70e9ead`). A size
> check does not notice old tables; that includes the one in `scripts/download_model.sh`
> (`REL=1214 bash scripts/download_model.sh` does the two downloads above for 1214).

Download notes (mid-December): hf-xet 1.4.3 went to 0 B/s after three and five minutes on the two nodes; with
`HF_HUB_DISABLE_XET=1` the normal shards came over plain HTTP. That path of huggingface_hub refuses files over 50 GB,
which is exactly the two Engram shards. HF serves byte ranges for them (72 MB/s per connection), so a small range
downloader with resume fetched them in 25 min.

**Distance to the original** (the 254,846-position panel in 199 conversations, the same panel as for 1017):

| | mean KL | p99 | top-1 | NLL quant / native |
|---|---|---|---|---|
| 1017, 2.75 bpw | 0.0201 | 0.285 | 95.96 % | 0.4774 / 0.4703 |
| **1214, 2.75 bpw** | **0.0159** | **0.214** | **96.24 %** | 0.5291 / 0.5242 |
| 1214, same plan with dense K4 | 0.0182 | 0.239 | 95.90 % | 0.5308 / 0.5242 |

With the identical plan 1214 quantizes better than 1017 in every one of the panel's eight domains (mean KL from
0.0101 for code to 0.0493 for multilingual; 1017: 0.0125 to 0.0601). For orientation: Avifenesh's 2.8 bpw checkpoint
measures 0.01462 / 96.43 % on the same panel at 189.67 GiB core weights; with equal weight per domain it is 0.0246
there and 0.0259 here.

**Speed and memory** (same image, same calls, 1017 measured the day before on the same nodes; these are our own
acceptance calls, not the test scripts of "Expected results", so compare the two columns with each other only):

| | 1017 | 1214 |
|---|---|---|
| prose, 1 stream, T = 1 (3 runs) | 62.5 tok/s | 62.4 tok/s (63.7 / 62.4 / 61.1) |
| 3 streams, aggregate | 112.7 tok/s | 111.5 tok/s |
| first token after a 16K prompt | 8.24 s | 7.77 s |
| DSpark acceptance / tokens per step | 0.38 / 2.25 | 0.36 / 2.18 |
| structured output (JSON schema) | 100.6 tok/s | 103.5 tok/s |
| needle at 313.8K tokens (3 codes, T = 0) | 3/3 in 137.0 s, cached re-ask 2.1 s | 3/3 in 135.3 s, cached re-ask 1.3 s |
| lowest free memory under load, head / worker | 4,033 / 4,316 MiB | 4,273 / 4,847 MiB |

Corruption test (8K–100K): 0 hits. For speed and memory 1214 is a drop-in.

**Two defects of the 1214 weights, reproduced on the quant.** Both are reported on the original weights in the
model's HF discussions (#26 / #27 short prompts, #21 images). They are not engine bugs and not quantization damage.

- **Very short prompts without thinking.** A bare "hi" (5 prompt tokens): 5 of 5 answers broken at T = 0, 6 of 20 at
  T = 1. "Be concise." as system prompt + "hi" (9 tokens): 5 of 5 and 8 of 20, two of them with `<ds_safety>` text in
  the answer. With thinking 1–3 of 10. Typical output: "Hey there! How can\n can I help you today?", stray `#` or
  `<em>`. From 18 prompt tokens on we saw 0 broken answers in 105 requests (18, 35 and 143 tokens) and 0 in 140
  "count from 1 to 20" requests (16–61 tokens). A check that only looks for "not empty, no special token" passes all
  of these (our first judge did), and a health probe that sends a bare "hi" still gets a 200: check yours.
- **Several solid-colour images in one request.** Single image: 8 of 8 colours right. Four borderless solid-colour
  images: 7 of 10. The same four with a 1-pixel border: 10 of 10. Four images with content (two-digit numbers on
  coloured ground): 10 of 10 and 9 of 10 (one empty answer), no mix-up of the order. All 267 vision and aligner
  tensors in our pack are bit-identical to the official files (sha256 per tensor), so this comes with the weights.

**Tool calling: 1214 bundles more.** tool-eval-bench hardmode (92 scenarios, 184 points, 2 parallel, thinking on) is
the one place where 1214 did not simply match 1017 for us. Full runs, seed 42:

| | points of 184 |
|---|---|
| 1017, effort high, T = 0 | 171, 170 |
| 1214, effort high, T = 0 | 164, 165, 163 |
| 1214, effort high, T = 0, `parallel_tool_calls: false` | 166, 165 |
| 1214, effort high, T = 0, with the rule below | 172, 169 |
| 1214, effort high, T = 1 | 162, 164 |
| 1214, effort max, T = 0 | 175, 166 |
| 1214, effort max, T = 1 | 167, 164 |

At default effort 1214 puts calls into one turn that depend on each other, or that nobody asked for: two searches at
once where the second should use the first result; a session lookup together with a search that needs the tenant
from that session (the search then runs unscoped and the answer mentions another tenant's data); a weather call on
spec. After a tool error it less often tries a second way. It is not the quant (KL is better than 1017 in every
domain) and not the chat rendering: our engine renders the test conversations character-identical to the 1214
reference encoder, and the 1017 and 1214 reference encoders render parallel calls the same.
`parallel_tool_calls: false` does not fix it: it repairs the dependent-call cases and breaks the scenarios that need
two calls in one turn. Three sentences in the system prompt bring it back to the 1017 numbers at default effort:

```
Tool use rules:
1. Put several tool calls into one turn only if none of them needs the result of another one. When a call depends on information you do not have yet (for example the current session, the tenant or a search result), get that information first and make the dependent call in the next turn.
2. Call only the tools that the task needs.
3. If a tool fails or returns nothing, try one sensible alternative before you report the problem.
```

Caveats: two runs, written after we had read the lost scenarios (worded generally, but not blind), and 1017 was never
measured with the rule.

**How much one run of this benchmark is worth.** 58 of the 92 scenarios scored full points in all 18 full runs of
1214. About 19 flip from run to run, also at T = 0 (the two effort-max runs at T = 0 are 175 and 166). `--seed` is
passed to the server, so all T > 0 runs above share one seed. A single run is good for about ±4 points. Both models
sit near the ceiling here, so this benchmark says something about tool discipline and little about capability.

**Sampling.** To tune the temperature we therefore ran only the 34 scenarios that ever lost a point (68 points),
five seeds per setting, effort max, 4 requests in parallel, request timeout 300 s (with the default 120 s a few long
turns would have counted as failures):

| | points of 68 per seed | mean | vs T = 1 |
|---|---|---|---|
| T 1.0 / top_p 1.0 (vendor default) | 54 56 54 53 53 | 54.0 | – |
| T 1.0 / top_p 0.95 | 56 56 52 56 60 | 56.0 | +2.0 |
| T 0.8 | 59 54 56 56 54 | 55.8 | +1.8 |
| T 0.6 | 54 59 56 59 59 | 57.4 | +3.4 |
| T 0.3 | 57 54 53 54 52 | 54.0 | 0.0 |
| T 0 | 57 57 60 59 53 | 57.2 | +3.2 |

Pooled SD per run 2.2, standard error of a difference 1.4. T 0.6 is 2.4 standard errors above the default, which is
weak with five comparisons and a curve that is not smooth (T 0.3 equals T 1.0). We took T 0.6 / top_p 1.0 for the
agent and do not claim more than "no worse than the default". The tenant scenario (TC-92) stays the weak spot at
every setting: 0.87 of 2 points on average, also with effort max. Related, for vLLM users: #73872 (the DSML parser
can drop one of several parallel calls, PR #73873 open). We found no leftover DSML in 2,710 scenario runs at 2–4
parallel requests; with 1214 bundling more it is worth watching.

**Status:** 1214 is our production model since the evening of 15.12. (T 0.6, effort max, same image and flags as
before). It passes our gates for KL, speed, long context, memory and corruption and our vision and tool-call smoke
tests. Whether it is the better model for agent work we cannot show on our own tests yet, because they are at the
ceiling for both models.

One difference showed up in service: with near-tie acceptance (0097, k 0.7) scheduled agent jobs fell into
reasoning loops more often with 1214 than with 1017 (9 of 111 runs against 6 of 702; the temperature differed too).
Since 17.12. no request uses near-tie; numbers in the section on 0097 above.

## Tips that helped on GB10

- **Shrink the display reservation headless (ASUS GX10, BIOS 0107.2026.1016).** The UEFI option "Display Reserved
  Memory" (default 2 GB) can be set from Linux: the firmware reads the request variable `NvidiaDispFrmSizeRequest`
  (GUID 284e19b9-235f-4aab-ae4c-190456d1bd76) at every boot, checks it (0 Auto, 1 = 0.5 GB, 2 = 1 GB, 3 = 2 GB, 5 = 4 GB),
  applies it and deletes it. As root: `printf '\007\000\000\000\001' > /sys/firmware/efi/efivars/NvidiaDispFrmSizeRequest-284e19b9-235f-4aab-ae4c-190456d1bd76`,
  reboot, then `od -An -tx1 /sys/firmware/efi/efivars/NvidiaDispFrmStatus-284e19b9-235f-4aab-ae4c-190456d1bd76` should read
  `06 00 00 00 01 00 02 00 00` (512 MiB). MemTotal went from 124,544 to 126,077 MiB per node; we put 1 GiB of it into the
  KV pool (3.5 → 4.5 GiB per rank, 1.82M → 2.35M tokens). Found by reading the October capsule's IFR and SsmpuDxe; an
  invalid value is rejected by the firmware. A BIOS update may reset it, so check the status after updates. Do one node
  first, and only if you can reach it with a monitor in the worst case.
- **Remove the kdump crash-kernel reservation** (`crashkernel=` on the kernel command line): +2.1 GiB usable memory per node.
- **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** (together with 0033): ~1.3 GiB more free at the 314K peak.
- **Don't upload, hash or copy big files on a node that is serving.** GB10 CUDA allocations don't reclaim page cache; an
  HF upload in a MemoryHigh-capped cgroup still pulled MemAvailable down by ~3.6 GiB and our watchdog had to stop the
  server. O_DIRECT copies (`dd iflag=direct`) to another machine stayed harmless.
- **Pin the RDMA ring's polling thread to an efficiency core** (`EXL3_RDMA_CPU=14`; A725 = cpus 0-4 and 10-14). By default it
  spins on the last X925 core, which then sets the hottest ACPI sensor: with the pin the hottest sensor ran ~10 °C cooler
  (75 → 65 °C / 78 → 68 °C) at the same speed.
- **Measure A/B with a fixed clock** (`nvidia-smi -lgc 0,2000` on both nodes) and with no other clients on the server
  (`Running: 0` in the engine log).

- **Watch the second node's temperature.** Under long prefills spark2 reaches the limits of our thermal guard
  (GPU > 80 °C or board > 90 °C) and is capped at 2000 MHz; in TP2 the slower node sets the pace, which cost 3.05 %
  decode (v22 against v22 on 22.10.). Airflow around that node is worth more than most kernel tweaks.

## Tried, and not tried

- **Block verification (`rejection_sample_method: block`, vLLM #46781) for prose at T=1: no gain with greedy drafts.**
  DSpark proposes its argmax. With a deterministic draft, block verification accepts at least i drafts with probability
  p(x₁)…p(xᵢ), exactly like token-wise verification, and no exact verifier can do better; it only helps with sampled
  drafts. Our token-wise acceptance already matches that prediction (observed/predicted 1.00–1.01 at positions 1–5,
  T=1). The published image also lacks #61161 (block mode reuses its random numbers across rounds, which biases T > 0
  output) and #60945; do not switch block mode on in it. The forum's 39.2 → 49.9 tok/s comes from another engine,
  most of it from switching that engine to greedy drafts, which we already use.

- **Batch-aware depth à la TensorFold (0041 `confb`), confidence calibration for T > 0 (`cal=1`) and prompt-lookup drafts
  (0043): all in the image, all off by default, none beat the stock per-request rule** (measured with
  Elevatormusic-style prompts at T=1, 1/3/4 streams, 4 runs per cell, interleaved A/B/C/D-D/C/B/A at 2000 MHz):

  | vs the stock depth rule `conf` | 1 stream | 3 / 4 streams prose | 3 / 4 streams code | copy-heavy prompts |
  |---|---|---|---|---|
  | `confb` (one table of total rows, extrapolated from 1 stream) | ±0.2 % | −1.9 / −2.3 % | −1.9 / −3.0 % | – |
  | `confb` + `cal=1` | −0.5…−1.0 % | −2.0 / −5.4 % | −2.1 / −2.0 % | – |
  | + prompt lookup (`lookup=3,8,0.5`) | −1.5…−3.4 % | −1.7 / −3.7 % | −5.1 / −6.5 % | +0.6…+4.4 % (vs. without) |

  Why (19.10.): with a fixed verify window (k+1 rows per request, rows past the depth only skip the routed experts) live
  rows were *cheap* next to other streams, and every request paid a fixed cost for its whole window (see "Where the time
  goes"; the costs per request and per live row have changed since).
  TensorFold's rule "verify fewer drafts when more streams run" fits its variable-size rounds, not this window;
  calibrating the confidence head for T=1 also made rounds shallower and lost. Prompt lookup is capped by the window: at
  T=1 DSpark already reaches 5.4–5.7 of the maximum 6 tokens per round on code edits and JSON rewrites, and the extra
  search/apply per step costs 1–3 % elsewhere.
- **Fewer drafts at 3–4 streams without 0042:** 0040 variant A (k = 4 at 3 and k = 3 at 4 streams, never above 16 rows):
  prose 3 / 4 streams +8.1 / +7.8 %, but code at 4 streams −5.3 %. **0042 alone** (k = 5 everywhere, 18 / 24 rows on
  `exl3_mrow`): prose 3 / 4 streams +3.9 / +2.5 %, below our gate.
- **0047 with one regime, or with a threshold of 2.0:** lost code and JSON (see "Window width"). We use 1.6.
- **A narrower 0047 window for prose** (margin 0.5 instead of 1.0, or additionally a 1-draft floor): prose at 1 stream
  T=0 +2.4 %, but code at T=1 fell from 3.70 to 3.57 tokens per round and the geometric mean moved only +0.1 / +0.7 %.
  We keep margin 1.0.
- **Ring kernel for 17–32 rows only:** +0.2 % (geometric mean). From 9 rows on it pays (step 4).
- **Routed-expert kernel variants** (deeper pipelining, folded stages; bit-identical): bandwidth-bound, −1 ms at 1 live
  row, ±2 % elsewhere. Not adopted.
- **Router prefetch depth / x staging (0049):** no flag combination built faster than the default.
- **Triton verify attention (0022, from the recipe):** in the image, off. Measured on v5: 1 stream ms per round −0.1 %,
  3–4 streams −2.1 % (geometric mean), and its accumulation order moved the oracle (24 prompts: top-1 99.36 %, truncated
  KL mean 0.0121, p99 0.20; 8 of 24 greedy continuations identical). Not adopted.
- **Higher GPU clock:** 2400 MHz saves 2.2 % per decode round (see "Where the time goes"); all our A/B numbers are at
  2000 MHz.
- **Deep CPU idle states off** (LPI-2/3, aimed at the wake-up latency of NCCL's proxy thread): −0.09 %, no effect.
- **The RDMA ring over both PCIe functions of the ConnectX port** (`EXL3_RDMA_DEVICES` with two devices, to halve the
  wire time of the logits gather in 0045): in use since 21.10., measured together with 0051 (step 1 of "From v12 to
  v22").
- DSpark drafter experts at 3 instead of 2 bpw: +1.9 % tokens per step, −1 % steps/s → decode +0.9 %, 3 streams −2.8 %, 1.3 GiB less headroom. Dropped.
- **Probabilistic drafting** (`draft_sample_method=probabilistic`, measured on v5 at 2000 MHz): tokens per round at T=1
  +0.8 % (prose 1.88 vs 1.93 at 1 stream), but the full-vocabulary draft path costs ~1 ms per round: T=1 −2.8 %, T=0
  −3 %. With block verification on top (`rejection_sample_method=block`): tokens per round +3.95 % at T=1 (code at
  1 stream 3.70 → 4.05, JSON 3.86 → 4.05, prose unchanged), decode −0.1 % because of the same cost. With greedy drafts,
  block verification is provably the same as token-wise checking (P(prefix i accepted) = Π p(x_j) either way).
  Note: in August 2026, probabilistic drafting in an older vLLM build corrupted outputs above ~26.5K context at T > 0;
  our corruption test (8K–100K at T = 1) would be the gate before using it.
- THP `never` / proactive compaction off: not A/B-tested; compact_stall rose by only ~120–180 per node over three benches plus a 314K prefill.
- A second NCCL rail: TTFT 3 % shorter, decode ~1 % slower per step (measured with `Simple`; `^LL128` + cuMem off changed nothing measurable). We keep it.
- **The display reservation as memory (0053, 0054).** GB10 reserves 1,792 MiB per node for the display; with
  `nvidia_drm modeset=1` a DRM dumb buffer maps it and `cuMemHostRegister` makes it device-addressable (the technique of
  Gilesco's patch 0072, Apache-2.0, which 0rand's fork uses). A probe read it at 162 GB/s (ordinary memory 244), scattered 584 B KV records at 12 GB/s (79). KV cache
  fully in the display region (1,792 MiB): decode −0.5…+0.3 % at 1 stream, prefill −1.2 %. KV cache over display +
  pinned ordinary memory (0053, same 3.75 GiB of ordinary memory): pool 1,346,928 → 1,975,467 tokens, T=0 identical,
  corruption test 0 hits, but the lowest free memory under load fell from 3,011 to 2,013 MiB on the head node and the
  cost per round rose 1.5 % (multi-stream cells +1.1…+7.1 %). Embedding + Markov cache in the display region (0054, so
  the KV pool can grow by 1 GiB): decode −1.7 %, 64K code −6.7 %. Not adopted.
- **Hybrid drafting (0055)**, probabilistic drafts only for requests that plan the full window, greedy for the rest:
  +0.75 % at T=1 overall and +5 % for code at 1 stream, but prose at 1 stream −1.6 %. Not adopted.
- **1M context** (in use since 22.10. with 0076, see "From v22 to v24"; the attempt before it): max-model-len 1,048,576 starts (pool 1,664,407 tokens with 0057), but the indexers' shared K gather
  buffer (max-model-len × `VLLM_INDEXER_PREFILL_BUFFER_FACTOR` × 132 B) and the longer RoPE cache leave the head node
  with 1.3–1.9 GiB free under the first long prompts, below our 1.5 GiB watchdog, also with buffer factor 2 instead of 8.
  **512K context (22.10., replaced by 1M the same evening):** max-model-len 524,288 with image v22, KV 3.75 GiB per rank = 1,736,715
  tokens (3.31 full 512K requests). A needle test at 478,821 tokens (three codes at 10 / 50 / 90 % depth, T = 0) found
  3 of 3; the prefill took 221.6 s (2,161 tok/s at 2190 MHz) and the cached re-ask 1.6 s. Lowest free memory on the head
  / worker node during the needle: 2,957 / 3,457 MiB right after a boot of both nodes. The same test on a head node that
  had been through a day of restarts and one crash bottomed out at 1,658 MiB, close to our watchdog's 1,536 MiB.
  For comparison, MiaAI-Lab's README for the Zig engine reports ~1,710 tok/s for a 479K-token needle prefill on the same
  hardware.
- **The whole KV pool in the display reservation** (the TensorFold "display-kv" shape, 22.10.): the same mapping as
  our 0053. TensorFold's FP4 KV needs 890 B per position, ours ~2,320 B per token, so 1,792 MiB hold at most ~0.8M
  tokens, and decode pays for registered memory (162 GB/s read against 237 for cudaMalloc in our 0053 runs). The
  public A/B we found shows the same free memory (2.01 against 1.96 GiB) and a slower prefill. Not tried further.
- **NVFP4 KV (0059, 0061):** see "KV cache capacity". Keeping the sliding window in FP8 halves the KLD of NVFP4
  everywhere, but the rest is still above the run-to-run floor and costs accepted drafts.
- **An exact verify width per round** (verify only the drafts the depth policy keeps, the way TensorFold sizes its
  rounds): does not fit this stack. The host would need the round's depth before it launches the target graph, but the
  V4.1 attention metadata is planned on the host from the query lengths, the V4.1 indexer accepts a device/host
  query-length mismatch only on sm90/sm100, and re-planning after a sync would, by our estimate, cost ≥ 1 ms of host
  time per round, more than the dead rows cost at 1 stream (~0.2–0.25 ms each). 0062 trims only the sampling phase
  (expected 0.03–0.25 %, not measured). A re-measured round-cost table for the depth policy (base cost −13 %) chose
  shallower rounds but saved no time: tok/s −0.20 %, prose at T = 0 −2.7 % per round at −5.0 % tokens per round.
- **L2 prefetch up to 32 rows (0063):** tok/s −2.2 %, at 4 streams JSON −6.2 % and code −3.0 % (cost per round +8.1 /
  +5.4 %). Our reading: at 17–32 rows the prefetch competes with the routed experts' DRAM reads. Not adopted.
- **CUDA graphs for mixed prefill + decode steps (0065):** after 0064 a mixed step costs the running streams only
  20–66 ms; PIECEWISE graphs up to 40 rows changed sustained throughput by +0.0 % and the first token of short arrivals
  by −30 ms, and took 446 MiB of free memory on the head node. Not adopted.
- **Drafter L2 prefetch and the trimmed Markov loop (0066):** `VLLM_DSV41_DRAFT_L2PF=next` −0.01 % per round;
  `VLLM_DSV41_MARKOV_TRIM=1` −0.42 % alone, but +0.04 % on top of `MARKOV_FUSED` + 0067. All three 0066 switches
  together with 0067 in one earlier window: +1.32 % per round (1-stream cells +1.7…+2.6 %), although each switch alone
  measured ≤ 0; not resolved.
- **All-reduces up to 3 MB on the RDMA ring** (`EXL3_RDMA_AR_MAX_KB=3072`): cost per round +0.41 %, sustained −0.3 %.
  Together with 0063 and `VLLM_EXL3_MOE_COOP_MAX_TOKENS=42`: tok/s −1.65 %, sustained −0.4 %.
- **The RDMA ring's flag-write mode** (`EXL3_RDMA_FLAGW=1`: each data write is chained with a flag write that the
  peer's GPU polls, no receiving thread on the path): 14.5 µs per all-reduce against 13.9 µs without it ([6, 5120] bf16
  in a graph, both PCIe functions; NCCL 42 µs), 0 wrong results in a stress test of 1M calls, but −0.01 % per round in
  the serve. There a ring call cost 21–35 µs in the profile of 19.10., the rest being one rank waiting for the other,
  not the receive path; in the profile of 21.10. (ring over both PCIe functions, CPU pin) it is 14.4 µs (median).
- **Cortex-X925 cores at 3.9 instead of 2.8 GHz** (since `EXL3_CPU_PIN` all vLLM processes run on them; live, GPU
  2190 MHz): sustained −0.3 %, decode code / prose / structured −0.6 / +0.3 / −0.7 %, hottest ACPI sensor 88.0 →
  90.7 °C. We keep 2.8 GHz.

## Note on untrusted text

The stock tokenizer path turns literal DeepSeek special tokens in user text (for example `<｜end▁of▁sentence｜>` in a
quoted e-mail) into the real special token. If you feed untrusted text, insert a zero-width space after `<` for every
`<｜…｜>` and `<|place_holder_mm_span_N|>` before the request reaches vLLM.

## Licenses and credits

Our patches: Apache-2.0 (`LICENSE`). The image contains vLLM (Apache-2.0), the sudoingX recipe and plugin
(Apache-2.0, see `NOTICE`), exllamav3 kernels (MIT), TensorFold kernels (Apache-2.0) and the NVIDIA CUDA base image of
`vllm/vllm-openai` (NVIDIA license terms). The weights are derivatives of DeepSeek-V4.1-Flash-1017 and
DeepSeek-V4.1-Flash-1214 (both MIT).
Thanks to DeepSeek (model and reference code); sudoingX (recipe, quantization pipeline, KLD panel, calibration data,
decode kernels, launcher, the experimental patch 0022 and the MoE switches we turn on); turboderp (EXL3); ashhart,
bertholomus and the TensorFold contributors (RDMA ring and its use for decode gathers, L2 prefetch, EXL3 prompt kernels;
bertholomus's TensorFold multi-stream depth rule is the idea behind 0041, Apache-2.0; bertholomus's kit_bench and Zig
build for the comparison of 21.10.); Mia-AiLab (the 1017 EAQ quant and the recipe we ran that comparison with); 0xSero;
christopher_owen (DSpark experiments, NCCL `^LL128`, measurement method); Elevatormusic (TensorFold test scripts and run
logs used above); coolbho3k (the idea of layering prompt lookup on DSpark; 0043 is an independent implementation, no
code taken); jayleaton (special tokens in user text, `NCCL_CUMEM_ENABLE=0`); Gilesco and 0rand (display reservation as
device memory, the question that led to 0057); siertum (pointer to DeepSeek's DeepInfer KV formats); see_spot_ruminate
(X925 clock cap); shayanx45/Elevatormusic (compaction analysis) and the DGX Spark forum. For image v38: the vLLM
authors of #62517 and #66719 (backported as 0095 and 0098); spark-ds41f PR #973 (the chat rendering fast path and
segment cache that 0096 is a port of); rsvbitrix (the near-tie acceptance rule ported in 0097); Avifenesh (the
2.8 bpw 1214 checkpoint we compare with).
