# Overlay on top of the sudoingX dgx-spark-deepseek-v41 v1.1 serving image (built locally with its install.sh,
# tag dsv41-serve:v4; patch 0030 is part of that build). docker/files/ mirrors site-packages and adds our patches:
#   0031/0031c fair scheduling · 0032 wo_a quant-dequant as one Triton kernel · 0033 RoPE/indexer memory trims
#   0034 replay trims layer 20 (vLLM #59894) · 0035 dense prompt path without copies · 0036 indexer rows split over TP
#   0041 joint DSpark depth choice · 0042b exl3_mrow up to 32 rows · 0043 prompt-lookup drafts
#   0045 decode all-gathers over the RDMA ring · 0046 row limit for the LM head on exl3_mrow · 0047 adaptive verify window
#   0048 mHC boundary in one launch · 0049 router prefetch build flags · 0050 mHC overlap up to 24 rows
#   0022 Triton verify attention (from the recipe's patches/experimental/, unchanged)
#   0051 indexer weights GEMV deferred · 0053/0054 display reservation as memory · 0055 hybrid drafting
#   0056 CRC for the file-system KV offload tier · 0057 paired KV pages · 0058 offload next to expandable_segments
#   0059 NVFP4 KV records · 0060 three KV pages per block · 0061 FP8 window + NVFP4 compressed KV
#   0064 33-63-row MoE calls as exl3_smoe row chunks · 0066 cheaper DSpark drafter (fused / trimmed Markov loop,
#   drafter L2 prefetch) · 0067 pre-round SWA metadata in one launch · 0071 background verify-depth cap
#   0072 background decode pause · 0073 prefill throttle also for a waiting foreground request
#   0074 background prefill chunks keep the long-prefill threshold when alone
#   0075 no decoder replay on intermediate prefill chunks · 0076 head-node memory (memory probe, no MTP buffer,
#   transient/aliased TensorFold prompt scratch) · 0077 KV offload across two nodes (one copy on rank 0, gloo copy
#   to rank 1) · 0078 Engram reads in prefill (lookahead; reader-pool CPUs) · 0079 decode fixed costs (off)
#   0080 startup memory reservation (off) · 0081 offload load cap + file-tier I/O CPUs
#   0084 long prefixes back from the KV offload in rounds + admission control · 0085b allocator cache released
#   while idle · 0074b background prefill chunks grow while idle · 0090 recipe v2.0 pieces (off)
#   0091 upstream vLLM fixes (#59096, #59880, #61174, #63165 + #61000, #59504)
#   0095 tool-call parser knows the "<｜DSML｜ tool_calls>" opener (vLLM #62517) · 0096 chat render fast path +
#   segment token cache · 0097 near-tie draft acceptance (off) · 0098 KV offload stores the chunks that fit
#   (vLLM #66719) · 0099 offload admission slots released from live state
# 0062, 0063, 0065, 0076c, 0082 and 0083 are in patches/ but not in the image. New switches are off by default (0040 is
# configuration only, see serve/serve_example.sh), except in the last steps: 0091 and 0095 are fixes without a switch
# (0091: one count can be set back, see its header), 0096, 0098 and 0099 are on by default
# (VLLM_DSV41_SEGMENT_CACHE_MB=0, VLLM_DSV41_OFFLOAD_PARTIAL=0, VLLM_DSV41_ADMIT_FIX=0 turn them off); 0097 is off.
# exl3_mrow, exl3_rdma, exl3_mhc and exl3_router have new sources: build the plugin's JIT
# kernels before the first start (README, step 4). 0064-0100 change no CUDA source; the Triton kernels of 0066 and 0067
# compile at the first start.
# The image ghcr.io/henryous/deepseek-v41-1017-dgx-spark:v39 has exactly these files (the files of v24: commit
# "v24: KV offload across two nodes (0077/0081), 1M context, replay skip, Engram lookahead"). Since v32 the images also
# carry the exllamav3 1.6.4 wheel, built in the recipe's build environment (README, "Upstream fixes and recipe v2.0
# pieces"). This Dockerfile does not install it: on a base with exllamav3 1.6.0 the result keeps 1.6.0 (the EXL3 kernel
# sources are the same; the T=0 text of v32 was identical to v30).
ARG BASE=dsv41-serve:v4
FROM ${BASE}
LABEL org.opencontainers.image.source="https://github.com/HeNryous/deepseek-v41-1017-dgx-spark" \
      org.opencontainers.image.description="vLLM serving image for DeepSeek-V4.1-Flash-1017 EXL3 on 2x DGX Spark (GB10), TP2" \
      org.opencontainers.image.licenses="Apache-2.0"
COPY files/ /usr/local/lib/python3.12/dist-packages/
