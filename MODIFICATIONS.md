# Source changes

`server.py` is adapted from the deployed Facthhorium relay. Its long-stream forwarding, keepalive, stream failure handling, and launch resource options are retained. Machine-specific model and log paths were removed; `loom-serve` is resolved on `PATH`, and logs default to the package `logs/` directory.

`serve.sh` and `serve-facthhorium.sh` preserve the caller-supplied port and Facthhorium model ID while resolving files relative to their own directory.

In v0.1 the `.loom` programs, `facthhorium.json`, `llm_config.json`, and `weights.loom` were copied from the deployed engine without intentional edits. Weights, tokenizer, and runtime binaries are excluded.

In v0.2, `program/llm.loom` widens single-token global attention and its reduction. `program/control.loom` admits 16 image occurrences. The relay names Facthhorium errors and accepts requests up to 32 MiB. The optional Pi extension limits older observation images in outgoing requests.

In v0.2.1, the Pi extension trims older observation images 8 at a time instead of one per request, keeping the request prefix stable for Loom's prefix cache.

In v0.3, the target and verifier use the Facthhorium sampler and single-token global attention in loom-fun’s DSpark program. The package loads the XL target and Q8_0 drafter, restores image inputs, and keeps the v0.2.1 relay and Pi extension. The KV cache stays FP16. The model card uses a 4,096-token prefill capacity, matching upstream, because 512-token chunks made long-prompt prefill non-repeatable. The relay allows up to 15 minutes for the first-launch warmup.

In v0.4, the eight global attention layers store K and V as Q8: int8 codes with one FP16 scale per 32 channels, in per-layer pages of 16 positions (2,176 bytes per position per layer instead of 4,096). The kernels keep their FP16 logical addresses, and `global_kv_address` maps them onto the compact pages. The multi-token span readers set the value scale to zero for positions after a span's last query, because those slots can still hold stale bytes from reassigned memory. `tools/q8kv.py` generates `program/llm.loom` and `program/storage.loom` from the FP16 program. The model card has two presets. `km` loads UD-Q4_K_M with `program/llm_km.loom`, which `tools/kmquant.py` derives from `program/llm.loom`: the last four coda layers' gate-up experts, which are Q5_K in K_M, use v0.2.1's Q5_K decode kernel and Q5_K versions of upstream's bucketed prefill kernels. Its context cap is 262,144. `xl` loads UD-Q4_K_XL with `program/llm.loom` and a 204,800 cap. The relay passes `--preset` from `FACTHHORIUM_PRESET` (default `km`) and reads the run header from the selected preset.
