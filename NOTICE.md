# Notices

The `.loom` programs, `facthhorium.json`, `llm_config.json`, and `weights.loom` are modified or configured derivatives of the pinned Inkling Loom package. The relay and launch scripts are adapted from the local deployed source and have been made portable for this source release. `THIRD_PARTY_NOTICES.md` and license files preserve upstream notices.

The Inkling model package is Apache-2.0. The hrx-system source is Apache-2.0 WITH LLVM-exception. loom-skills is MIT. Runtime binaries and model weights are not included.

The v0.3 program is based on loom-fun’s DSpark port at revision 4e018e88a3aa. The XL target and DSpark draft file are distributed by unsloth/Inkling-2-Mini-GGUF. The model card records their source revision.

The Qwen4 backend runs Super ROC (kingjones30/superroc, MIT; see `licenses/SUPERROC-MIT-LICENSE`), which `superroc/build.sh` fetches at a pinned commit and patches with `superroc/facthhorium-qwen4.patch`, a modified derivative of its source. The Qwen4 model files are distributed by ISTA-DASLab (GSQ-RCO, Apache-2.0), unsloth, ggml-org and kingjones777 on Hugging Face and are not included.

The Muse Glimmer backend runs llama.cpp (ggml-org/llama.cpp, MIT), which `muse/build.sh` fetches at a pinned commit and patches with `muse/llama.cpp-muse.patch`, a modified derivative of its source. The Muse Glimmer model files are distributed by Meta and are not included.
