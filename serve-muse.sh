#!/usr/bin/env bash
# g0lden: Muse Glimmer 1.5 30B (Meta INT4 QAD, DFlash2 drafter, vision) on llama.cpp-muse (HIP, g0 W4A8 kernels).
# usage: serve-muse.sh PORT   (llama-swap passes ${PORT})
# Global-layer KV is q4_1 (the asymmetric INT4 g32 KV the model was trained with); SWA layers keep f16 (G0LDEN_KV_SWA).
# The engine runs in the ROCm container; on SIGTERM the container is stopped by name so ~24 GB of GPU memory is freed.
# Host RAM: the prompt RAM cache (llama.cpp default 8 GiB) and SWA checkpoints (~100 MB each, default 32) are capped,
# since GTT already takes ~24 of the 30 GB and anything above that pushes the desktop into swap.
# rati0's speed card reads llama-server.log: a run header plus the timing/release lines are copied there.
set -euo pipefail
port=${1:?port}
name=${G0LDEN_MUSE_CONTAINER:-g0lden-muse}
engine=${G0LDEN_MUSE_ENGINE:-$HOME/.local/opt/llama.cpp-muse}
models=${G0LDEN_MUSE_MODELS:-$HOME/.local/share/ai-workspace/models/muse-glimmer-1.5}
slots=${G0LDEN_MUSE_SLOTS:-$HOME/.local/share/ai-workspace/slots}
logs=${G0LDEN_MUSE_LOGS:-$HOME/.local/share/ai-workspace/logs}
image=${G0LDEN_MUSE_IMAGE:-localhost/facthhorium-superroc:rocm7.2.4}
ctx=${G0LDEN_MUSE_CONTEXT:-${FACTHHORIUM_CONTEXT:-524288}}
kv=${G0LDEN_MUSE_KV:-q4_1}
draft=${G0LDEN_MUSE_DRAFT:-15}
# probabilistic = sample the draft and verify by rejection: same output distribution, more accepted tokens at temperature > 0
draft_sampling=${G0LDEN_MUSE_DRAFT_SAMPLING:-probabilistic}
# muse/make-shortlist.py writes the -shortlist drafter: same drafts, a cheaper output head
drafter=dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K
[[ -f $models/$drafter-shortlist.gguf ]] && drafter+=-shortlist
drafter=${G0LDEN_MUSE_DRAFTER:-$drafter.gguf}
ubatch=${G0LDEN_MUSE_UBATCH:-512}
checkpoints=${G0LDEN_MUSE_CHECKPOINTS:-4}
# chats held at once. They share one KV pool of $ctx tokens: each may grow to all of it, and when it is full the idle chat that is
# cheapest to read again leaves. rati0 reads the same FACTHHORIUM_SESSIONS from its llama-swap entry
sessions=${G0LDEN_MUSE_SESSIONS:-${FACTHHORIUM_SESSIONS:-1}}
[[ $sessions =~ ^[1-4]$ ]] || { echo "sessions must be 1 to 4, not '$sessions'" >&2; exit 2; }
# llama-server's RAM copy of chats that left their slot: with one slot it brings back the chat before (1 GiB); with several the
# pool keeps the chats, and the copy would take 0.4 GB or more for each small one
cache_ram=${G0LDEN_MUSE_CACHE_RAM:-$(( sessions > 1 ? 0 : 1024 ))}
parallel=(-np "$sessions")
if (( sessions > 1 )); then
  parallel+=(--kv-unified --no-cache-idle-slots)
fi
podman=$(command -v podman)

"$podman" rm --force --time 5 "$name" >/dev/null 2>&1 || true
log="$logs/muse-glimmer-15.log"
[[ -f $log ]] && mv -f "$log" "$log.prev"
printf '\n===== %s  start: -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -c %s =====\n===== engine=g0lden-muse@w4a8 drafter=dflash2 · note: Muse Glimmer 1.5 on llama.cpp-muse, KV %s global / f16 SWA, draft %s %s, %s chats, vision on =====\n' \
  "$(date --iso-8601=seconds)" "$ctx" "$kv" "$draft" "$draft_sampling" "$sessions" >>"$logs/llama-server.log"
# ROCr 7.2 keeps a CPU core busy during generation; this library stops that (muse/hsa-wait-fix.c). G0LDEN_HSA_WAIT_FIX=0 = off
preload=()
if [ "${G0LDEN_HSA_WAIT_FIX:-1}" != 0 ] && [ -e "$engine/bin/libg0-hsawait.so" ]; then
  preload=(-e LD_PRELOAD=/opt/g0lden/engine/bin/libg0-hsawait.so)
fi

trap '"$podman" stop --time 10 "$name" >/dev/null 2>&1' TERM INT HUP
"$podman" run --rm --name "$name" --network host --device /dev/kfd --device /dev/dri --group-add keep-groups \
  --security-opt label=disable \
  -v "$engine:/opt/g0lden/engine:ro" -v "$models:/models:ro" -v "$slots:$slots:rw" -v "$logs:$logs:rw" \
  -e LD_LIBRARY_PATH=/opt/g0lden/engine/bin -e "G0LDEN_W4A8=${G0LDEN_W4A8:-1}" -e "G0LDEN_FA=${G0LDEN_FA:-1}" \
  -e "G0LDEN_DRAFT_STOP=${G0LDEN_DRAFT_STOP:-0.3}" -e "G0LDEN_SHORT_TURN=${G0LDEN_SHORT_TURN:-1}" \
  -e "G0LDEN_CONV=${G0LDEN_CONV:-1}" -e "G0LDEN_SAMPLER_SHORTLIST=${G0LDEN_SAMPLER_SHORTLIST:-1}" "${preload[@]}" \
  -e "G0LDEN_DRAFT_ROWS=${G0LDEN_DRAFT_ROWS:-16}" -e "G0LDEN_PROMPT_SHARE=${G0LDEN_PROMPT_SHARE:-192}" -e "G0LDEN_FA_LIST=${G0LDEN_FA_LIST:-1}" \
  -e "G0LDEN_PROMPT_STEP=${G0LDEN_PROMPT_STEP:-512}" -e "G0LDEN_MASK_BITS=${G0LDEN_MASK_BITS:-1}" -e G0LDEN_SLOT_AUTO=1 \
  "$image" /opt/g0lden/engine/bin/llama-server \
  --host 127.0.0.1 --port "$port" \
  -m /models/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -md "/models/$drafter" --spec-type draft-dflash2 --spec-draft-n-max "$draft" --spec-draft-sampling "$draft_sampling" -ngld 99 \
  --mmproj /models/mmproj-Muse-Glimmer-1.5-30B-INT4.gguf \
  -ngl 99 -fa on -c "$ctx" -ctk "$kv" -ctv "$kv" "${parallel[@]}" -b 2048 -ub "$ubatch" \
  --jinja --temp 1.0 --top-p 0.95 --top-k 64 --min-p 0 \
  --cache-ram "$cache_ram" --ctx-checkpoints "$checkpoints" \
  --slot-save-path "$slots" --no-webui --log-file "$log" &
child=$!
tail -n +1 -F --pid="$child" "$log" 2>/dev/null \
  | grep --line-buffered -E 'launch_slot_|print_timing: .*(prompt eval time|  eval time)|release: ' >>"$logs/llama-server.log" &
wait "$child" || status=$?
wait "$child" 2>/dev/null || true
exit "${status:-0}"
