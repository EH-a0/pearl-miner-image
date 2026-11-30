#!/usr/bin/env bash
# ==============================================================================
# PearlHash Pre-Baked Zero-SSH Boot & Preemption Auto-Resume Script
# ==============================================================================
# Invoked directly via Vast.ai `--onstart-cmd /opt/pearl/start_miner.sh` or SSH.
# Idempotent: safe to run repeatedly; exits immediately after spawning daemons
# and lightweight supervisor so Vast onstart finishes fast and SSH stays snappy.
#
# Environment Variables:
#   PEARL_WALLET        PearlChain taproot wallet address
#   PEARL_WORKER        Worker name (default: vast_<hostname>)
#   PEARL_MINER_MODE    auto | srbminer | apex_sm120a | apex_portable | apex_gb10
#   PEARL_RELAYS        Optional comma-separated upstream relays (host:port,...)
#   PEARL_BRIDGE_PORT   Stratum bridge listen port (default: 3334)
#   PEARL_TELEM_PORT    Bridge local HTTP /telemetry port (default: 21559, 0=off)
#   PEARL_SRB_API_PORT  SRBMiner HTTP API port (default: 21550)
#   PEARL_PEER_HUB_FILE Peer-Hub JSON config path (default: /tmp/peer_hub.json)
#   PEARL_PEER_HUB_URL  Optional Peer-Hub host:port written to PEARL_PEER_HUB_FILE
#   PEARL_PEER_SECRET   Optional shared secret for Peer-Hub auth
#   PEARL_EXPOSE_HUB    1 = bind bridge on 0.0.0.0:PORT, 0 = 127.0.0.1:PORT
#   PEARL_LOG_DIR       Log & PID directory (default: /root/pearl_run)
#   PEARL_APEX_ARGS     Optional extra CLI flags passed to pearl_miner_v5_*
# ==============================================================================
set -euo pipefail

PEARL_DIR="${PEARL_DIR:-/opt/pearl}"
PEARL_BIN_DIR="${PEARL_DIR}/bin"
PEARL_LOG_DIR="${PEARL_LOG_DIR:-/root/pearl_run}"
PEARL_WALLET="${PEARL_WALLET:-}"
if [ -z "${PEARL_WALLET}" ]; then echo "[PearlBoot] ERROR: PEARL_WALLET env var is required" >&2; exit 1; fi
RAW_HOST="$(hostname -s 2>/dev/null || echo node)"
CLEAN_HOST="$(printf '%s' "${RAW_HOST}" | tr -cd 'A-Za-z0-9_-')"
PEARL_WORKER="${PEARL_WORKER:-vast_${CLEAN_HOST:-node}}"
PEARL_MINER_MODE="${PEARL_MINER_MODE:-auto}"
PEARL_RELAYS="${PEARL_RELAYS:-}"
PEARL_BRIDGE_PORT="${PEARL_BRIDGE_PORT:-3334}"
PEARL_TELEM_PORT="${PEARL_TELEM_PORT:-21559}"
PEARL_SRB_API_PORT="${PEARL_SRB_API_PORT:-21550}"
PEARL_PEER_HUB_FILE="${PEARL_PEER_HUB_FILE:-/tmp/peer_hub.json}"
PEARL_PEER_HUB_URL="${PEARL_PEER_HUB_URL:-}"
PEARL_PEER_SECRET="${PEARL_PEER_SECRET:-${PEARL_BRIDGE_SECRET:-}}"
PEARL_EXPOSE_HUB="${PEARL_EXPOSE_HUB:-0}"
PEARL_IS_CN_HOST="${PEARL_IS_CN_HOST:-0}"
PEARL_APEX_ARGS="${PEARL_APEX_ARGS:-}"

mkdir -p "${PEARL_LOG_DIR}" "$(dirname "${PEARL_PEER_HUB_FILE}")"

log_msg() {
    printf '[%s] [start_miner] %s\n' "$(date -u '+%Y-%m-%dT%H:%M:%SZ')" "$*"
}

is_pid_alive() {
    local pid_file="$1"
    [[ -f "${pid_file}" ]] || return 1
    local pid
    pid="$(cat "${pid_file}" 2>/dev/null || true)"
    [[ -n "${pid}" && "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null
}

write_peer_hub_file() {
    if [[ -n "${PEARL_PEER_HUB_URL}" ]]; then
        python3 - "${PEARL_PEER_HUB_FILE}" "${PEARL_PEER_HUB_URL}" "${PEARL_PEER_SECRET}" << 'PYEOF'
import json, pathlib, sys
dst, raw_url, sec = pathlib.Path(sys.argv[1]), sys.argv[2].strip(), sys.argv[3].strip()
for pfx in ("stratum+tcp://", "tcp://", "http://", "https://"):
    if raw_url.lower().startswith(pfx):
        raw_url = raw_url[len(pfx):]
raw_url = raw_url.split("/", 1)[0].strip()
tmp = dst.with_suffix(dst.suffix + ".tmp")
tmp.write_text(json.dumps({"peer_hub": raw_url, "secret": sec}), encoding="utf-8")
tmp.replace(dst)
PYEOF
    fi
}

wait_bridge_ready() {
    python3 - "${PEARL_BRIDGE_PORT}" << 'PYEOF'
import socket, sys, time
port = int(sys.argv[1])
deadline = time.monotonic() + 3.0
while time.monotonic() < deadline:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.25):
            sys.exit(0)
    except OSError:
        time.sleep(0.1)
sys.exit(1)
PYEOF
}

ensure_bridge() {
    local pid_file="${PEARL_LOG_DIR}/bridge.pid"
    if is_pid_alive "${pid_file}"; then
        return 0
    fi
    local listen_host="127.0.0.1"
    if [[ "${PEARL_EXPOSE_HUB}" == "1" ]]; then
        listen_host="0.0.0.0"
    fi
    local -a args=(
        "${PEARL_DIR}/peryn_stratum_bridge.py"
        --listen-host "${listen_host}"
        --listen-port "${PEARL_BRIDGE_PORT}"
        --telemetry-port "${PEARL_TELEM_PORT}"
        --peer-hub-file "${PEARL_PEER_HUB_FILE}"
        --wallet "${PEARL_WALLET}"
        --worker "${PEARL_WORKER}"
    )
    if [[ -n "${PEARL_PEER_SECRET}" ]]; then
        args+=(--secret "${PEARL_PEER_SECRET}")
    fi
    if [[ -n "${PEARL_RELAYS}" ]]; then
        args+=(--upstream-relays "${PEARL_RELAYS}")
    else
        args+=(--pool auto)
    fi
    if [[ "${PEARL_IS_CN_HOST}" == "1" && -n "${PEARL_PEER_HUB_URL}" ]]; then
        args+=(--skip-initial-probe)
    fi

    log_msg "Starting peryn_stratum_bridge.py on ${listen_host}:${PEARL_BRIDGE_PORT} (telemetry :${PEARL_TELEM_PORT})..."
    nohup python3 -u "${args[@]}" </dev/null >>"${PEARL_LOG_DIR}/bridge.log" 2>&1 &
    echo "$!" > "${pid_file}"

    if ! wait_bridge_ready; then
        log_msg "WARNING: Bridge port 127.0.0.1:${PEARL_BRIDGE_PORT} not ready within 3s (continuing; miner will retry)."
    fi
}

GPU_INDICES=()
GPU_CC_MAJOR=0

detect_gpus() {
    GPU_INDICES=()
    GPU_CC_MAJOR=0
    if command -v nvidia-smi >/dev/null 2>&1; then
        local line idx cc
        while IFS=',' read -r idx cc _; do
            idx="$(printf '%s' "${idx}" | tr -d '[:space:]')"
            cc="$(printf '%s' "${cc}" | tr -d '[:space:]')"
            if [[ "${idx}" =~ ^[0-9]+$ ]]; then
                GPU_INDICES+=("${idx}")
                local maj="${cc%%.*}"
                if [[ "${maj}" =~ ^[0-9]+$ ]] && (( GPU_CC_MAJOR == 0 || maj < GPU_CC_MAJOR )); then
                    GPU_CC_MAJOR="${maj}"
                fi
            fi
        done < <(nvidia-smi --query-gpu=index,compute_cap,name --format=csv,noheader 2>/dev/null || true)
    fi
    if (( ${#GPU_INDICES[@]} == 0 )); then
        GPU_INDICES=(0)
    fi
}

resolve_miner_mode() {
    local arch="$1"
    local mode="${PEARL_MINER_MODE}"
    if [[ "${mode}" == "auto" ]]; then
        if [[ "${arch}" == "aarch64" || "${arch}" == "arm64" ]]; then
            echo "apex_gb10"
        elif (( GPU_CC_MAJOR >= 12 )) && [[ -x "${PEARL_BIN_DIR}/pearl_miner_v5_sm120a" ]]; then
            echo "apex_sm120a"
        elif [[ -x "${PEARL_BIN_DIR}/SRBMiner-MULTI" ]]; then
            echo "srbminer"
        else
            echo "apex_portable"
        fi
    else
        echo "${mode}"
    fi
}

ensure_log_aggregator() {
    local n_gpus="${#GPU_INDICES[@]}"
    if (( n_gpus <= 1 )); then
        local first_idx="${GPU_INDICES[0]}"
        touch "${PEARL_LOG_DIR}/miner_gpu${first_idx}.log"
        ln -sf "${PEARL_LOG_DIR}/miner_gpu${first_idx}.log" "${PEARL_LOG_DIR}/miner.log"
        return 0
    fi
    local agg_pid="${PEARL_LOG_DIR}/logagg.pid"
    if is_pid_alive "${agg_pid}"; then
        return 0
    fi
    local -a files=()
    local idx
    for idx in "${GPU_INDICES[@]}"; do
        touch "${PEARL_LOG_DIR}/miner_gpu${idx}.log"
        files+=("${PEARL_LOG_DIR}/miner_gpu${idx}.log")
    done
    # Remove stale symlink if switching from single-GPU to multi-GPU
    [[ -L "${PEARL_LOG_DIR}/miner.log" ]] && rm -f "${PEARL_LOG_DIR}/miner.log"
    nohup tail -n +1 -q -F "${files[@]}" </dev/null >>"${PEARL_LOG_DIR}/miner.log" 2>&1 &
    echo "$!" > "${agg_pid}"
}

ensure_miners() {
    local arch resolved_mode
    arch="$(uname -m)"
    detect_gpus
    resolved_mode="$(resolve_miner_mode "${arch}")"

    if [[ "${resolved_mode}" == "srbminer" ]]; then
        local srb_bin="${PEARL_BIN_DIR}/SRBMiner-MULTI"
        local pid_file="${PEARL_LOG_DIR}/srbminer.pid"
        if is_pid_alive "${pid_file}"; then
            return 0
        fi
        if [[ ! -x "${srb_bin}" ]]; then
            log_msg "ERROR: ${srb_bin} not found or not executable on ${arch}."
            return 1
        fi
        [[ -L "${PEARL_LOG_DIR}/miner.log" ]] && rm -f "${PEARL_LOG_DIR}/miner.log"
        log_msg "Starting SRBMiner-MULTI (${#GPU_INDICES[@]} GPU(s)) -> 127.0.0.1:${PEARL_BRIDGE_PORT}, API :${PEARL_SRB_API_PORT}"
        nohup "${srb_bin}" \
            --algorithm pearlhash \
            --pool "127.0.0.1:${PEARL_BRIDGE_PORT}" \
            --tls false \
            --wallet "${PEARL_WALLET}.${PEARL_WORKER}" \
            --password x \
            --api-enable \
            --api-port "${PEARL_SRB_API_PORT}" \
            --disable-cpu \
            --log-file "${PEARL_LOG_DIR}/miner.log" \
            </dev/null >>"${PEARL_LOG_DIR}/miner_stdout.log" 2>&1 &
        echo "$!" > "${pid_file}"
        return 0
    fi

    local apex_bin=""
    case "${resolved_mode}" in
        apex_gb10)     apex_bin="${PEARL_BIN_DIR}/pearl_miner_v5_gb10" ;;
        apex_sm120a)   apex_bin="${PEARL_BIN_DIR}/pearl_miner_v5_sm120a" ;;
        apex_portable) apex_bin="${PEARL_BIN_DIR}/pearl_miner_v5_portable" ;;
        *)
            log_msg "ERROR: Unknown PEARL_MINER_MODE='${resolved_mode}'"
            return 1
            ;;
    esac
    if [[ ! -x "${apex_bin}" ]]; then
        log_msg "ERROR: ${apex_bin} not found or not executable on ${arch}."
        return 1
    fi

    local -a extra_args=()
    if [[ -n "${PEARL_APEX_ARGS}" ]]; then
        # shellcheck disable=SC2206
        extra_args=(${PEARL_APEX_ARGS})
    fi

    local idx n_gpus="${#GPU_INDICES[@]}"
    for idx in "${GPU_INDICES[@]}"; do
        local pid_file="${PEARL_LOG_DIR}/miner_gpu${idx}.pid"
        if is_pid_alive "${pid_file}"; then
            continue
        fi
        local gpu_worker="${PEARL_WORKER}"
        if (( n_gpus > 1 )); then
            gpu_worker="${PEARL_WORKER}_g${idx}"
        fi
        log_msg "Starting ${resolved_mode} on GPU ${idx} -> 127.0.0.1:${PEARL_BRIDGE_PORT} (worker=${gpu_worker})"
        nohup "${apex_bin}" \
            --device "${idx}" \
            --pool "127.0.0.1:${PEARL_BRIDGE_PORT}" \
            --wallet "${PEARL_WALLET}" \
            --worker "${gpu_worker}" \
            ${extra_args[@]+"${extra_args[@]}"} \
            </dev/null >>"${PEARL_LOG_DIR}/miner_gpu${idx}.log" 2>&1 &
        echo "$!" > "${pid_file}"
    done
    ensure_log_aggregator
}

supervise_loop() {
    local sup_pid="${PEARL_LOG_DIR}/supervisor.pid"
    echo "$$" > "${sup_pid}"
    log_msg "Lightweight supervisor started (pid=$$, interval=10s)."
    while true; do
        sleep 10
        ensure_bridge || true
        ensure_miners || true
    done
}

if [[ "${1:-}" == "--supervise" ]]; then
    supervise_loop
    exit 0
fi

write_peer_hub_file
ensure_bridge
ensure_miners

SUP_PID_FILE="${PEARL_LOG_DIR}/supervisor.pid"
if ! is_pid_alive "${SUP_PID_FILE}"; then
    nohup bash "$0" --supervise </dev/null >>"${PEARL_LOG_DIR}/supervisor.log" 2>&1 &
    echo "$!" > "${SUP_PID_FILE}"
fi

log_msg "Boot complete (mode=${PEARL_MINER_MODE}, bridge=:${PEARL_BRIDGE_PORT}, telem=:${PEARL_TELEM_PORT}, logs=${PEARL_LOG_DIR})."
exit 0
