# PearlHash Multi-Arch Fast-Boot Miner Image (`ghcr.io/eh-a0/pearl-miner`)

Minimal `ubuntu:22.04`-based multi-architecture (`linux/amd64` + `linux/arm64`) container image built natively via GitHub Actions:

- **`linux/amd64`:** SHA-256 verified `SRBMiner-MULTI 3.9.0` + source-built `Pearl Apex v5.1` (`sm120a` with `170`-SM `RTX 5090` geometry + `portable`) + `peryn_stratum_bridge.py` (`45s` timeout / `90s` stall failover + `:21559/telemetry`).
- **`linux/arm64`:** Source-built `Pearl Apex v5.1` (`arm64_gb10`, `compute_120` PTX / `SM 12.1` `NVIDIA GB10`) + `peryn_stratum_bridge.py`.
- **Zero-SSH Instant Boot:** Pre-baked `openssh-server`, `python3`, `ca-certificates`, `curl`, `procps`, and `/opt/pearl/start_miner.sh` invoked directly by Vast.ai `--onstart-cmd`.
- **Zero Secrets:** No wallet addresses, API keys, or Peer-Hub secrets are baked into the image — all runtime config is passed via environment variables (`PEARL_WALLET`, `PEARL_WORKER`, `PEARL_MINER_MODE`, `PEARL_PEER_HUB_URL`, `PEARL_PEER_SECRET`).

## Safe Regional Pulls (Immutable SHA-256 Pinning)
After GitHub Actions finishes, copy the printed `sha256:...` multi-arch manifest digest from the job summary:
- **Global hosts:** `ghcr.io/eh-a0/pearl-miner@sha256:<DIGEST>`
- **Mainland China (`CN`) hosts:** `ghcr.nju.edu.cn/eh-a0/pearl-miner@sha256:<DIGEST>` (or `ghcr.1ms.run/eh-a0/pearl-miner@sha256:<DIGEST>`) — Docker verifies the SHA-256 of the manifest list and every layer locally before unpacking.
