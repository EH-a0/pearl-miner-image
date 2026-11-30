#!/usr/bin/env python3
"""
Peryn.ai Universal PearlHash Stratum Bridge v3.0 (`peryn_stratum_bridge.py`)
============================================================================
Zero-dependency TCP Stratum dialect translator + Vast-to-Vast Peer-Hub Relay
with finite upstream read timeouts, `mining.notify` stall watchdog, per-relay
300s deprioritization cooldown, seamless relay rotation (miner kept alive),
and a local JSON `/telemetry` HTTP server.
"""

from __future__ import annotations

import argparse
import base64
import concurrent.futures
import gzip
import hmac
import json
import os
import random
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PERYN_ENDPOINTS: List[Tuple[str, str, int]] = [
    ("Europe (Frankfurt Main)",     "pool.peryn.ai",               3333),
    ("Asia (Hong Kong Main)",       "hk.pool.peryn.ai",            3333),
    ("US Central (Chicago Main)",   "us.pool.peryn.ai",            3333),
    ("Russia (St. Petersburg)",     "st-petersburg.pool.peryn.ai", 3333),
    ("US East (New York)",          "us-east.pool.peryn.ai",       3333),
    ("US West (Silicon Valley)",    "us-west.pool.peryn.ai",       3333),
    ("SE Asia (Singapore)",         "singapore.pool.peryn.ai",     3333),
    ("East Asia (Tokyo)",           "tokyo.pool.peryn.ai",         3333),
    ("South Asia (Mumbai)",         "mumbai.pool.peryn.ai",        3333),
    ("Oceania (Sydney)",            "sydney.pool.peryn.ai",        3333),
    ("East Europe (Warsaw)",        "warsaw.pool.peryn.ai",        3333),
    ("Middle East (Tel Aviv)",      "tel-aviv.pool.peryn.ai",      3333),
    ("Canada (Toronto)",            "toronto.pool.peryn.ai",       3333),
    ("South America (Sao Paulo)",   "sao-paulo.pool.peryn.ai",     3333),
    ("South America (Santiago)",    "santiago.pool.peryn.ai",      3333),
    ("South America (BuenosAires)", "buenos-aires.pool.peryn.ai",  3333),
    ("Africa (Johannesburg)",       "johannesburg.pool.peryn.ai",  3333),
]

EndpointTuple = Tuple[str, str, int, float]


def parse_host_port(spec: str, default_port: int = 3333) -> Tuple[str, int]:
    s = spec.strip()
    for prefix in ("stratum+tcp://", "tcp://", "http://", "https://"):
        if s.lower().startswith(prefix):
            s = s[len(prefix):]
    s = s.split("/", 1)[0].strip()
    if ":" in s:
        h, p = s.rsplit(":", 1)
        return h.strip(), int(p.strip())
    return s, default_port


def measure_rtt_ms(host: str, port: int, timeout: float = 1.8) -> float:
    t0 = time.perf_counter()
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return (time.perf_counter() - t0) * 1000.0
    except OSError:
        return 9999.0


def _probe_peryn_relays(exclude: Optional[Tuple[str, int]] = None) -> List[EndpointTuple]:
    ranked: List[EndpointTuple] = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=17) as ex:
        futs = {ex.submit(measure_rtt_ms, ep[1], ep[2]): ep for ep in PERYN_ENDPOINTS}
        for f, ep in futs.items():
            ms = f.result()
            if ms < 9000.0 and (exclude is None or (ep[1], ep[2]) != exclude):
                ranked.append((ep[0], ep[1], ep[2], ms))
    ranked.sort(key=lambda x: x[3])
    return ranked


def rank_endpoints(pool_arg: str) -> List[EndpointTuple]:
    if pool_arg not in ("auto", "peryn", "peryn.ai"):
        h, port = parse_host_port(pool_arg, 3333)
        return [("Custom Endpoint", h, port, measure_rtt_ms(h, port, 2.5))] + _probe_peryn_relays(exclude=(h, port))
    print("[Bridge] Probing all 17 global peryn.ai relays in parallel...", flush=True)
    ranked = _probe_peryn_relays()
    for idx, (reg, h, p, ms) in enumerate(ranked[:5]):
        print(f"  {'-->' if idx == 0 else '   '} #{idx + 1}: {ms:6.2f} ms | {reg:<28} | {h}:{p}", flush=True)
    return ranked


def parse_explicit_relays(relays_csv: str) -> List[EndpointTuple]:
    out: List[EndpointTuple] = []
    seen = set()
    for idx, tok in enumerate(relays_csv.split(",")):
        tok = tok.strip()
        if not tok:
            continue
        h, p = parse_host_port(tok, 3333)
        if h and (h, p) not in seen:
            seen.add((h, p))
            out.append((f"Relay #{idx + 1}", h, p, 0.0))
    return out


def normalize_proof_to_b64(raw_proof: str) -> Tuple[str, str]:
    """Normalizes hex or gzip-compressed Base64 PlainProofs (SRBMiner v2 `H4sI...`) into raw Base64."""
    s = raw_proof.strip()
    raw_bytes: Optional[bytes] = None
    src_kind = "raw-b64"
    if len(s) >= 64 and len(s) % 2 == 0 and all(c in "0123456789abcdefABCDEF" for c in s[:64]):
        try:
            raw_bytes, src_kind = bytes.fromhex(s), "hex"
        except ValueError:
            raw_bytes = None
    if raw_bytes is None:
        try:
            raw_bytes = base64.b64decode(s)
        except Exception:
            return s, "passthrough"
    if len(raw_bytes) >= 2 and raw_bytes[:2] == b"\x1f\x8b":
        raw_bytes = gzip.decompress(raw_bytes)
        src_kind = f"gzip({len(s)/1024.0:.1f}KB)->raw({len(raw_bytes)/1024.0:.1f}KB)"
    return base64.b64encode(raw_bytes).decode("ascii"), src_kind


def translate_miner_to_peryn(msg: dict, default_worker: str = "srb_bridge", default_wallet: str = "") -> dict:
    """Translates HeroMiners / Stratum-v1 client requests into strict Peryn.ai JSON-RPC 2.0."""
    req_id, method, params = msg.get("id", 1), msg.get("method", ""), msg.get("params")

    if method == "mining.subscribe":
        agent = "SRBMiner-PerynBridge/3.0"
        if isinstance(params, dict) and params.get("agent"):
            agent = str(params["agent"])
        elif isinstance(params, list) and params and params[0]:
            agent = str(params[0])
        return {"id": req_id, "jsonrpc": "2.0", "method": "mining.subscribe", "params": {"agent": agent}}

    if method in ("mining.authorize", "eth_submitLogin", "login"):
        wallet, worker, password = default_wallet, default_worker, "x"
        if isinstance(params, dict):
            wallet = str(params.get("wallet") or params.get("user") or params.get("login") or default_wallet)
            worker = str(params.get("worker") or msg.get("worker") or default_worker)
            password = str(params.get("password") or params.get("pass") or "x")
        elif isinstance(params, list) and params:
            wallet = str(params[0]) or default_wallet
            if len(params) >= 2 and params[1]:
                password = str(params[1])
            if msg.get("worker"):
                worker = str(msg["worker"])
        if "." in wallet:
            wallet, worker = wallet.split(".", 1)
        return {"id": req_id, "jsonrpc": "2.0", "method": "mining.authorize",
                "params": {"wallet": wallet, "worker": worker, "password": password}}

    if method == "mining.submit":
        job_id, proof = "", ""
        if isinstance(params, dict):
            job_id = str(params.get("job_id") or "")
            proof = str(params.get("plain_proof") or params.get("proof") or "")
        elif isinstance(params, list):
            if len(params) >= 3:
                job_id, proof = str(params[1]), str(params[2])
            elif len(params) >= 2:
                job_id, proof = str(params[0]), str(params[1])
        proof_b64, src_kind = normalize_proof_to_b64(proof)
        print(f"[Bridge] >>> Submitting share id={req_id} (job_id={job_id}, {src_kind} -> {len(proof_b64)/1024.0:.1f} KB b64)", flush=True)
        return {"id": req_id, "jsonrpc": "2.0", "method": "mining.submit", "params": {"job_id": job_id, "plain_proof": proof_b64}}

    out = dict(msg)
    out["jsonrpc"] = "2.0"
    return out


def translate_peryn_to_miner(msg: dict, subscribe_ids: set, v2_auth_ids: set) -> dict:
    """Translates Peryn.ai JSON-RPC 2.0 responses/notifications into exact HeroMiners schema."""
    if msg.get("method") == "mining.notify":
        p = msg.get("params") or {}
        hm = {
            "job_id": p.get("job_id"), "header": p.get("header"), "target": p.get("target"),
            "height": p.get("height"), "cert_version": p.get("cert_version", 3),
        }
        if p.get("diff") is not None:
            hm["diff"] = p.get("diff")
        return {"id": None, "method": "mining.notify", "params": hm}

    resp_id, err, res = msg.get("id"), msg.get("error"), msg.get("result")
    if resp_id in subscribe_ids and err is None:
        subscribe_ids.discard(resp_id)
        return {"id": resp_id, "error": None, "result": True}
    if resp_id in v2_auth_ids:
        v2_auth_ids.discard(resp_id)
        return {"id": resp_id, "error": err, "result": res, "type": "v2"}
    if isinstance(err, dict) and "message" in err and "msg" not in err:
        err = {"code": err.get("code", 20), "msg": err["message"]}
    return {"id": resp_id, "error": err, "result": res}


def resolve_peer_hub_config(
    static_peer_hub: Optional[str],
    static_secret: Optional[str],
    peer_hub_file: Optional[str],
) -> Tuple[Optional[str], Optional[str]]:
    """Reads dynamic JSON (`/tmp/peer_hub.json`) or plain text (`/tmp/pearl/peer_hub.txt`) Peer-Hub config."""
    hub, sec = static_peer_hub, static_secret
    if peer_hub_file and Path(peer_hub_file).exists():
        try:
            raw = Path(peer_hub_file).read_text(encoding="utf-8", errors="replace").strip()
            if raw.startswith("{"):
                cfg = json.loads(raw)
                if cfg.get("peer_hub") is not None:
                    hub = str(cfg["peer_hub"]).strip() or None
                if cfg.get("secret") is not None:
                    sec = str(cfg["secret"]).strip() or sec
            elif raw:
                line = raw.splitlines()[0].strip()
                if line and not line.startswith("#"):
                    parts = line.split()
                    h, port = parse_host_port(parts[0], 3334)
                    hub = f"{h}:{port}" if h else None
                    if len(parts) >= 2 and parts[1]:
                        sec = parts[1].strip()
            else:
                hub = None
        except Exception:
            pass
    return hub, sec


def _is_stale_reject(msg: dict) -> bool:
    err = msg.get("error")
    if isinstance(err, dict):
        if err.get("code") == 21:
            return True
        text = f"{err.get('msg', '')} {err.get('message', '')}".lower()
    elif isinstance(err, list):
        if err and err[0] == 21:
            return True
        text = " ".join(str(x) for x in err).lower()
    else:
        text = str(err or "").lower()
    return any(k in text for k in ("stale", "job not found", "expired", "old job"))


class RelayHealthPool:
    """Thread-safe relay selector with per-relay stall counts and 300s deprioritization cooldown."""

    def __init__(self, endpoints: List[EndpointTuple], cooldown_sec: float = 300.0):
        self._lock = threading.Lock()
        self._endpoints: List[EndpointTuple] = list(endpoints)
        self.cooldown_sec = max(1.0, float(cooldown_sec))
        self._health: Dict[str, Tuple[int, float]] = {}  # key -> (consecutive_stalls, cooldown_until)
        self._rr_cursor = 0

    def snapshot_endpoints(self) -> List[EndpointTuple]:
        with self._lock:
            return list(self._endpoints)

    def ensure_endpoints(self, fallback_pool: str = "auto") -> List[EndpointTuple]:
        with self._lock:
            if self._endpoints:
                return list(self._endpoints)
        ranked = rank_endpoints(fallback_pool)
        with self._lock:
            if not self._endpoints and ranked:
                self._endpoints = list(ranked)
            return list(self._endpoints)

    def mark_stall(self, key: str) -> int:
        now = time.monotonic()
        with self._lock:
            stalls = self._health.get(key, (0, 0.0))[0] + 1
            self._health[key] = (stalls, now + self.cooldown_sec)
            return stalls

    def mark_healthy(self, key: str) -> None:
        with self._lock:
            if key in self._health:
                self._health[key] = (0, 0.0)

    def is_in_cooldown(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            return now < self._health.get(key, (0, 0.0))[1]

    def get_ordered_candidates(
        self, *, exclude_key: Optional[str] = None, advance_cursor: bool = False, fallback_pool: str = "auto"
    ) -> List[EndpointTuple]:
        eps = self.ensure_endpoints(fallback_pool)
        if not eps:
            return []
        now = time.monotonic()
        with self._lock:
            n = len(eps)
            if advance_cursor and n > 1:
                self._rr_cursor = (self._rr_cursor + 1) % n
            rotated = eps[self._rr_cursor:] + eps[:self._rr_cursor]
            healthy, cooled, excluded = [], [], []
            for idx, ep in enumerate(rotated):
                key = f"{ep[1]}:{ep[2]}"
                stalls, cd_until = self._health.get(key, (0, 0.0))
                if exclude_key and key == exclude_key and n > 1:
                    excluded.append(ep)
                elif now < cd_until:
                    cooled.append((cd_until, stalls, idx, ep))
                else:
                    healthy.append((stalls, idx, ep))
            healthy.sort(key=lambda x: (x[0], x[1]))
            cooled.sort(key=lambda x: (x[0], x[1], x[2]))
            return [x[2] for x in healthy] + [x[3] for x in cooled] + excluded


class BridgeMetrics:
    """Thread-safe telemetry counters served by `GET /telemetry`."""

    def __init__(self, base_mode: str = "standalone"):
        self._lock = threading.Lock()
        self.start_mono = time.monotonic()
        self.base_mode = base_mode
        self.active_mode = base_mode
        self.active_relay = ""
        self.last_notify_mono: Optional[float] = None
        self.accepted_shares = 0
        self.rejected_shares = 0
        self.stale_shares = 0
        self.failover_count = 0
        self.upstream_tx_bytes = 0
        self.upstream_rx_bytes = 0
        self.local_miners = 0
        self.connected_sessions = 0

    def update(self, **deltas: Any) -> None:
        with self._lock:
            for k, v in deltas.items():
                if k == "notify":
                    self.last_notify_mono = time.monotonic()
                elif k == "connected_relay":
                    relay_key, is_hub = v
                    self.connected_sessions += 1
                    self.active_relay = relay_key
                    self.active_mode = "peer-hub" if self.base_mode == "peer-hub" else ("peer-spoke" if is_hub else "standalone")
                elif k == "disconnected_relay":
                    self.connected_sessions = max(0, self.connected_sessions - 1)
                    if self.connected_sessions == 0:
                        self.active_relay = ""
                else:
                    setattr(self, k, max(0, getattr(self, k) + v))

    def snapshot(self) -> Dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            return {
                "uptime_s": round(now - self.start_mono, 2),
                "connected": self.connected_sessions > 0,
                "active_relay": self.active_relay,
                "last_notify_age_s": round(now - self.last_notify_mono, 2) if self.last_notify_mono is not None else None,
                "accepted_shares": self.accepted_shares,
                "rejected_shares": self.rejected_shares,
                "stale_shares": self.stale_shares,
                "failover_count": self.failover_count,
                "upstream_tx_bytes": self.upstream_tx_bytes,
                "upstream_rx_bytes": self.upstream_rx_bytes,
                "local_miners": self.local_miners,
                "mode": self.active_mode,
            }


def start_telemetry_server(host: str, port: int, metrics: BridgeMetrics) -> Optional[ThreadingHTTPServer]:
    if port <= 0:
        return None

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path.split("?", 1)[0] in ("/telemetry", "/health", "/"):
                body = json.dumps(metrics.snapshot(), separators=(",", ":")).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, fmt: str, *args: Any) -> None:
            return

    class _Server(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    try:
        httpd = _Server((host, port), _Handler)
    except OSError as exc:
        print(f"[Bridge] WARNING: Could not bind /telemetry on {host}:{port} ({exc}); continuing without HTTP telemetry.", flush=True)
        return None
    threading.Thread(target=httpd.serve_forever, kwargs={"poll_interval": 0.5}, daemon=True).start()
    return httpd


class ClientSession:
    def __init__(
        self,
        client_sock: socket.socket,
        client_addr: Tuple[str, int],
        endpoints: List[EndpointTuple],
        *,
        peer_hub: Optional[str] = None,
        peer_hub_file: Optional[str] = None,
        secret: Optional[str] = None,
        peer_hub_secret: Optional[str] = None,
        verbose: bool = False,
        upstream_timeout: float = 45.0,
        notify_watchdog_sec: float = 90.0,
        relay_cooldown_sec: float = 300.0,
        relay_pool: Optional[RelayHealthPool] = None,
        metrics: Optional[BridgeMetrics] = None,
        default_wallet: str = "",
        default_worker: str = "srb_bridge",
        fallback_pool: str = "auto",
    ):
        self.client_sock = client_sock
        self.client_addr = client_addr
        self.endpoints = endpoints
        self.static_peer_hub = peer_hub
        self.peer_hub_file = peer_hub_file
        self.secret = secret
        self.peer_hub_secret = peer_hub_secret if peer_hub_secret is not None else secret
        self.verbose = verbose
        self.upstream_timeout = max(0.5, float(upstream_timeout))
        self.notify_watchdog_sec = max(0.5, float(notify_watchdog_sec))
        self.relay_pool = relay_pool if relay_pool is not None else RelayHealthPool(endpoints, cooldown_sec=relay_cooldown_sec)
        self.metrics = metrics if metrics is not None else BridgeMetrics()
        self.default_wallet = default_wallet
        self.default_worker = default_worker
        self.fallback_pool = fallback_pool

        self.upstream_sock: Optional[socket.socket] = None
        self.upstream_is_peer_hub = False
        self.active_relay_key = ""
        self._upstream_counted = False

        self.subscribe_ids: set = set()
        self.v2_auth_ids: set = set()
        self.submit_ids: set = set()
        self._internal_ignore_ids: set = set()

        self._state_lock = threading.Lock()
        self._last_subscribe_msg: Optional[dict] = None
        self._last_authorize_msg: Optional[dict] = None
        self._miner_got_sub_reply = False
        self._miner_got_auth_reply = False

        self.stop_event = threading.Event()
        self.send_lock = threading.Lock()
        self.upstream_lock = threading.Lock()
        self.client_authenticated = (client_addr[0] in ("127.0.0.1", "::1")) or not bool(secret)

    def _close_upstream(self) -> None:
        with self.upstream_lock:
            sock, was_conn = self.upstream_sock, self._upstream_counted
            self.upstream_sock = None
            self._upstream_counted = False
        if was_conn:
            self.metrics.update(disconnected_relay=True)
        if sock is not None:
            for fn in (lambda: sock.shutdown(socket.SHUT_RDWR), sock.close):
                try:
                    fn()
                except OSError:
                    pass

    def _send_upstream_bytes(self, data: bytes) -> bool:
        with self.upstream_lock:
            sock = self.upstream_sock
            if sock is None:
                return False
            try:
                sock.sendall(data)
                self.metrics.update(upstream_tx_bytes=len(data))
                return True
            except OSError:
                return False

    def _try_connect_peer_hub(self, hub_addr: str, secret: Optional[str]) -> bool:
        if ":" not in hub_addr:
            return False
        hub_key = f"peer-hub:{hub_addr}"
        if self.relay_pool.is_in_cooldown(hub_key):
            return False
        host, port_s = hub_addr.rsplit(":", 1)
        try:
            t0 = time.perf_counter()
            s = socket.create_connection((host, int(port_s)), timeout=3.0)
            s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            if secret:
                s.settimeout(3.0)
                auth_wire = (json.dumps({"id": "__bridge_auth__", "method": "bridge.auth", "params": {"secret": secret}}) + "\n").encode("utf-8")
                s.sendall(auth_wire)
                self.metrics.update(upstream_tx_bytes=len(auth_wire))
                resp_buf = b""
                while b"\n" not in resp_buf:
                    ch = s.recv(4096)
                    if not ch:
                        s.close()
                        return False
                    self.metrics.update(upstream_rx_bytes=len(ch))
                    resp_buf += ch
                ack = json.loads(resp_buf.split(b"\n", 1)[0].decode("utf-8", errors="replace"))
                if ack.get("result") is not True:
                    print(f"[Bridge] Peer-Hub {hub_addr} rejected auth: {ack}", flush=True)
                    s.close()
                    return False
            s.settimeout(min(self.upstream_timeout, self.notify_watchdog_sec, 1.0))
            with self.upstream_lock:
                self.upstream_sock, self.upstream_is_peer_hub, self.active_relay_key, self._upstream_counted = s, True, hub_key, True
            self.metrics.update(connected_relay=(hub_key, True))
            print(f"[Bridge] Miner {self.client_addr} -> TUNNELED via Peer-Hub {hub_addr} ({(time.perf_counter()-t0)*1000.0:.1f} ms)", flush=True)
            return True
        except Exception as exc:
            print(f"[Bridge] Peer-Hub {hub_addr} unreachable ({exc}) -> instant fallback to direct peryn.ai!", flush=True)
            return False

    def connect_upstream(self, *, exclude_key: Optional[str] = None, advance_cursor: bool = False) -> bool:
        hub, sec = resolve_peer_hub_config(self.static_peer_hub, self.peer_hub_secret, self.peer_hub_file)
        if hub and exclude_key != f"peer-hub:{hub}" and self._try_connect_peer_hub(hub, sec):
            return True

        for reg, host, port, ms in self.relay_pool.get_ordered_candidates(
            exclude_key=exclude_key, advance_cursor=advance_cursor, fallback_pool=self.fallback_pool
        ):
            key = f"{host}:{port}"
            try:
                s = socket.create_connection((host, port), timeout=min(5.0, self.upstream_timeout))
                s.settimeout(min(self.upstream_timeout, self.notify_watchdog_sec, 1.0))
                s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                s.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                with self.upstream_lock:
                    self.upstream_sock, self.upstream_is_peer_hub, self.active_relay_key, self._upstream_counted = s, False, key, True
                self.metrics.update(connected_relay=(key, False))
                print(f"[Bridge] Miner {self.client_addr} -> connected directly to {reg} ({key}, {ms:.1f} ms)", flush=True)
                return True
            except OSError:
                self.relay_pool.mark_stall(key)
        return False

    def _encode_for_upstream(self, msg: dict, is_replay: bool = False) -> bytes:
        if self.upstream_is_peer_hub:
            return (json.dumps(msg, separators=(",", ":")) + "\n").encode("utf-8")
        if not is_replay and "id" in msg:
            method = msg.get("method")
            if method == "mining.subscribe":
                self.subscribe_ids.add(msg["id"])
            elif method in ("mining.authorize", "eth_submitLogin", "login"):
                p = msg.get("params")
                if isinstance(p, dict) and p.get("type") == "v2":
                    self.v2_auth_ids.add(msg["id"])
        translated = translate_miner_to_peryn(msg, default_worker=self.default_worker, default_wallet=self.default_wallet)
        return (json.dumps(translated, separators=(",", ":")) + "\n").encode("utf-8")

    def _replay_handshake_to_upstream(self) -> bool:
        with self._state_lock:
            sub_msg = dict(self._last_subscribe_msg) if self._last_subscribe_msg else None
            auth_msg = dict(self._last_authorize_msg) if self._last_authorize_msg else None
            got_sub, got_auth = self._miner_got_sub_reply, self._miner_got_auth_reply

        for msg, got_reply, reauth_id, is_sub in (
            (sub_msg, got_sub, "__reauth_sub__", True),
            (auth_msg, got_auth, "__reauth_auth__", False),
        ):
            if msg is None:
                continue
            if got_reply:
                msg["id"] = reauth_id
                self._internal_ignore_ids.add(reauth_id)
            elif not self.upstream_is_peer_hub and "id" in msg:
                if is_sub:
                    self.subscribe_ids.add(msg["id"])
                elif isinstance(msg.get("params"), dict) and msg["params"].get("type") == "v2":
                    self.v2_auth_ids.add(msg["id"])
            if not self._send_upstream_bytes(self._encode_for_upstream(msg, is_replay=got_reply)):
                return False
        return True

    def _rotate_upstream_with_backoff(self, reason: str) -> bool:
        old_key = self.active_relay_key or "unknown"
        stalls = self.relay_pool.mark_stall(old_key)
        self.metrics.update(failover_count=1)
        print(f"[BridgeFailover] Upstream stall detected ({reason} on {old_key}, stalls={stalls}) -> rotating relay", flush=True)
        self._close_upstream()
        self.submit_ids.clear()
        self._internal_ignore_ids.clear()

        attempt = 0
        while not self.stop_event.is_set():
            if attempt > 0:
                delay = min(8.0, 1.0 * (2 ** min(attempt - 1, 3))) * random.uniform(0.8, 1.2)
                print(f"[BridgeFailover] Reconnect attempt #{attempt + 1} in {delay:.2f}s (local miner kept alive)...", flush=True)
                if self.stop_event.wait(delay):
                    return False
            if self.connect_upstream(exclude_key=(old_key if attempt == 0 else None), advance_cursor=True):
                if self._replay_handshake_to_upstream():
                    print(f"[BridgeFailover] Reconnected seamlessly to {self.active_relay_key}", flush=True)
                    return True
                self._close_upstream()
            attempt += 1
        return False

    def _authenticate_external_spoke_if_needed(self) -> Optional[bytes]:
        if self.client_authenticated:
            return b""
        try:
            self.client_sock.settimeout(4.0)
            buf = b""
            while b"\n" not in buf and len(buf) < 8192:
                ch = self.client_sock.recv(4096)
                if not ch:
                    return None
                buf += ch
            if b"\n" not in buf:
                return None
            first_line, remainder = buf.split(b"\n", 1)
            msg = json.loads(first_line.decode("utf-8", errors="replace").strip())
            provided = str((msg.get("params") or {}).get("secret") or "")
            if msg.get("method") == "bridge.auth" and self.secret and hmac.compare_digest(provided, self.secret):
                self.client_authenticated = True
                self.client_sock.settimeout(None)
                ack = json.dumps({"id": msg.get("id", "__bridge_auth__"), "error": None, "result": True}) + "\n"
                self.client_sock.sendall(ack.encode("utf-8"))
                print(f"[Bridge-Hub] Authenticated remote Peer-Spoke {self.client_addr}!", flush=True)
                return remainder
            err = json.dumps({"id": msg.get("id"), "error": {"code": 401, "msg": "Unauthorized peer"}, "result": False}) + "\n"
            self.client_sock.sendall(err.encode("utf-8"))
            print(f"[Bridge-Hub] Blocked unauthorized external connection from {self.client_addr}", flush=True)
            return None
        except Exception:
            return None

    def run(self) -> None:
        self.client_sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        initial_buf = self._authenticate_external_spoke_if_needed()
        if initial_buf is None:
            try:
                self.client_sock.close()
            except OSError:
                pass
            return

        self.metrics.update(local_miners=1)
        try:
            if not self.connect_upstream():
                print("[Bridge] ERROR: Could not reach Peer-Hub or any upstream peryn.ai relay.", flush=True)
                return
            t_up = threading.Thread(target=self._upstream_to_miner, daemon=True)
            t_up.start()
            self._miner_to_upstream(initial_buf)
            drain_deadline = time.monotonic() + 8.0
            while self.submit_ids and time.monotonic() < drain_deadline and t_up.is_alive():
                time.sleep(0.1)
        finally:
            self.stop_event.set()
            self._close_upstream()
            try:
                self.client_sock.close()
            except OSError:
                pass
            self.metrics.update(local_miners=-1)

    def _miner_to_upstream(self, initial_buf: bytes = b"") -> None:
        buf = initial_buf
        while not self.stop_event.is_set():
            try:
                if b"\n" not in buf:
                    chunk = self.client_sock.recv(262144)
                    if not chunk:
                        break
                    buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line_s = line.decode("utf-8", errors="replace").strip()
                    if not line_s:
                        continue
                    msg = json.loads(line_s)
                    if self.verbose:
                        print(f"[Bridge] MINER->BRG: {line_s[:220]}", flush=True)

                    method = msg.get("method")
                    if method == "bridge.auth":
                        provided = str((msg.get("params") or {}).get("secret") or "")
                        ok = (not self.secret) or hmac.compare_digest(provided, self.secret)
                        ack = json.dumps({"id": msg.get("id", "__bridge_auth__"), "error": None if ok else {"code": 401, "msg": "Unauthorized"}, "result": ok}) + "\n"
                        with self.send_lock:
                            self.client_sock.sendall(ack.encode("utf-8"))
                        if not ok:
                            return
                        continue

                    if method == "mining.subscribe":
                        with self._state_lock:
                            self._last_subscribe_msg, self._miner_got_sub_reply = dict(msg), False
                    elif method in ("mining.authorize", "eth_submitLogin", "login"):
                        with self._state_lock:
                            self._last_authorize_msg, self._miner_got_auth_reply = dict(msg), False
                    elif method == "mining.submit" and "id" in msg:
                        self.submit_ids.add(msg["id"])

                    if self.upstream_is_peer_hub and method == "mining.submit":
                        p = msg.get("params") or {}
                        pr_kb = len(str(p.get("plain_proof") or "")) / 1024.0 if isinstance(p, dict) else 0.0
                        print(f"[Bridge-Spoke] >>> Tunneling compressed share id={msg.get('id')} ({pr_kb:.1f} KB) -> Peer-Hub", flush=True)

                    wire = self._encode_for_upstream(msg, is_replay=False)
                    if self.verbose and not self.upstream_is_peer_hub:
                        print(f"[Bridge] BRG->PERYN: {wire[:220].decode('utf-8', errors='replace')}", flush=True)
                    self._send_upstream_bytes(wire)
            except Exception as exc:
                if not self.stop_event.is_set():
                    print(f"[Bridge] Miner session closed ({exc})", flush=True)
                break

    def _upstream_to_miner(self) -> None:
        buf = b""
        last_rx_ts = last_notify_ts = time.monotonic()

        while not self.stop_event.is_set():
            rotate_reason: Optional[str] = None
            with self.upstream_lock:
                sock = self.upstream_sock
            if sock is None:
                rotate_reason = "upstream socket closed"
            else:
                now = time.monotonic()
                rx_rem = self.upstream_timeout - (now - last_rx_ts)
                notify_rem = self.notify_watchdog_sec - (now - last_notify_ts)
                if rx_rem <= 0.0:
                    rotate_reason = f"read timeout {now - last_rx_ts:.1f}s > {self.upstream_timeout:.1f}s"
                elif notify_rem <= 0.0:
                    rotate_reason = f"notify silence {now - last_notify_ts:.1f}s > {self.notify_watchdog_sec:.1f}s"
                else:
                    try:
                        sock.settimeout(max(0.05, min(rx_rem, notify_rem, 1.0)))
                        chunk = sock.recv(65536)
                        if not chunk:
                            rotate_reason = "upstream EOF"
                        else:
                            self.metrics.update(upstream_rx_bytes=len(chunk))
                            last_rx_ts = time.monotonic()
                            buf += chunk
                    except socket.timeout:
                        continue
                    except OSError as exc:
                        rotate_reason = f"socket error: {exc}"

            if rotate_reason is None:
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    line_s = line.decode("utf-8", errors="replace").strip()
                    if not line_s:
                        continue
                    if self.verbose:
                        print(f"[Bridge] UP->BRG: {line_s[:220]}", flush=True)
                    try:
                        msg = json.loads(line_s)
                    except json.JSONDecodeError:
                        continue

                    if msg.get("method") == "mining.notify":
                        last_notify_ts = time.monotonic()
                        self.metrics.update(notify=True)
                        self.relay_pool.mark_healthy(self.active_relay_key)

                    resp_id = msg.get("id")
                    if resp_id in self._internal_ignore_ids:
                        self._internal_ignore_ids.discard(resp_id)
                        if resp_id == "__reauth_auth__" and msg.get("result") is not True:
                            rotate_reason = f"reauth rejected ({msg.get('error')})"
                            break
                        continue

                    with self._state_lock:
                        if self._last_subscribe_msg and resp_id == self._last_subscribe_msg.get("id"):
                            self._miner_got_sub_reply = True
                        if self._last_authorize_msg and resp_id == self._last_authorize_msg.get("id"):
                            self._miner_got_auth_reply = True

                    if resp_id in self.submit_ids:
                        self.submit_ids.discard(resp_id)
                        if msg.get("result") is True and msg.get("error") is None:
                            self.metrics.update(accepted_shares=1)
                            self.relay_pool.mark_healthy(self.active_relay_key)
                            via = "PEER-HUB" if self.upstream_is_peer_hub else "PERYN.AI"
                            print(f"[Bridge] *** UPSTREAM {via} SHARE ACCEPTED (id={resp_id}, result=true)! ***", flush=True)
                        else:
                            stale = _is_stale_reject(msg)
                            self.metrics.update(rejected_shares=1, stale_shares=(1 if stale else 0))
                            print(f"[Bridge] !!! UPSTREAM SHARE {'STALE' if stale else 'REJECTED'} (id={resp_id}): {msg}", flush=True)

                    out_s = line_s if self.upstream_is_peer_hub else json.dumps(
                        translate_peryn_to_miner(msg, self.subscribe_ids, self.v2_auth_ids), separators=(",", ":")
                    )
                    if self.verbose:
                        print(f"[Bridge] BRG->MINER: {out_s[:220]}", flush=True)
                    with self.send_lock:
                        try:
                            self.client_sock.sendall((out_s + "\n").encode("utf-8"))
                        except OSError:
                            self.stop_event.set()
                            return

            if rotate_reason is not None:
                if self.stop_event.is_set() or not self._rotate_upstream_with_backoff(rotate_reason):
                    break
                buf = b""
                last_rx_ts = last_notify_ts = time.monotonic()


class StratumBridgeServer:
    """Encapsulated Stratum TCP server + optional `/telemetry` HTTP endpoint."""

    def __init__(
        self,
        listen_host: str,
        listen_port: int,
        endpoints: List[EndpointTuple],
        *,
        peer_hub: Optional[str] = None,
        peer_hub_file: Optional[str] = None,
        auth_secret: Optional[str] = None,
        peer_hub_secret: Optional[str] = None,
        default_wallet: str = "",
        default_worker: str = "srb_bridge",
        upstream_timeout: float = 45.0,
        notify_watchdog_sec: float = 90.0,
        relay_cooldown_sec: float = 300.0,
        telemetry_host: str = "127.0.0.1",
        telemetry_port: int = 21559,
        fallback_pool: str = "auto",
        verbose: bool = False,
    ):
        self.listen_host, self.listen_port = listen_host, listen_port
        self.peer_hub, self.peer_hub_file = peer_hub, peer_hub_file
        self.auth_secret, self.peer_hub_secret = auth_secret, peer_hub_secret
        self.default_wallet, self.default_worker = default_wallet, default_worker
        self.upstream_timeout, self.notify_watchdog_sec = upstream_timeout, notify_watchdog_sec
        self.fallback_pool, self.verbose = fallback_pool, verbose
        base_mode = "peer-hub" if listen_host not in ("127.0.0.1", "localhost", "::1") else ("peer-spoke" if peer_hub else "standalone")
        self.relay_pool = RelayHealthPool(endpoints, cooldown_sec=relay_cooldown_sec)
        self.metrics = BridgeMetrics(base_mode=base_mode)
        self.telemetry_host, self.telemetry_port = telemetry_host, telemetry_port
        self.httpd: Optional[ThreadingHTTPServer] = None
        self.srv_sock: Optional[socket.socket] = None
        self._stop = threading.Event()

    def start(self) -> Tuple[str, int]:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        srv.bind((self.listen_host, self.listen_port))
        srv.listen(64)
        srv.settimeout(1.0)
        self.srv_sock = srv
        bound_host, self.listen_port = srv.getsockname()[:2]
        self.httpd = start_telemetry_server(self.telemetry_host, self.telemetry_port, self.metrics)
        return bound_host, self.listen_port

    def serve_forever(self) -> None:
        assert self.srv_sock is not None
        while not self._stop.is_set():
            try:
                csock, caddr = self.srv_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            sess = ClientSession(
                csock, caddr, self.relay_pool.snapshot_endpoints(),
                peer_hub=self.peer_hub, peer_hub_file=self.peer_hub_file,
                secret=self.auth_secret, peer_hub_secret=self.peer_hub_secret,
                verbose=self.verbose, upstream_timeout=self.upstream_timeout,
                notify_watchdog_sec=self.notify_watchdog_sec, relay_pool=self.relay_pool,
                metrics=self.metrics, default_wallet=self.default_wallet,
                default_worker=self.default_worker, fallback_pool=self.fallback_pool,
            )
            threading.Thread(target=sess.run, daemon=True).start()

    def stop(self) -> None:
        self._stop.set()
        if self.srv_sock is not None:
            try:
                self.srv_sock.close()
            except OSError:
                pass
            self.srv_sock = None
        if self.httpd is not None:
            try:
                self.httpd.shutdown()
                self.httpd.server_close()
            except Exception:
                pass
            self.httpd = None


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Universal Peryn.ai Stratum Translator + Vast Peer-Hub Relay v3.0")
    ap.add_argument("--listen", default="127.0.0.1:3334", help="Host:port to listen on (0.0.0.0:PORT on Peer-Hub)")
    ap.add_argument("--listen-host", default=None, help="Override listen host")
    ap.add_argument("--listen-port", type=int, default=None, help="Override listen port")
    ap.add_argument("--pool", default="auto", help="Upstream pool ('auto' ranks 17 relays, or host:port)")
    ap.add_argument("--upstream-host", default=None, help="Explicit primary upstream host")
    ap.add_argument("--upstream-port", type=int, default=3333, help="Explicit primary upstream port (default 3333)")
    ap.add_argument("--upstream-relays", default=None, help="Comma-separated ordered upstream relays (host:port,...)")
    ap.add_argument("--peer-hub", default=None, help="Optional remote Peer-Hub host:port for 14.8KB gzip tunneling")
    ap.add_argument("--peer-hub-file", default="/tmp/peer_hub.json", help="JSON or plain-text file for hot Peer-Hub updates")
    ap.add_argument("--secret", default=os.environ.get("PEARL_BRIDGE_SECRET"), help="Shared secret for Peer-Hub auth")
    ap.add_argument("--peer-hub-secret", default=None, help="Outbound Peer-Hub auth secret override")
    ap.add_argument("--auth-secret", default=None, help="Inbound external-spoke auth secret override")
    ap.add_argument("--wallet", default="", help="Optional default Pearl wallet if miner omits it")
    ap.add_argument("--worker", default="srb_bridge", help="Default worker name if miner omits it")
    ap.add_argument("--upstream-timeout", type=float, default=45.0, help="Finite upstream socket read timeout (seconds)")
    ap.add_argument("--notify-watchdog-sec", type=float, default=90.0, help="Max silence without mining.notify before failover")
    ap.add_argument("--relay-cooldown-sec", type=float, default=300.0, help="Deprioritization cooldown for stalled relays")
    ap.add_argument("--telemetry-host", default="127.0.0.1", help="Bind host for /telemetry HTTP server")
    ap.add_argument("--telemetry-port", type=int, default=21559, help="Local JSON /telemetry HTTP port (0 to disable)")
    ap.add_argument("--skip-initial-probe", action="store_true", help="Defer 17-relay probe until needed")
    ap.add_argument("--verbose", action="store_true", help="Log translated JSON-RPC envelopes")
    return ap


def main() -> None:
    args = build_arg_parser().parse_args()
    l_host, l_port = parse_host_port(args.listen, 3334)
    if args.listen_host is not None:
        l_host = args.listen_host
    if args.listen_port is not None:
        l_port = args.listen_port

    endpoints: List[EndpointTuple] = []
    if args.upstream_relays:
        endpoints = parse_explicit_relays(args.upstream_relays)
        if args.upstream_host:
            primary = ("Custom Endpoint", args.upstream_host, args.upstream_port, 0.0)
            endpoints = [primary] + [ep for ep in endpoints if (ep[1], ep[2]) != (args.upstream_host, args.upstream_port)]
    elif args.upstream_host:
        endpoints = (
            [("Custom Endpoint", args.upstream_host, args.upstream_port, 0.0)]
            if args.skip_initial_probe
            else rank_endpoints(f"{args.upstream_host}:{args.upstream_port}")
        )
    elif not args.skip_initial_probe:
        endpoints = rank_endpoints(args.pool)
        if not endpoints and not args.peer_hub:
            print("[Bridge] WARNING: Initial peryn.ai probe returned 0 relays — relying on Peer-Hub/lazy retry!", flush=True)

    auth_secret = args.auth_secret or args.secret
    peer_hub_secret = args.peer_hub_secret or args.secret or args.auth_secret

    bridge = StratumBridgeServer(
        l_host, l_port, endpoints,
        peer_hub=args.peer_hub, peer_hub_file=args.peer_hub_file,
        auth_secret=auth_secret, peer_hub_secret=peer_hub_secret,
        default_wallet=args.wallet, default_worker=args.worker,
        upstream_timeout=args.upstream_timeout, notify_watchdog_sec=args.notify_watchdog_sec,
        relay_cooldown_sec=args.relay_cooldown_sec, telemetry_host=args.telemetry_host,
        telemetry_port=args.telemetry_port, fallback_pool=args.pool, verbose=args.verbose,
    )
    bound_host, bound_port = bridge.start()
    up_desc = f"Peer-Hub {args.peer_hub} (fallback -> peryn.ai)" if args.peer_hub else (
        f"{endpoints[0][1]}:{endpoints[0][2]} ({endpoints[0][0]})" if endpoints else "lazy peryn.ai/peer-hub"
    )
    telem_desc = f"http://{args.telemetry_host}:{args.telemetry_port}/telemetry" if args.telemetry_port > 0 else "disabled"
    print(
        f"[Bridge] Listening on {bound_host}:{bound_port} | upstream: {up_desc} | "
        f"watchdog: rx={args.upstream_timeout:.0f}s notify={args.notify_watchdog_sec:.0f}s cooldown={args.relay_cooldown_sec:.0f}s | "
        f"telemetry: {telem_desc}",
        flush=True,
    )
    try:
        bridge.serve_forever()
    except KeyboardInterrupt:
        print("\n[Bridge] Shutting down.", flush=True)
    finally:
        bridge.stop()


if __name__ == "__main__":
    main()
