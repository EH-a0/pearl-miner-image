#pragma once
// ============================================================================
// Peryn.ai Specialized Low-Latency Stratum Client (`stratum_client.hpp`)
// ============================================================================
// Built specifically for PearlChain (`PRL`) mining on `peryn.ai`:
//   - Parallel TCP RTT Auto-Discovery across all 17 `peryn.ai` Global Main
//     Servers & Regional Relays (`--pool auto` locks onto lowest-ms relay!)
//   - Automatic Multi-Region Failover across ranked `peryn.ai` endpoints
//   - `TCP_NODELAY` + Lock-Free `job_epoch` atomic job switch (< 1 ns check)
//   - Async `mining.submit` with per-share round-trip acceptance latency (ms)
// ============================================================================

#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace pearl {

struct PerynEndpoint {
    const char *region;
    const char *host;
    int port;
};

static constexpr PerynEndpoint PERYN_GLOBAL_ENDPOINTS[] = {
    {"Europe (Frankfurt Main)",   "pool.peryn.ai",              3333},
    {"Asia (Hong Kong Main)",     "hk.pool.peryn.ai",           3333},
    {"US Central (Chicago Main)", "us.pool.peryn.ai",           3333},
    {"Russia (St. Petersburg)",   "st-petersburg.pool.peryn.ai",3333},
    {"US East (New York)",        "us-east.pool.peryn.ai",      3333},
    {"US West (Silicon Valley)",  "us-west.pool.peryn.ai",      3333},
    {"SE Asia (Singapore)",       "singapore.pool.peryn.ai",    3333},
    {"East Asia (Tokyo)",         "tokyo.pool.peryn.ai",        3333},
    {"South Asia (Mumbai)",       "mumbai.pool.peryn.ai",       3333},
    {"Oceania (Sydney)",          "sydney.pool.peryn.ai",       3333},
    {"East Europe (Warsaw)",      "warsaw.pool.peryn.ai",       3333},
    {"Middle East (Tel Aviv)",    "tel-aviv.pool.peryn.ai",     3333},
    {"Canada (Toronto)",          "toronto.pool.peryn.ai",      3333},
    {"South America (Sao Paulo)", "sao-paulo.pool.peryn.ai",    3333},
    {"South America (Santiago)",  "santiago.pool.peryn.ai",     3333},
    {"South America (BuenosAires)","buenos-aires.pool.peryn.ai",3333},
    {"Africa (Johannesburg)",     "johannesburg.pool.peryn.ai", 3333},
};

struct RankedEndpoint {
    std::string region;
    std::string host;
    int port = 3333;
    double rtt_ms = 9999.0;
};

inline double measure_tcp_rtt_ms(const std::string &host, int port, int timeout_ms = 1800) {
    struct addrinfo hints{}, *res = nullptr;
    hints.ai_family = AF_INET;
    hints.ai_socktype = SOCK_STREAM;
    std::string port_s = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_s.c_str(), &hints, &res) != 0 || !res) return 9999.0;

    int s = ::socket(res->ai_family, res->ai_socktype, res->ai_protocol);
    if (s < 0) { ::freeaddrinfo(res); return 9999.0; }
    int flags = ::fcntl(s, F_GETFL, 0);
    ::fcntl(s, F_SETFL, flags | O_NONBLOCK);

    auto t0 = std::chrono::steady_clock::now();
    int rc = ::connect(s, res->ai_addr, res->ai_addrlen);
    double rtt = 9999.0;
    if (rc == 0) {
        rtt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else if (errno == EINPROGRESS) {
        struct pollfd pfd{s, POLLOUT, 0};
        if (::poll(&pfd, 1, timeout_ms) > 0 && (pfd.revents & POLLOUT)) {
            int so_err = 0; socklen_t len = sizeof(so_err);
            if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                rtt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            }
        }
    }
    ::close(s);
    ::freeaddrinfo(res);
    return rtt;
}

inline std::vector<RankedEndpoint> rank_peryn_global_endpoints() {
    constexpr size_t N = sizeof(PERYN_GLOBAL_ENDPOINTS) / sizeof(PERYN_GLOBAL_ENDPOINTS[0]);
    std::vector<RankedEndpoint> ranked(N);
    std::vector<std::thread> threads;
    threads.reserve(N);
    for (size_t i = 0; i < N; ++i) {
        threads.emplace_back([i, &ranked]() {
            const auto &ep = PERYN_GLOBAL_ENDPOINTS[i];
            double rtt = measure_tcp_rtt_ms(ep.host, ep.port, 1800);
            ranked[i] = RankedEndpoint{ep.region, ep.host, ep.port, rtt};
        });
    }
    for (auto &th : threads) th.join();
    std::sort(ranked.begin(), ranked.end(), [](const RankedEndpoint &a, const RankedEndpoint &b) {
        return a.rtt_ms < b.rtt_ms;
    });
    std::vector<RankedEndpoint> alive;
    for (const auto &r : ranked) {
        if (r.rtt_ms < 9000.0) alive.push_back(r);
    }
    return alive;
}

struct StratumJob {
    std::string job_id;
    std::string header_hex;
    std::string target_hex;
    uint64_t height = 0;
    uint64_t diff = 0;
    uint32_t cert_version = 3;
    uint64_t received_epoch = 0;
};

inline std::string json_get_string(const std::string &line, const std::string &key) {
    std::string pat = "\"" + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return "";
    size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) return "";
    size_t q1 = line.find('"', colon + 1);
    if (q1 == std::string::npos) return "";
    size_t q2 = line.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return line.substr(q1 + 1, q2 - q1 - 1);
}

inline int64_t json_get_int(const std::string &line, const std::string &key, int64_t def_val = -1) {
    std::string pat = "\"" + key + "\"";
    size_t pos = line.find(pat);
    if (pos == std::string::npos) return def_val;
    size_t colon = line.find(':', pos + pat.size());
    if (colon == std::string::npos) return def_val;
    size_t p = colon + 1;
    while (p < line.size() && (line[p] == ' ' || line[p] == '\t')) p++;
    if (p >= line.size() || ((line[p] < '0' || line[p] > '9') && line[p] != '-')) return def_val;
    return std::stoll(line.substr(p));
}

class StratumClient {
    std::vector<RankedEndpoint> endpoints_;
    size_t active_ep_idx_ = 0;
    std::string wallet_;
    std::string worker_;
    std::string password_;
    std::string agent_;

    int sock_ = -1;
    std::mutex send_mtx_;
    std::mutex job_mtx_;
    std::condition_variable job_cv_;

    StratumJob latest_job_;
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<bool> stop_{false};
    std::atomic<uint64_t> accepted_shares_{0};
    std::atomic<uint64_t> rejected_shares_{0};
    std::atomic<uint64_t> submitted_shares_{0};
    std::atomic<uint64_t> next_req_id_{200};

    std::mutex rtt_mtx_;
    std::map<int64_t, std::chrono::steady_clock::time_point> submit_times_;
    std::string last_reject_line_;
    std::thread reader_thread_;

public:
    StratumClient(std::vector<RankedEndpoint> endpoints, std::string wallet, std::string worker,
                  std::string password = "x", std::string agent = "pearl-apex-cuda/5.0")
        : endpoints_(std::move(endpoints)), wallet_(std::move(wallet)),
          worker_(std::move(worker)), password_(std::move(password)), agent_(std::move(agent)) {}

    ~StratumClient() {
        stop_.store(true);
        if (sock_ >= 0) {
            ::shutdown(sock_, SHUT_RDWR);
            ::close(sock_);
            sock_ = -1;
        }
        if (reader_thread_.joinable()) reader_thread_.join();
    }

    const RankedEndpoint &active_endpoint() const { return endpoints_[active_ep_idx_]; }

    bool connect_and_authorize(double timeout_sec = 15.0) {
        if (!open_any_endpoint()) return false;
        reader_thread_ = std::thread(&StratumClient::reader_loop, this);
        send_subscribe_and_auth();

        std::unique_lock<std::mutex> lk(job_mtx_);
        return job_cv_.wait_for(lk, std::chrono::milliseconds(static_cast<int>(timeout_sec * 1000)),
                                [this]() { return job_epoch_.load() > 0; });
    }

    uint64_t current_epoch() const noexcept {
        return job_epoch_.load(std::memory_order_acquire);
    }

    StratumJob get_latest_job() {
        std::lock_guard<std::mutex> lk(job_mtx_);
        return latest_job_;
    }

    uint64_t accepted_shares() const noexcept { return accepted_shares_.load(); }
    uint64_t rejected_shares() const noexcept { return rejected_shares_.load(); }
    uint64_t submitted_shares() const noexcept { return submitted_shares_.load(); }
    std::string last_reject_line() {
        std::lock_guard<std::mutex> lk(rtt_mtx_);
        return last_reject_line_;
    }

    void submit_share_async(const std::string &job_id, const std::string &plain_proof_b64) {
        submitted_shares_.fetch_add(1);
        int64_t req_id = static_cast<int64_t>(next_req_id_.fetch_add(1) + 1);
        {
            std::lock_guard<std::mutex> lk(rtt_mtx_);
            submit_times_[req_id] = std::chrono::steady_clock::now();
        }
        std::thread([this, req_id, job_id, plain_proof_b64]() {
            std::string payload;
            payload.reserve(plain_proof_b64.size() + 256);
            payload += "{\"id\":" + std::to_string(req_id) +
                       ",\"jsonrpc\":\"2.0\",\"method\":\"mining.submit\",\"params\":{\"job_id\":\"" +
                       job_id + "\",\"plain_proof\":\"" + plain_proof_b64 + "\"}}\n";
            const auto &ep = endpoints_[active_ep_idx_];
            std::fprintf(stdout, "\n[Peryn] >>> Submitting share id=%lld (job_id=%s, %.1f KB b64) -> %s:%d...\n",
                         (long long)req_id, job_id.c_str(), plain_proof_b64.size() / 1024.0,
                         ep.host.c_str(), ep.port);
            std::fflush(stdout);
            send_raw(payload);
        }).detach();
    }

private:
    bool open_socket_to(const RankedEndpoint &ep) {
        struct addrinfo hints{}, *res = nullptr;
        hints.ai_family = AF_UNSPEC;
        hints.ai_socktype = SOCK_STREAM;
        std::string port_str = std::to_string(ep.port);
        if (::getaddrinfo(ep.host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) return false;
        int s = -1;
        for (auto *p = res; p != nullptr; p = p->ai_next) {
            s = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
            if (s < 0) continue;
            int one = 1;
            ::setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
            ::setsockopt(s, SOL_SOCKET, SO_KEEPALIVE, &one, sizeof(one));
            if (::connect(s, p->ai_addr, p->ai_addrlen) == 0) break;
            ::close(s);
            s = -1;
        }
        ::freeaddrinfo(res);
        if (s < 0) return false;
        std::lock_guard<std::mutex> lk(send_mtx_);
        if (sock_ >= 0) ::close(sock_);
        sock_ = s;
        return true;
    }

    bool open_any_endpoint() {
        for (size_t attempt = 0; attempt < endpoints_.size(); ++attempt) {
            size_t idx = (active_ep_idx_ + attempt) % endpoints_.size();
            if (open_socket_to(endpoints_[idx])) {
                active_ep_idx_ = idx;
                return true;
            }
        }
        return false;
    }

    bool send_raw(const std::string &msg) {
        std::lock_guard<std::mutex> lk(send_mtx_);
        if (sock_ < 0) return false;
        size_t sent = 0;
        while (sent < msg.size()) {
            ssize_t n = ::send(sock_, msg.data() + sent, msg.size() - sent, 0);
            if (n <= 0) return false;
            sent += static_cast<size_t>(n);
        }
        return true;
    }

    void send_subscribe_and_auth() {
        std::string sub = "{\"id\":1,\"jsonrpc\":\"2.0\",\"method\":\"mining.subscribe\",\"params\":{\"agent\":\"" +
                          agent_ + "\"}}\n";
        std::string auth = "{\"id\":2,\"jsonrpc\":\"2.0\",\"method\":\"mining.authorize\",\"params\":{\"wallet\":\"" +
                           wallet_ + "\",\"worker\":\"" + worker_ + "\",\"password\":\"" + password_ + "\"}}\n";
        send_raw(sub);
        send_raw(auth);
    }

    void handle_line(const std::string &line) {
        std::string method = json_get_string(line, "method");
        if (method == "mining.notify") {
            std::string jid = json_get_string(line, "job_id");
            std::string hdr = json_get_string(line, "header");
            std::string tgt = json_get_string(line, "target");
            int64_t hgt = json_get_int(line, "height", 0);
            int64_t dff = json_get_int(line, "diff", 0);
            int64_t cv  = json_get_int(line, "cert_version", 3);
            if (!jid.empty() && !hdr.empty() && !tgt.empty()) {
                uint64_t ep = job_epoch_.load(std::memory_order_relaxed) + 1;
                {
                    std::lock_guard<std::mutex> lk(job_mtx_);
                    latest_job_.job_id = jid;
                    latest_job_.header_hex = hdr;
                    latest_job_.target_hex = tgt;
                    latest_job_.height = static_cast<uint64_t>(hgt);
                    latest_job_.diff = static_cast<uint64_t>(dff > 0 ? dff : 0);
                    latest_job_.cert_version = static_cast<uint32_t>(cv);
                    latest_job_.received_epoch = ep;
                    job_epoch_.store(ep, std::memory_order_release);
                }
                job_cv_.notify_all();
                std::fprintf(stdout, "[Peryn] New job_id=%s | height=%llu | diff=%llu | V%lld | target=%s...\n",
                             jid.c_str(), (unsigned long long)hgt, (unsigned long long)(dff > 0 ? dff : 0),
                             (long long)cv, tgt.substr(0, 18).c_str());
                std::fflush(stdout);
            }
            return;
        }

        int64_t id = json_get_int(line, "id", -1);
        if (id == 2) {
            bool auth_ok = (line.find("\"result\":true") != std::string::npos ||
                            line.find("\"result\": true") != std::string::npos);
            if (auth_ok) {
                const auto &ep = endpoints_[active_ep_idx_];
                std::fprintf(stdout, "[Peryn] Worker `%s` authorized on %s (%s:%d, %.1f ms RTT)!\n",
                             worker_.c_str(), ep.region.c_str(), ep.host.c_str(), ep.port, ep.rtt_ms);
            } else {
                std::fprintf(stderr, "[Peryn] Authorization busy on %s (%s); failing over to next relay...\n",
                             endpoints_[active_ep_idx_].host.c_str(), line.c_str());
                std::lock_guard<std::mutex> lk(send_mtx_);
                if (sock_ >= 0) ::shutdown(sock_, SHUT_RDWR);
            }
            std::fflush(stdout);
            return;
        }
        if (id >= 200) {
            double rtt_ms = 0.0;
            {
                std::lock_guard<std::mutex> lk(rtt_mtx_);
                auto it = submit_times_.find(id);
                if (it != submit_times_.end()) {
                    rtt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - it->second).count();
                    submit_times_.erase(it);
                }
            }
            bool res_true = (line.find("\"result\":true") != std::string::npos ||
                             line.find("\"result\": true") != std::string::npos);
            bool err_null = (line.find("\"error\":null") != std::string::npos ||
                             line.find("\"error\": null") != std::string::npos ||
                             line.find("\"error\"") == std::string::npos);
            if (res_true && err_null) {
                uint64_t acc = accepted_shares_.fetch_add(1) + 1;
                std::fprintf(stdout, "\n[Peryn] *** SHARE ACCEPTED (id=%lld, result=true, %.1f ms RTT)! Total Accepted=%llu, Rejected=%llu ***\n\n",
                             (long long)id, rtt_ms, (unsigned long long)acc, (unsigned long long)rejected_shares_.load());
            } else {
                {
                    std::lock_guard<std::mutex> lk(rtt_mtx_);
                    last_reject_line_ = line;
                }
                uint64_t rej = rejected_shares_.fetch_add(1) + 1;
                std::fprintf(stdout, "\n[Peryn] !!! SHARE REJECTED (id=%lld, %.1f ms RTT)! Raw: %s (Accepted=%llu, Rejected=%llu)\n\n",
                             (long long)id, rtt_ms, line.c_str(), (unsigned long long)accepted_shares_.load(), (unsigned long long)rej);
            }
            std::fflush(stdout);
        }
    }

    void reader_loop() {
        std::string buf;
        char chunk[8192];
        while (!stop_.load()) {
            ssize_t n = ::recv(sock_, chunk, sizeof(chunk), 0);
            if (n <= 0) {
                if (stop_.load()) break;
                active_ep_idx_ = (active_ep_idx_ + 1) % endpoints_.size();
                const auto &next_ep = endpoints_[active_ep_idx_];
                std::fprintf(stderr, "[Peryn] Connection lost; failing over to %s (%s:%d) in 1s...\n",
                             next_ep.region.c_str(), next_ep.host.c_str(), next_ep.port);
                std::this_thread::sleep_for(std::chrono::seconds(1));
                if (open_any_endpoint()) {
                    buf.clear();
                    send_subscribe_and_auth();
                }
                continue;
            }
            buf.append(chunk, static_cast<size_t>(n));
            size_t nl;
            while ((nl = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) handle_line(line);
            }
        }
    }
};

} // namespace pearl
