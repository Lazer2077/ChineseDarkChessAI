// Local Phase 16A inference protocol. The board and pools are the current
// observer's Position, including only the search branch's hypothesized reveals.
#pragma once
#include "nnue.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>

namespace jq::resnet {
inline std::string socketPath;
inline int minDepth = 3;
inline int maxDark = 32;

inline int mirror_square(int square) {
    return make_sq(8 - file_of(square), rank_of(square));
}

inline Value mirrored_a256(const Position& pos) {
    // Only fields read by the A256 refresh and forward pass are needed.
    static thread_local Position mirrored;
    static thread_local hnn::Acc acc;
    mirrored.stm = pos.stm;
    mirrored.noCapture = pos.noCapture;
    for (int c = 0; c < 2; ++c) {
        mirrored.kingSq[c] = mirror_square(pos.kingSq[c]);
        mirrored.darkCount[c] = pos.darkCount[c];
        mirrored.pcount[c] = pos.pcount[c];
        std::memcpy(mirrored.urn[c], pos.urn[c], sizeof pos.urn[c]);
        for (int i = 0; i < pos.pcount[c]; ++i) {
            const int square = pos.plist[c][i];
            const int reflected = mirror_square(square);
            mirrored.plist[c][i] = reflected;
            mirrored.board[reflected] = pos.board[square];
        }
    }
    hnn::refresh(mirrored, acc);
    return hnn::evaluate(acc, pos.stm);
}

inline Value mix(Value jqt1, float resnet) {
    const auto sigmoid = [](double value) { return 1.0 / (1.0 + std::exp(-value / 400.0)); };
    const double p = std::clamp(0.40 * sigmoid(jqt1) + 0.60 * sigmoid(resnet), 1e-12, 1.0 - 1e-12);
    return Value(std::lround(400.0 * std::log(p / (1.0 - p))));
}

class Client {
public:
    Client() = default;
    Client(const Client&) = delete;
    Client& operator=(const Client&) = delete;
    ~Client() { close_socket(); }

    void open_socket() {
        close_socket();
        sockaddr_un address{};
        address.sun_family = AF_UNIX;
        if (socketPath.empty() || socketPath.size() >= sizeof address.sun_path)
            throw std::runtime_error("DualMode=11 requires a valid ResNetSocket");
        std::memcpy(address.sun_path, socketPath.c_str(), socketPath.size() + 1);
        fd = socket(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0);
        if (fd < 0) fail("socket");
        const timeval timeout{10, 0};
        if (setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof timeout) < 0 ||
            setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof timeout) < 0 ||
            connect(fd, reinterpret_cast<const sockaddr*>(&address), sizeof address) < 0)
            fail("connect");
    }

    void close_socket() {
        if (fd >= 0) close(fd);
        fd = -1;
    }

    float evaluate(const Position& pos, Value base, Value reflectedBase) {
        static_assert(std::endian::native == std::endian::little);
        using Clock = std::chrono::steady_clock;
        const auto start = Clock::now();
        std::array<uint8_t, 111> request{};
        for (int square = 0; square < NUM_SQ; ++square)
            request[square] = pos.board[square];
        request[90] = pos.stm;
        std::memcpy(request.data() + 91, pos.urn, sizeof pos.urn);
        const int32_t pair[] = {base, reflectedBase};
        std::memcpy(request.data() + 103, pair, sizeof pair);
        transfer(request.data(), request.size(), true);
        std::array<uint8_t, 20> reply{};
        transfer(reply.data(), reply.size(), false);
        float cp;
        uint64_t batchShareNs, serviceShareNs;
        std::memcpy(&cp, reply.data(), sizeof cp);
        std::memcpy(&batchShareNs, reply.data() + sizeof cp, sizeof batchShareNs);
        std::memcpy(&serviceShareNs, reply.data() + sizeof cp + sizeof batchShareNs, sizeof serviceShareNs);
        if (!std::isfinite(cp) || std::abs(cp) > VALUE_INFINITE ||
            batchShareNs > 10'000'000'000ULL || serviceShareNs > 10'000'000'000ULL)
            throw std::runtime_error("invalid ResNet reply");
        ++calls;
        gpuNs += batchShareNs;
        serviceCpuNs += serviceShareNs;
        waitNs += std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start).count();
        return cp;
    }

    uint64_t calls = 0, gpuNs = 0, serviceCpuNs = 0, waitNs = 0;

private:
    int fd = -1;
    [[noreturn]] void fail(const char* operation) {
        const std::string message = std::string("ResNet ") + operation + ": " + std::strerror(errno);
        close_socket();
        throw std::runtime_error(message);
    }

    void transfer(uint8_t* bytes, size_t count, bool write) {
        while (count) {
            const ssize_t n = write ? send(fd, bytes, count, MSG_NOSIGNAL) : recv(fd, bytes, count, 0);
            if (n < 0 && errno == EINTR) continue;
            if (n == 0) errno = ECONNRESET;
            if (n <= 0) fail(write ? "send" : "receive");
            bytes += n;
            count -= size_t(n);
        }
    }
};
}  // namespace jq::resnet
