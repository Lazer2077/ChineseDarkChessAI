#pragma once
#include <array>
#include <cstdint>
namespace jq {
inline constexpr std::array<uint64_t, 5> B128_TT_SALTS = {
    0, 0x6b17a10000000000ULL, 0x81e9320000000000ULL, 0xf2514c0000000000ULL, 0x37bcdd0000000000ULL
};
}
