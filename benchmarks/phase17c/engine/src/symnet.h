// Phase 17B folded FP32 AVX2 network and Phase 17C search adapter.
#pragma once
#include "resnet_client.h"

#include <fstream>
#include <immintrin.h>
#include <memory>
#include <vector>

namespace jq::symnet {
inline int minBaseDepth = 1;
inline int minNetDepth = 5;
inline int maxDark = 12;
inline int maxMisses = 48;

#if defined(__AVX2__) && defined(__FMA__)
constexpr int Rows = 10, Cols = 9, Squares = Rows * Cols, Planes = 36, MaxWidth = 36;
using Board = std::array<uint8_t, 103>;

inline void pack(const Board& row, bool mirror, float* planes) {
    constexpr int codes[] = {1,5,4,3,2,6,7,17,21,20,19,18,22,23,8,24};
    constexpr int urn_order[] = {3,2,1,0,4,5};
    constexpr float scales[] = {2,2,2,2,2,5,15};
    bool black = row[90] != 0;
    int dark = 0;
    for (int sq = 0; sq < Squares; ++sq)
        dark += (row[sq] & 15) == 8;
    float context[18] = {};
    for (int side = 0; side < 2; ++side) {
        float total = 0;
        for (int i = 0; i < 6; ++i) {
            int count = row[91 + 6 * (side ^ black) + urn_order[i]];
            context[side * 7 + i] = count / scales[i];
            total += count;
        }
        context[side * 7 + 6] = total / scales[6];
    }
    context[14] = dark / 30.0f;
    context[15] = dark <= 12;
    context[16] = dark <= 8;
    context[17] = dark == 0;

    for (int y = 0; y < Rows; ++y)
        for (int x = 0; x < Cols; ++x) {
            int src = (black ? y : Rows - 1 - y) * Cols + (mirror ? Cols - 1 - x : x);
            int code = row[src] ^ (black ? 16 : 0);
            float* square = planes + (y * Cols + x) * Planes;
            for (int i = 0; i < 16; ++i)
                square[i] = code == codes[i];
            std::copy_n(context, 18, square + 16);
            square[34] = y / 9.0f;
            square[35] = std::abs(x - 4) / 4.0f;
        }
}

inline std::vector<float> read_floats(std::istream& in, size_t size) {
    std::vector<float> values(size);
    in.read(reinterpret_cast<char*>(values.data()), size * sizeof(float));
    if (!in || !std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); }))
        throw std::runtime_error("Short parameter file");
    return values;
}


inline void relu(float* begin, int size) {
    for (int i = 0; i < size; ++i)
        begin[i] = std::max(0.0f, begin[i]);
}

struct Linear {
    int inputs, outputs;
    std::vector<float> weights, bias;
    Linear(std::istream& in, int ci, int co) :
        inputs(ci), outputs(co), weights(read_floats(in, ci * co)), bias(read_floats(in, co)) {}

    void forward(const float* in, float* out) const {
        for (int i = 0; i < outputs; ++i) {
            float value = bias[i];
            for (int j = 0; j < inputs; ++j)
                value += weights[i * inputs + j] * in[j];
            out[i] = value;
        }
    }
};


struct SymmetricConv {
    int inputs, outputs;
    std::vector<float> weights, bias;

    SymmetricConv(std::istream& in, int ci, int co)
        : inputs(ci), outputs(co), weights(read_floats(in, 9 * ci * co)), bias(read_floats(in, co)) {
        const int size = ci * co;
        for (int y = 0; y < 3; ++y) {
            const auto left = weights.begin() + 3 * y * size;
            if (!std::equal(left, left + size, left + 2 * size))
                throw std::runtime_error("Asymmetric folded kernel");
        }
    }

    void forward(const float* input, float* output) const {
        constexpr int PaddedSquares = (Squares + 3) / 4 * 4;
        const int columns = 6 * inputs;
        alignas(32) float patches[PaddedSquares * 6 * MaxWidth];
        const float missing[MaxWidth] = {};
        for (int y = 0; y < Rows; ++y) {
            for (int x = 0; x < Cols; ++x) {
                float* patch = patches + (y * Cols + x) * columns;
                for (int ky = 0; ky < 3; ++ky) {
                    const int iy = y + ky - 1;
                    const float* center = iy >= 0 && iy < Rows
                        ? input + (iy * Cols + x) * inputs : missing;
                    const float* left = center != missing && x > 0 ? center - inputs : missing;
                    const float* right = center != missing && x + 1 < Cols ? center + inputs : missing;
                    for (int ch = 0; ch < inputs; ++ch)
                        patch[ch] = left[ch] + right[ch];
                    std::copy_n(center, inputs, patch + inputs);
                    patch += 2 * inputs;
                }
            }
        }
        for (int sq = 0; sq < Squares; sq += 4) {
            const float* patch[4];
            for (int lane = 0; lane < 4; ++lane)
                patch[lane] = patches + std::min(sq + lane, Squares - 1) * columns;
            for (int ch = 0; ch < outputs; ch += 8) {
                const __m256 offset = _mm256_loadu_ps(bias.data() + ch);
                __m256 sum[4] = {offset, offset, offset, offset};
                for (int ky = 0; ky < 3; ++ky) {
                    const float* weight = weights.data() + ky * 3 * inputs * outputs + ch;
                    for (int col = 0; col < 2 * inputs; ++col) {
                        const __m256 w = _mm256_loadu_ps(weight + col * outputs);
                        for (int lane = 0; lane < 4; ++lane) {
                            const __m256 v = _mm256_set1_ps(patch[lane][ky * 2 * inputs + col]);
                            sum[lane] = _mm256_fmadd_ps(v, w, sum[lane]);
                        }
                    }
                }
                for (int lane = 0; lane < std::min(4, Squares - sq); ++lane)
                    _mm256_storeu_ps(output + (sq + lane) * outputs + ch, sum[lane]);
            }
        }
    }
};

struct SymmetricBlock {
    SymmetricConv first, second;

    SymmetricBlock(std::istream& in, int width)
        : first(in, width, width), second(in, width, width) {}
};

struct SymmetricModel {
    int width;
    SymmetricConv stem;
    std::vector<SymmetricBlock> blocks;
    Linear hidden, head;
    std::array<float, Squares * Planes> planes;
    std::array<float, Squares * MaxWidth> state, one, two;

    static std::vector<SymmetricBlock> load_blocks(std::istream& in, int width, int depth) {
        std::vector<SymmetricBlock> result;
        for (int i = 0; i < depth; ++i)
            result.emplace_back(in, width);
        return result;
    }

    SymmetricModel(std::istream& in, int width, int depth)
        : width(width), stem(in, Planes, width), blocks(load_blocks(in, width, depth)),
          hidden(in, width * 2, 32), head(in, 32, 1) {}

    float eval(const Board& board, bool mirror) {
        pack(board, mirror, planes.data());
        stem.forward(planes.data(), state.data());
        relu(state.data(), Squares * width);
        for (const auto& block : blocks) {
            block.first.forward(state.data(), one.data());
            relu(one.data(), Squares * width);
            block.second.forward(one.data(), two.data());
            for (int i = 0; i < Squares * width; ++i)
                state[i] += two[i];
        }
        float pooled[2 * MaxWidth] = {};
        std::copy_n(state.data() + (Cols / 2) * width, width, pooled + width);
        for (int y = 0; y < Rows; ++y) {
            const float* row = state.data() + y * Cols * width;
            for (int x = 0; x < Cols / 2; ++x) {
                const float* left = row + x * width;
                const float* right = row + (Cols - 1 - x) * width;
                for (int ch = 0; ch < width; ++ch) {
                    pooled[ch] += left[ch] + right[ch];
                    pooled[width + ch] = std::max({pooled[width + ch], left[ch], right[ch]});
                }
            }
            const float* center = row + (Cols / 2) * width;
            for (int ch = 0; ch < width; ++ch) {
                pooled[ch] += center[ch];
                pooled[width + ch] = std::max(pooled[width + ch], center[ch]);
            }
        }
        for (int ch = 0; ch < width; ++ch)
            pooled[ch] /= Squares;
        float mid[32], result;
        hidden.forward(pooled, mid);
        relu(mid, 32);
        head.forward(mid, &result);
        return 400.0f * result;
    }
};

inline std::unique_ptr<SymmetricModel> model;

inline void load(const std::string& path) {
    if (path.empty() || path == "<empty>") {
        model.reset();
        return;
    }
    std::ifstream stream(path, std::ios::binary | std::ios::ate);
    const auto size = stream.tellg();
    const auto bytes = [](int width, int depth) {
        return std::streamoff(sizeof(float) *
            (9 * Planes * width + width + depth * 2 * (9 * width * width + width) +
             2 * width * 32 + 32 + 32 + 1));
    };
    const bool compact = size == bytes(24, 2);
    if (!compact && size != bytes(32, 4))
        throw std::runtime_error("Expected a Phase 17B 2x24 or 4x32 folded model");
    stream.seekg(0);
    auto loaded = std::make_unique<SymmetricModel>(stream, compact ? 24 : 32, compact ? 2 : 4);
    if (stream.peek() != EOF)
        throw std::runtime_error("Trailing Phase 17B parameters");
    model = std::move(loaded);
}

inline float delta(const Position& pos) {
    Board board;
    static_assert(NUM_SQ == 90 && sizeof pos.urn == 12);
    std::copy_n(pos.board, NUM_SQ, board.begin());
    board[90] = pos.stm;
    std::memcpy(board.data() + 91, pos.urn, sizeof pos.urn);
    return model->eval(board, false);
}

inline bool loaded() { return bool(model); }
#else
inline bool loaded() { return false; }
inline float delta(const Position&) { throw std::runtime_error("SymResNet requires AVX2 and FMA"); }
inline void load(const std::string&) { throw std::runtime_error("SymResNet requires AVX2 and FMA"); }
#endif

inline double symmetric(Value base, const Position& pos, const hnn::Acc& acc) {
    return (int(base) + int(hnn::evaluate_mirrored(pos, acc, base))) * 0.5;
}

inline Value score(double cp) {
    return Value(std::lround(std::clamp(cp, 1.0 - VALUE_KNOWN_WIN, VALUE_KNOWN_WIN - 1.0)));
}

struct Cache {
    struct Entry {
        uint64_t key = 0;
        float residual = 0;
        Value value = VALUE_NONE;
        int16_t noCapture = 0;
    };
    std::array<Entry, 16384> slots{};
    int calls = 0;
    uint64_t hits = 0, capped = 0;

    void reset_decision() { calls = 0; hits = capped = 0; }
    Entry& slot(uint64_t key) { return slots[key & (slots.size() - 1)]; }
};
}  // namespace jq::symnet
