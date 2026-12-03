#pragma once

#include "bitboard.h"
#include "position.h"

#include <array>
#include <cstdlib>

namespace jq::jqt1 {

constexpr int DIMS = 91521;
constexpr int WIDTH = 256;

struct Active {
    // Each of at most 30 non-king pieces attacks at most eight occupied targets.
    std::array<std::array<int, 30 * 8>, 2> ids;
    int count[2] = {};
};

inline Bitboard attacks(Color color, PieceType role, bool dark, int square, Bitboard occ, bool geometry) {
    using namespace BB;
    switch (role) {
        case ROOK:
        case CANNON: {
            Bitboard targets = 0;
            for (int d = 0; d < 4; ++d) {
                if (geometry) {
                    targets |= Ray[square][d] & ~(role == CANNON && OrthoNb[square][d] >= 0
                                                    ? sq_bb(OrthoNb[square][d]) : Bitboard(0));
                } else if (role == ROOK) {
                    const int to = first_blocker(square, d, occ);
                    if (to >= 0) targets |= sq_bb(to);
                } else {
                    int first, second;
                    blockers(square, d, occ, first, second);
                    if (second >= 0) targets |= sq_bb(second);
                }
            }
            return targets;
        }
        case HORSE: return horse_attacks(square, occ);
        case ELEPHANT: return elephant_attacks(square, occ) & (dark ? Half[color] : ~Bitboard(0));
        case ADVISOR: return AdvTo[square] & (dark ? Palace[color] : ~Bitboard(0));
        case SOLDIER: return SoldierTo[color][square];
        default: return 0;
    }
}

// Rank each victim within the valid victim codes for (attacker, from, to).
struct Entry {
    uint32_t first = 0;
    uint16_t victims = 0;
};
using Table = Entry[14][NUM_SQ][NUM_SQ];

inline const Table& index() {
    struct Index {
        Table rows{};
        Index() {
            Bitboard geometry[14][NUM_SQ];
            PieceType role[14][NUM_SQ];
            for (int code = 0; code < 14; ++code)
                for (int s = 0; s < NUM_SQ; ++s) {
                    const Color c = Color(code / 7);
                    const bool dark = code % 7 == 6;
                    role[code][s] = dark ? PieceType(T.darkRole[c][s]) : PieceType(ROOK + code % 7);
                    geometry[code][s] = attacks(c, role[code][s], dark, s, 0, true);
                }

            unsigned next = 0;
            for (int a = 0; a < 14; ++a)
                for (int from = 0; from < NUM_SQ; ++from) {
                    Bitboard targets = geometry[a][from];
                    while (targets) {
                        const int to = pop_lsb(targets);
                        Entry& entry = rows[a][from][to];
                        entry.first = next;
                        for (int v = 0; v < 14; ++v) {
                            if (role[v][to] == NO_TYPE) continue;
                            if (role[a][from] == role[v][to] && role[a][from] != HORSE &&
                                from < to && test(geometry[v][to], from)) continue;
                            entry.victims |= uint16_t(1u << v);
                            ++next;
                        }
                    }
                }
            if (next != DIMS) std::abort();
        }
    };
    static const Index table;
    return table.rows;
}

inline int orient(int s, Color perspective, bool mirror) {
    const int r = rank_of(s), f = file_of(s);
    return (perspective == RED ? r : 9 - r) * 9 + (mirror ? 8 - f : f);
}

inline Active active(const Position& pos) {
    const Table& entries = index();
    Active result;
    const bool mirror[2] = {file_of(pos.kingSq[RED]) > 4, file_of(pos.kingSq[BLACK]) > 4};
    const Bitboard occupied = pos.pieces();
    const Bitboard nonKings = occupied & ~(sq_bb(pos.kingSq[RED]) | sq_bb(pos.kingSq[BLACK]));
    Bitboard pieces = nonKings;
    while (pieces) {
        const int from = pop_lsb(pieces);
        const Piece attacker = pos.board[from];
        const Color color = color_of(attacker);
        const int kind = type_of(attacker) - ROOK;
        const PieceType role = pos.role(from);
        const Entry* rows[2];
        for (int p = 0; p < 2; ++p)
            rows[p] = entries[kind + (color == p ? 0 : 7)][orient(from, Color(p), mirror[p])];

        Bitboard targets = attacks(color, role, type_of(attacker) == DARK, from, occupied, false) & nonKings;
        while (targets) {
            const int to = pop_lsb(targets);
            const Piece victim = pos.board[to];
            for (int p = 0; p < 2; ++p) {
                const Entry entry = rows[p][orient(to, Color(p), mirror[p])];
                const unsigned bit = 1u << (type_of(victim) - ROOK + (color_of(victim) == p ? 0 : 7));
                if (entry.victims & bit)
                    result.ids[p][result.count[p]++] = int(entry.first) + __builtin_popcount(entry.victims & (bit - 1));
            }
        }
    }
    return result;
}

}  // namespace jq::jqt1
