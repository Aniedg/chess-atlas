// Input: one player-game per line, starting with 0 (White) or 1 (Black),
// followed by space-separated SAN moves from the initial position.
#include "vendor/chess.hpp"
#include <algorithm>
#include <array>
#include <iostream>
#include <sstream>
#include <stdexcept>

namespace {
using namespace chess;
using Features = std::array<float, 16>;
using Profile = std::array<std::array<float, 785>, 3>;

int distance(int a, int b) {
    return std::max(std::abs(a % 8 - b % 8), std::abs(a / 8 - b / 8));
}

Features describe(const Board& board, Move move, bool black) {
    constexpr int value[] = {1, 3, 3, 5, 9, 0, 0};
    const auto opponent = ~board.sideToMove();
    const int king = board.kingSq(opponent).index();
    const int piece = board.at(move.from()).type();
    const int target = board.at(move.to()).type();
    const int from = move.from().index();
    int to = move.to().index();
    const bool castle = move.typeOf() == Move::CASTLING;
    // The library encodes castling as a king move to the rook's square.
    if (castle) to = from + (to > from ? 2 : -2);

    Features attributes{};
    attributes[piece] = 1;
    attributes[6] = board.isCapture(move);
    attributes[7] = board.givesCheck(move) != CheckType::NO_CHECK;
    attributes[8] = distance(to, king) <= 2;
    attributes[9] = distance(from, king) - distance(to, king);
    attributes[10] = (to / 8 - from / 8) * (black ? -1 : 1);
    attributes[11] = board.isAttacked(Square(to), opponent);
    attributes[12] = board.isAttacked(move.from(), opponent);
    attributes[13] = attributes[6] && value[piece] == value[target];
    attributes[14] = distance(from, to);
    attributes[15] = castle;
    return attributes;
}

void record(Profile& profile, const Board& board, Move played, bool black, int turn) {
    Movelist legal;
    movegen::legalmoves(legal, board);
    if (legal.size() <= 1) return;

    Features baseline{};
    for (auto move : legal) {
        const auto candidate = describe(board, move, black);
        for (size_t i = 0; i < baseline.size(); ++i)
            baseline[i] += candidate[i] / legal.size();
    }
    const auto observed = describe(board, played, black);
    auto& phase = profile[board.occ().count() <= 12 ? 2 : (turn < 20 ? 0 : 1)];
    ++phase[0];
    for (int square = 0; square < 64; ++square) {
        int piece = board.at(Square(square));
        if (piece == 12) continue;
        // Reflect Black's ranks and put friendly pieces in the first six slots.
        const int relative = black ? square ^ 56 : square;
        if (black) piece = (piece + 6) % 12;
        ++phase[1 + relative * 12 + piece];
    }
    for (size_t i = 0; i < observed.size(); ++i)
        phase[769 + i] += observed[i] - baseline[i];
}

Profile replay(std::istream& input) {
    int side;
    if (!(input >> side) || (side != 0 && side != 1))
        throw std::invalid_argument("expected side 0 or 1");

    Board board;
    Profile profile{};
    int ply = 0;
    std::string san;
    while (input >> san) {
        const auto move = uci::parseSan(board, san);
        if (ply % 2 == side && ply >= 16)
            record(profile, board, move, side, ply / 2);
        board.makeMove(move);
        ++ply;
    }
    if (!ply) throw std::invalid_argument("missing moves");
    return profile;
}
} // namespace

int main() {
    static_assert(sizeof(Profile) == 3 * 785 * 4);
    std::string line;
    int row = 0;
    while (std::getline(std::cin, line)) {
        ++row;
        std::istringstream input(line);
        try {
            const auto profile = replay(input);
            std::cout.write(reinterpret_cast<const char*>(&profile), sizeof profile);
            if (!std::cout) return 1;
        } catch (const std::exception& error) {
            std::cerr << "Line " << row << ": " << error.what() << '\n';
            return 1;
        }
    }
}
