"""
Paired Chess960 bot-vs-bot match runner with clear outcomes & verdict.
Usage: py practice/self_practice/match.py
"""
import math
import time
from collections import Counter
import chess
import chess.pgn

import bot_v40 as bot_a
import bot_v44 as bot_b

NAME_A = "v4.0"
NAME_B = "v4.4"
TIME_PER_MOVE = 0.25         # Round 1: 0.25s | Round 2: 0.50s | Round 3: 1.00s
TIME_TOLERANCE = 0.05        # League's 50ms overhead tolerance
MAX_PLIES = 200              # League's 200-ply draw limit
OUT_PGN = "v40_vs_v44.pgn"

# Fixed set of 30 Chess960 positions -> 60 paired games (swapped colors)
POSITIONS = [
    15, 42, 68, 78, 95, 117, 146, 190, 204, 254,
    260, 279, 287, 302, 312, 324, 331, 368, 401, 462,
    491, 492, 516, 520, 521, 589, 591, 658, 696, 822,
]


def reset_bot(mod):
    """Clear all caches and heuristics so every game is independent."""
    if hasattr(mod, "TT"):
        if isinstance(mod.TT, dict):
            mod.TT.clear()
        elif isinstance(mod.TT, list):
            mod.TT[:] = [None] * len(mod.TT)
    if hasattr(mod, "PAWN_CACHE"):
        if isinstance(mod.PAWN_CACHE, dict):
            mod.PAWN_CACHE.clear()
        elif isinstance(mod.PAWN_CACHE, list):
            mod.PAWN_CACHE[:] = [None] * len(mod.PAWN_CACHE)
    if hasattr(mod, "HISTORY"):
        if mod.HISTORY and isinstance(mod.HISTORY[0], list):
            for i in range(len(mod.HISTORY)):
                mod.HISTORY[i] = [0] * len(mod.HISTORY[i])
        else:
            mod.HISTORY[:] = [0] * len(mod.HISTORY)
    if hasattr(mod, "COUNTERMOVE"):
        if mod.COUNTERMOVE and isinstance(mod.COUNTERMOVE[0], list):
            for i in range(len(mod.COUNTERMOVE)):
                mod.COUNTERMOVE[i] = [-1] * len(mod.COUNTERMOVE[i])
        else:
            mod.COUNTERMOVE[:] = [-1] * len(mod.COUNTERMOVE)
    if hasattr(mod, "_gen"):
        mod._gen = 0


def play_game(pos_id, white_mod, black_mod):
    reset_bot(white_mod)
    reset_bot(black_mod)
    board = chess.Board.from_chess960_pos(pos_id)
    start_fen = board.fen()
    termination = "normal"
    max_t = {chess.WHITE: 0.0, chess.BLACK: 0.0}
    hard_limit = TIME_PER_MOVE + TIME_TOLERANCE

    while not board.is_game_over(claim_draw=True):
        if len(board.move_stack) >= MAX_PLIES:
            termination = "200-ply limit"
            break
        turn = board.turn
        mod = white_mod if turn == chess.WHITE else black_mod
        t0 = time.perf_counter()
        mv = mod.get_move(board.copy(), TIME_PER_MOVE)
        dt = time.perf_counter() - t0
        if dt > max_t[turn]:
            max_t[turn] = dt

        if dt > hard_limit:
            res = "0-1" if turn == chess.WHITE else "1-0"
            return res, f"timeout ({dt:.3f}s)", board, start_fen, max_t
        if not isinstance(mv, chess.Move) or mv not in board.legal_moves:
            res = "0-1" if turn == chess.WHITE else "1-0"
            return res, "illegal move", board, start_fen, max_t
        board.push(mv)

    if termination == "200-ply limit":
        res = "1/2-1/2"
    else:
        outcome = board.outcome(claim_draw=True)
        res = outcome.result() if outcome else "1/2-1/2"
        termination = outcome.termination.name.lower().replace("_", " ") if outcome else "draw"
    return res, termination, board, start_fen, max_t


def save_pgn(fh, pos_id, white_name, black_name, res, termination, board, start_fen):
    game = chess.pgn.Game.from_board(board)
    game.headers["Event"] = f"Self-Play ({TIME_PER_MOVE:.2f}s)"
    game.headers["White"] = white_name
    game.headers["Black"] = black_name
    game.headers["Result"] = res
    game.headers["Variant"] = "Chess960"
    game.headers["SetUp"] = "1"
    game.headers["FEN"] = start_fen
    game.headers["Chess960Position"] = str(pos_id)
    game.headers["Termination"] = termination
    print(game, file=fh, end="\n\n")
    fh.flush()


def elo_diff(score, n):
    p = score / n
    if p <= 0.0:
        return -999.0
    if p >= 1.0:
        return 999.0
    return -400.0 * math.log10(1.0 / p - 1.0)


def likelihood_of_superiority(wins, losses, draws):
    """Probability (0-100%) that B is genuinely stronger than A."""
    n = wins + losses + draws
    if n < 2:
        return 50.0
    p = (wins + 0.5 * draws) / n
    var = (wins * (1.0 - p) ** 2 + draws * (0.5 - p) ** 2 + losses * (0.0 - p) ** 2) / n
    if var <= 0.0:
        return 100.0 if p > 0.5 else (0.0 if p < 0.5 else 50.0)
    z = (p - 0.5) / math.sqrt(var / n)
    return 50.0 * (1.0 + math.erf(z / math.sqrt(2.0)))


def print_summary(
    total, wins_b, losses_b, draws,
    bw_pts, bw_n, bb_pts, bb_n,
    max_time_a, max_time_b,
    forfeits_a, forfeits_b,
    terms, elapsed
):
    if total == 0:
        print("\nNo games completed.")
        return

    score_b = wins_b + 0.5 * draws
    score_a = total - score_b
    pct_b = 100.0 * score_b / total
    pct_a = 100.0 * score_a / total
    elo = elo_diff(score_b, total)
    los = likelihood_of_superiority(wins_b, losses_b, draws)

    print("\n" + "=" * 70)
    print(f"FINAL RESULTS: {NAME_B} vs {NAME_A}  ({total} games @ {TIME_PER_MOVE:.2f}s/move, {elapsed:.0f}s)")
    print("=" * 70)
    print(f"  {NAME_B:<6} : {score_b:4.1f} / {total:<3} ({pct_b:5.1f}%)  |  Wins: {wins_b:<3} Losses: {losses_b:<3} Draws: {draws:<3}")
    print(f"  {NAME_A:<6} : {score_a:4.1f} / {total:<3} ({pct_a:5.1f}%)  |  Wins: {losses_b:<3} Losses: {wins_b:<3} Draws: {draws:<3}")
    print(f"  Elo    : {NAME_B} is {elo:+.0f} Elo vs {NAME_A}  (Confidence {NAME_B} > {NAME_A}: {los:.1f}%)")
    if bw_n:
        print(f"  {NAME_B} as White : {bw_pts:.1f} / {bw_n} ({100.0 * bw_pts / bw_n:.1f}%)")
    if bb_n:
        print(f"  {NAME_B} as Black : {bb_pts:.1f} / {bb_n} ({100.0 * bb_pts / bb_n:.1f}%)")

    hard_limit = TIME_PER_MOVE + TIME_TOLERANCE
    print(f"  Max move time : {NAME_A}={max_time_a:.3f}s | {NAME_B}={max_time_b:.3f}s  (limit {hard_limit:.2f}s)")
    term_str = ", ".join(f"{k}: {v}" for k, v in terms.most_common())
    print(f"  Endings       : {term_str}")

    if forfeits_b > 0:
        verdict = f"FAIL / UNSAFE — {NAME_B} had {forfeits_b} timeout/illegal-move forfeit(s)! Fix before submitting."
    elif total < 12:
        verdict = f"TOO EARLY ({total}g) — Let at least 20-30 games finish for a reliable verdict."
    elif los >= 90.0 and pct_b > 50.0:
        verdict = f"CLEAR UPGRADE — {NAME_B} decisively beats {NAME_A}. Promote {NAME_B} to my_bot/bot.py."
    elif los >= 75.0 and pct_b > 50.0:
        verdict = f"LIKELY UPGRADE — {NAME_B} is ahead of {NAME_A}. Keep {NAME_B} (or run more pairs to be sure)."
    elif los <= 10.0 and pct_b < 50.0:
        verdict = f"CLEAR REGRESSION — {NAME_B} is worse than {NAME_A}. Stick with {NAME_A}."
    elif los <= 25.0 and pct_b < 50.0:
        verdict = f"LIKELY REGRESSION — {NAME_B} trails {NAME_A}. Stick with {NAME_A}."
    else:
        verdict = f"EVEN / TOSS-UP — No clear gap between {NAME_B} and {NAME_A} yet."

    print(f"\nVERDICT: {verdict}")
    print(f"PGN saved to: {OUT_PGN}")
    print("=" * 70)


def main():
    wins_b = losses_b = draws = 0
    bw_pts = bb_pts = 0.0
    bw_n = bb_n = 0
    max_time_a = max_time_b = 0.0
    forfeits_a = forfeits_b = 0
    terms = Counter()
    total = 0
    t0 = time.perf_counter()

    print(
        f"Match: {NAME_B} vs {NAME_A} | {len(POSITIONS)} Chess960 positions "
        f"({len(POSITIONS) * 2} games) @ {TIME_PER_MOVE:.2f}s/move"
    )
    print("(Press Ctrl+C anytime to stop early and still see the final verdict)\n")

    with open(OUT_PGN, "w", encoding="utf-8") as fh:
        try:
            for idx, pid in enumerate(POSITIONS, 1):
                pair = (
                    (bot_a, bot_b, NAME_A, NAME_B, False),  # B plays Black
                    (bot_b, bot_a, NAME_B, NAME_A, True),   # B plays White
                )
                for w_mod, b_mod, w_name, b_name, b_is_white in pair:
                    res, term, board, fen, mt = play_game(pid, w_mod, b_mod)
                    save_pgn(fh, pid, w_name, b_name, res, term, board, fen)
                    total += 1
                    moves = (len(board.move_stack) + 1) // 2

                    # Track peak move times per bot
                    if b_is_white:
                        max_time_b = max(max_time_b, mt[chess.WHITE])
                        max_time_a = max(max_time_a, mt[chess.BLACK])
                    else:
                        max_time_a = max(max_time_a, mt[chess.WHITE])
                        max_time_b = max(max_time_b, mt[chess.BLACK])

                    is_forfeit = term.startswith("timeout") or term == "illegal move"
                    terms["timeout" if term.startswith("timeout") else term] += 1

                    if res == "1/2-1/2":
                        draws += 1
                        pts_b = 0.5
                        outcome_txt = "DRAW"
                    elif (res == "1-0" and b_is_white) or (res == "0-1" and not b_is_white):
                        wins_b += 1
                        pts_b = 1.0
                        outcome_txt = f"{NAME_B} WIN"
                        if is_forfeit:
                            forfeits_a += 1
                    else:
                        losses_b += 1
                        pts_b = 0.0
                        outcome_txt = f"{NAME_A} WIN"
                        if is_forfeit:
                            forfeits_b += 1

                    if b_is_white:
                        bw_pts += pts_b
                        bw_n += 1
                    else:
                        bb_pts += pts_b
                        bb_n += 1

                    color_b = "White" if b_is_white else "Black"
                    print(
                        f"  Game {total:02d} (Pos {pid:03d}, {NAME_B}={color_b:<5}): "
                        f"{res:<7} -> {outcome_txt:<10} ({term}, {moves}m)",
                        flush=True,
                    )

                score_b = wins_b + 0.5 * draws
                pct = 100.0 * score_b / total
                elo = elo_diff(score_b, total)
                los = likelihood_of_superiority(wins_b, losses_b, draws)
                print(
                    f"--- After pair {idx:02d}/{len(POSITIONS)} ({total:02d}g): "
                    f"{NAME_B} {score_b:.1f}-{total - score_b:.1f} {NAME_A} "
                    f"({pct:.1f}%, {elo:+.0f} Elo, conf {los:.0f}%) "
                    f"[W:{wins_b} L:{losses_b} D:{draws}] ---\n",
                    flush=True,
                )
        except KeyboardInterrupt:
            print("\nStopped early by user.")

    print_summary(
        total, wins_b, losses_b, draws,
        bw_pts, bw_n, bb_pts, bb_n,
        max_time_a, max_time_b,
        forfeits_a, forfeits_b,
        terms, time.perf_counter() - t0,
    )


if __name__ == "__main__":
    main()