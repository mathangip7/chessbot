"""
Side-by-side speed & depth benchmark for two bot versions.
Usage: py practice/self_practice/bench.py
"""
import time
import chess
import bot_v40 as bot_a
import bot_v44 as bot_b

NAME_A = "v4.0"
NAME_B = "v4.4"
TIME_PER_MOVE = 0.25  # match your league's per-move time limit

# 5 critical middlegame positions from your SF2100 Chess960 suite
CASES = [
    ("Pos302", "qnrkrbbn/pppppppp/8/8/8/8/PPPPPPPP/QNRKRBBN w KQkq - 0 1",
     "O-O-O e5 e4 Ng6 Nc3 c5 Bc4 a6 Qb1 b5 Bd5 Qa7 Ng3 Nh4".split()),
    ("Pos696", "rbqkbnnr/pppppppp/8/8/8/8/PPPPPPPP/RBQKBNNR w KQkq - 0 1",
     "Nf3 d5 d4 Nf6 Ne3 c5 dxc5 Bc6 Ba5+ b6 cxb6 axb6 Bxb6+ Ke8 Bd4 Ng6 Bxf6 gxf6".split()),
    ("Pos68",  "nbbnrkqr/pppppppp/8/8/8/8/PPPPPPPP/NBBNRKQR w KQkq - 0 1",
     "d4 h5 e4 f6 Nc3 b6 Bd2 Ba6+ Ne2 c5 dxc5 Ne6 cxb6 Nxb6 Nb3 Na4 Bc1 Nf4 Bxf4 Bxf4 g3 Bd6 f4 Qe6 Qd4 Nxb2 Qxb2 Qxe4".split()),
    ("Pos491", "qrnkbnrb/pppppppp/8/8/8/8/PPPPPPPP/QRNKBNRB w KQkq - 0 1",
     "d4 g6 Nb3 b6 O-O-O a5 Ne3 d5 Bc3 e6 Qb1 Bc6 g4 Bb5 Bf3 Nd7".split()),
    ("Pos822", "rkbnqbrn/pppppppp/8/8/8/8/PPPPPPPP/RKBNQBRN w KQkq - 0 1",
     "d4 e6 e4 a5 Nc3 a4 Bb5 f5 exf5 a3 Ng3 Be7 bxa3 Nhf7 Bb2 Rf8 d5 Nd6".split()),
]


def reset_bot(mod):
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


def run_one(mod, board):
    """Run get_move() and measure exact completed depth even if the bot lacks _last_depth."""
    reset_bot(mod)
    orig_rs = mod.root_search
    completed = [0]

    def tracked_rs(*args, **kwargs):
        res = orig_rs(*args, **kwargs)
        completed[0] = args[1]  # depth argument
        return res

    mod.root_search = tracked_rs
    try:
        t0 = time.perf_counter()
        mv = mod.get_move(board.copy(), TIME_PER_MOVE)
        dt = time.perf_counter() - t0
    finally:
        mod.root_search = orig_rs

    nodes = getattr(mod, "_nodes", 0)
    nps = int(nodes / dt) if dt > 0 else 0
    return board.san(mv), completed[0], nodes, nps


def main():
    print(f"Benchmark: {NAME_B} vs {NAME_A} ({TIME_PER_MOVE:.2f}s/move)\n")
    print(
        f"{'Pos':<7} | {NAME_A + ' Move':<9} {'D':>2} {'NPS':>7} | "
        f"{NAME_B + ' Move':<9} {'D':>2} {'NPS':>7} | {'Depth':>5} {'Speed':>8}"
    )
    print("-" * 68)

    sum_da = sum_db = 0
    sum_npsa = sum_npsb = 0
    faster_cnt = deeper_cnt = 0

    for name, fen, sans in CASES:
        b = chess.Board(fen, chess960=True)
        for s in sans:
            b.push_san(s)

        ma, da, na, npsa = run_one(bot_a, b)
        mb, db, nb, npsb = run_one(bot_b, b)

        sum_da += da
        sum_db += db
        sum_npsa += npsa
        sum_npsb += npsb

        d_diff = db - da
        pct = ((npsb - npsa) / npsa * 100.0) if npsa else 0.0
        if pct > 0:
            faster_cnt += 1
        if d_diff > 0:
            deeper_cnt += 1

        print(
            f"{name:<7} | {ma:<9} {da:>2} {npsa:>7} | "
            f"{mb:<9} {db:>2} {npsb:>7} | {d_diff:>+5} {pct:>+7.1f}%"
        )

    n = len(CASES)
    avg_da = sum_da / n
    avg_db = sum_db / n
    avg_npsa = sum_npsa / n
    avg_npsb = sum_npsb / n
    overall_pct = ((avg_npsb - avg_npsa) / avg_npsa * 100.0) if avg_npsa else 0.0

    print("-" * 68)
    print(f"Avg Depth : {NAME_A} = {avg_da:.2f}  |  {NAME_B} = {avg_db:.2f}  ({avg_db - avg_da:+.2f} plies)")
    print(f"Avg NPS   : {NAME_A} = {avg_npsa:,.0f}  |  {NAME_B} = {avg_npsb:,.0f}  ({overall_pct:+.1f}%)")
    print(f"Positions : {NAME_B} faster on {faster_cnt}/{n}, deeper on {deeper_cnt}/{n}")

    if overall_pct >= 20.0 or avg_db - avg_da >= 0.4:
        verdict = f"CLEAR IMPROVEMENT — {NAME_B} is meaningfully faster/deeper. Run match.py next."
    elif overall_pct >= 5.0 and avg_db >= avg_da:
        verdict = f"MODEST IMPROVEMENT — {NAME_B} is slightly faster. Run match.py to check Elo."
    elif overall_pct > -5.0 and avg_db >= avg_da:
        verdict = f"NEUTRAL — speed is roughly tied. Only worth keeping if match.py shows Elo gain."
    else:
        verdict = f"REGRESSION — {NAME_B} is slower/shallower than {NAME_A}."

    print(f"\nVERDICT: {verdict}")


if __name__ == "__main__":
    main()