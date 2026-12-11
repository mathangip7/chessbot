"""
Chessbot League 2026 - bot.py

Negamax + alpha-beta, iterative deepening, transposition table,
MVV-LVA / killer / history move ordering, quiescence search,
and a tapered evaluation (material, piece-square tables, pawn structure,
king safety, mobility, rook files, bishop pair, endgame mop-up).

All rules come from python-chess (legal_moves, push, pop), nothing is hard-coded.
"""
import gc
import time
import chess

gc.disable()  # no reference cycles here; avoids random garbage-collection pauses mid-move

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
INF = 10 ** 6
MATE = 100000
MAX_PLY = 64

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
PV = [0, 100, 320, 330, 500, 900, 0]          # piece values
PHASE_W = [0, 0, 1, 1, 2, 4, 0]               # game-phase weights (max 24)
# attacker value for MVV-LVA (king is the "most valuable" attacker)
ATT = [0, 100, 320, 330, 500, 900, 10000]

EXACT, LOWER, UPPER = 0, 1, 2

# ----------------------------------------------------------------------------
# Piece-square tables (written from White's view, rank 8 first, a-file first)
# ----------------------------------------------------------------------------
_P = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 10, 25, 25, 10, 5, 5,
    0, 0, 0, 20, 20, 0, 0, 0,
    5, -5, -10, 0, 0, -10, -5, 5,
    5, 10, 10, -20, -20, 10, 10, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
_P_EG = [
    0, 0, 0, 0, 0, 0, 0, 0,
    80, 80, 80, 80, 80, 80, 80, 80,
    50, 50, 50, 50, 50, 50, 50, 50,
    30, 30, 30, 30, 30, 30, 30, 30,
    20, 20, 20, 20, 20, 20, 20, 20,
    10, 10, 10, 10, 10, 10, 10, 10,
    5, 5, 5, 5, 5, 5, 5, 5,
    0, 0, 0, 0, 0, 0, 0, 0,
]
_N = [
    -50, -40, -30, -30, -30, -30, -40, -50,
    -40, -20, 0, 0, 0, 0, -20, -40,
    -30, 0, 10, 15, 15, 10, 0, -30,
    -30, 5, 15, 20, 20, 15, 5, -30,
    -30, 0, 15, 20, 20, 15, 0, -30,
    -30, 5, 10, 15, 15, 10, 5, -30,
    -40, -20, 0, 5, 5, 0, -20, -40,
    -50, -40, -30, -30, -30, -30, -40, -50,
]
_B = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 10, 10, 5, 0, -10,
    -10, 5, 5, 10, 10, 5, 5, -10,
    -10, 0, 10, 10, 10, 10, 0, -10,
    -10, 10, 10, 10, 10, 10, 10, -10,
    -10, 5, 0, 0, 0, 0, 5, -10,
    -20, -10, -10, -10, -10, -10, -10, -20,
]
_R = [
    0, 0, 0, 0, 0, 0, 0, 0,
    5, 10, 10, 10, 10, 10, 10, 5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    -5, 0, 0, 0, 0, 0, 0, -5,
    0, 0, 0, 5, 5, 0, 0, 0,
]
_Q = [
    -20, -10, -10, -5, -5, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 0, 5, 5, 5, 5, 0, -10,
    -5, 0, 5, 5, 5, 5, 0, -5,
    0, 0, 5, 5, 5, 5, 0, -5,
    -10, 5, 5, 5, 5, 5, 0, -10,
    -10, 0, 5, 0, 0, 0, 0, -10,
    -20, -10, -10, -5, -5, -10, -10, -20,
]
_K_MG = [
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -20, -30, -30, -40, -40, -30, -30, -20,
    -10, -20, -20, -20, -20, -20, -20, -10,
    10, 10, -5, -5, -5, -5, 10, 10,
    15, 20, 5, -5, -5, 5, 20, 15,
]
_K_EG = [
    -50, -40, -30, -20, -20, -30, -40, -50,
    -30, -20, -10, 0, 0, -10, -20, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 30, 40, 40, 30, -10, -30,
    -30, -10, 20, 30, 30, 20, -10, -30,
    -30, -30, 0, 0, 0, 0, -30, -30,
    -50, -30, -30, -30, -30, -30, -30, -50,
]

# Tables per colour, including material: T_MG[color][piece_type][square]
T_MG = {chess.WHITE: [None] * 7, chess.BLACK: [None] * 7}
T_EG = {chess.WHITE: [None] * 7, chess.BLACK: [None] * 7}


def _build_tables():
    raw_mg = {PAWN: _P, KNIGHT: _N, BISHOP: _B, ROOK: _R, QUEEN: _Q, KING: _K_MG}
    raw_eg = {PAWN: _P_EG, KNIGHT: _N, BISHOP: _B, ROOK: _R, QUEEN: _Q, KING: _K_EG}
    for pt in range(1, 7):
        for sq in range(64):
            # white square sq reads row-flipped index; black reads sq directly
            T_MG[chess.WHITE][pt] = T_MG[chess.WHITE][pt] or [0] * 64
            T_MG[chess.BLACK][pt] = T_MG[chess.BLACK][pt] or [0] * 64
            T_EG[chess.WHITE][pt] = T_EG[chess.WHITE][pt] or [0] * 64
            T_EG[chess.BLACK][pt] = T_EG[chess.BLACK][pt] or [0] * 64
            T_MG[chess.WHITE][pt][sq] = PV[pt] + raw_mg[pt][sq ^ 56]
            T_MG[chess.BLACK][pt][sq] = PV[pt] + raw_mg[pt][sq]
            T_EG[chess.WHITE][pt][sq] = PV[pt] + raw_eg[pt][sq ^ 56]
            T_EG[chess.BLACK][pt][sq] = PV[pt] + raw_eg[pt][sq]


_build_tables()

# ----------------------------------------------------------------------------
# Masks for pawn structure / king safety
# ----------------------------------------------------------------------------
FILE_MASK = [chess.BB_FILES[f] for f in range(8)]
ADJ_MASK = [
    (FILE_MASK[f - 1] if f > 0 else 0) | (FILE_MASK[f + 1] if f < 7 else 0)
    for f in range(8)
]
PASSED_MASK = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
SHIELD_MASK = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
CMD = [0] * 64  # centre manhattan distance


def _build_masks():
    for sq in range(64):
        f, r = sq & 7, sq >> 3
        files = FILE_MASK[f] | ADJ_MASK[f]
        wm = bm = sm_w = sm_b = 0
        for rr in range(8):
            rank_bb = chess.BB_RANKS[rr]
            if rr > r:
                wm |= files & rank_bb
            if rr < r:
                bm |= files & rank_bb
            if r + 1 <= rr <= r + 2:
                sm_w |= files & rank_bb
            if r - 2 <= rr <= r - 1:
                sm_b |= files & rank_bb
        PASSED_MASK[chess.WHITE][sq] = wm
        PASSED_MASK[chess.BLACK][sq] = bm
        SHIELD_MASK[chess.WHITE][sq] = sm_w
        SHIELD_MASK[chess.BLACK][sq] = sm_b
        CMD[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)


_build_masks()

PASS_MG = [0, 5, 10, 20, 35, 60, 100, 0]
PASS_EG = [0, 10, 20, 40, 70, 120, 200, 0]
MOB_BASE = [0, 0, 4, 5, 6, 10, 0]
MOB_W = [0, 0, 4, 3, 2, 1, 0]

# ----------------------------------------------------------------------------
# Evaluation (returns centipawns from the side-to-move's point of view)
# ----------------------------------------------------------------------------
COLORS = (chess.WHITE, chess.BLACK)


PAWN_CACHE = {}
PAWN_CACHE_MAX = 60000
_KN = chess.BB_KNIGHT_ATTACKS
_DA, _DM = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
_RA, _RM = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
_FA, _FM = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS


def _pawn_terms(wp, bp):
    """Pawn PST + structure for both sides (White's point of view).
    Depends only on where the pawns are, so it is cached by pawn placement."""
    mg = 0
    eg = 0
    for color, own_p, enemy_p in ((chess.WHITE, wp, bp), (chess.BLACK, bp, wp)):
        tmg = T_MG[color][1]
        teg = T_EG[color][1]
        passed = PASSED_MASK[color]
        smg = 0
        seg = 0
        bb = own_p
        while bb:
            lsb = bb & -bb
            sq = lsb.bit_length() - 1
            bb ^= lsb
            smg += tmg[sq]
            seg += teg[sq]
            f = sq & 7
            if not (own_p & ADJ_MASK[f]):
                smg -= 10
                seg -= 15
            if (own_p & FILE_MASK[f]).bit_count() > 1:
                smg -= 8
                seg -= 12
            if not (enemy_p & passed[sq]):
                rk = (sq >> 3) if color else 7 - (sq >> 3)
                smg += PASS_MG[rk]
                seg += PASS_EG[rk]
        if color:
            mg += smg
            eg += seg
        else:
            mg -= smg
            eg -= seg
    return mg, eg


def evaluate(board):
    pawns = board.pawns
    knights, bishops, rooks, queens = board.knights, board.bishops, board.rooks, board.queens

    # Cheap dead-draw check: nothing but kings and at most one minor piece.
    if not (pawns | rooks | queens) and (knights | bishops).bit_count() <= 1:
        return 0

    occ = board.occupied
    occ_co = board.occupied_co
    wp = pawns & occ_co[True]
    bp = pawns & occ_co[False]
    key = (wp, bp)
    pt = PAWN_CACHE.get(key)
    if pt is None:
        pt = _pawn_terms(wp, bp)
        if len(PAWN_CACHE) < PAWN_CACHE_MAX:
            PAWN_CACHE[key] = pt
    mg, eg = pt
    phase = 0
    mat = [bp.bit_count() * 100, wp.bit_count() * 100]  # [black, white]
    kings = board.kings
    king_sq = [None, None]

    for color in COLORS:
        own = occ_co[color]
        not_own = ~own
        own_p = wp if color else bp
        enemy_p = bp if color else wp
        tmg = T_MG[color]
        teg = T_EG[color]
        smg = 0
        seg = 0
        m = 0

        for pt in (2, 3, 4, 5):
            bb = (knights, bishops, rooks, queens)[pt - 2] & own
            if pt == 3 and bb.bit_count() >= 2:
                smg += 30
                seg += 40
            t_mg = tmg[pt]
            t_eg = teg[pt]
            base = MOB_BASE[pt]
            w = MOB_W[pt]
            pv = PV[pt]
            ph = PHASE_W[pt]
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                bb ^= lsb
                smg += t_mg[sq]
                seg += t_eg[sq]
                m += pv
                phase += ph
                if pt == 2:
                    att = _KN[sq]
                elif pt == 3:
                    att = _DA[sq][_DM[sq] & occ]
                elif pt == 4:
                    att = _RA[sq][_RM[sq] & occ] | _FA[sq][_FM[sq] & occ]
                else:
                    att = (_DA[sq][_DM[sq] & occ] | _RA[sq][_RM[sq] & occ]
                           | _FA[sq][_FM[sq] & occ])
                mob = ((att & not_own).bit_count() - base) * w
                smg += mob
                seg += mob
                if pt == 4:
                    f = sq & 7
                    if not (own_p & FILE_MASK[f]):
                        if not (enemy_p & FILE_MASK[f]):
                            smg += 15
                            seg += 10
                        else:
                            smg += 8
                            seg += 5

        # --- king: PST + pawn shield + open file
        kb = kings & own
        if kb:
            ksq = kb.bit_length() - 1
            king_sq[color] = ksq
            smg += tmg[6][ksq]
            seg += teg[6][ksq]
            smg += 8 * (own_p & SHIELD_MASK[color][ksq]).bit_count()
            if not (own_p & FILE_MASK[ksq & 7]):
                smg -= 15

        if color:
            mg += smg
            eg += seg
        else:
            mg -= smg
            eg -= seg
        mat[color] += m

    if phase > 24:
        phase = 24
    score = (mg * phase + eg * (24 - phase)) // 24

    # --- endgame mop-up: drive the losing king to the edge, bring own king close
    if phase <= 8:
        diff = mat[1] - mat[0]
        wk, bk = king_sq[1], king_sq[0]
        if wk is not None and bk is not None and (diff > 250 or diff < -250):
            dist = abs((wk & 7) - (bk & 7)) + abs((wk >> 3) - (bk >> 3))
            if diff > 0:
                score += 6 * CMD[bk] + 4 * (14 - dist)
            else:
                score -= 6 * CMD[wk] + 4 * (14 - dist)

    return (score + 10) if board.turn else (-score + 10)


# ----------------------------------------------------------------------------
# Search state
# ----------------------------------------------------------------------------
class Timeout(Exception):
    pass


TT = {}
TT_MAX = 120000
KILLERS = [[None, None] for _ in range(MAX_PLY + 4)]
HISTORY = [0] * 4096
_deadline = 0.0
_nodes = 0


def _tick():
    global _nodes
    _nodes += 1
    if (_nodes & 63) == 0 and time.perf_counter() > _deadline:
        raise Timeout()


def _key(board):
    return hash(board._transposition_key())


def _victim_value(board, move):
    pt = board.piece_type_at(move.to_square)
    return PV[pt] if pt else 100  # en passant -> pawn


def order_moves(board, moves, tt_move, ply):
    """Sort: TT move, captures (MVV-LVA), promotions, killers, history.
    Returns (moves, quiet_flags) in the same order."""
    k1, k2 = KILLERS[ply]
    tt_code = -1
    if tt_move is not None:
        tt_code = tt_move.from_square * 64 + tt_move.to_square + (tt_move.promotion or 0) * 4096
    enemy = board.occupied_co[not board.turn]
    ep = board.ep_square
    pawns = board.pawns
    ptat = board.piece_type_at
    hist = HISTORY
    scored = []
    for m in moves:
        fr = m.from_square
        to = m.to_square
        code = fr * 64 + to
        promo = m.promotion
        if promo:
            if code + promo * 4096 == tt_code:
                s = 10 ** 8
            elif (enemy >> to) & 1:
                s = 10 ** 6 + 10 * PV[ptat(to)] - ATT[1]
            else:
                s = 9 * 10 ** 5 + PV[promo]
            scored.append((s, m, False))
            continue
        if code == tt_code:
            scored.append((10 ** 8, m, (enemy >> to) & 1 == 0))
        elif (enemy >> to) & 1:
            s = 10 ** 6 + 10 * PV[ptat(to)] - ATT[ptat(fr)]
            scored.append((s, m, False))
        elif to == ep and (pawns >> fr) & 1:
            scored.append((10 ** 6 + 1000 - 100, m, False))
        elif code == k1:
            scored.append((8 * 10 ** 5, m, True))
        elif code == k2:
            scored.append((7 * 10 ** 5, m, True))
        else:
            scored.append((hist[code], m, True))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored], [x[2] for x in scored]


# ----------------------------------------------------------------------------
# Quiescence search: only captures at the leaves
# ----------------------------------------------------------------------------
def quiesce(board, alpha, beta, ply, qd):
    _tick()

    if board.is_check():
        # In check there is no "stand pat": every legal evasion must be searched.
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply            # checkmate
        if qd >= 12 or ply >= MAX_PLY:
            return evaluate(board)
        scored = []
        for m in moves:
            if m.promotion:
                scored.append((900000 + PV[m.promotion], m))
            elif board.is_capture(m):
                scored.append((100000 + 10 * _victim_value(board, m) - ATT[board.piece_type_at(m.from_square)], m))
            else:
                scored.append((0, m))
        scored.sort(key=lambda x: x[0], reverse=True)
        for _, m in scored:
            board.push(m)
            score = -quiesce(board, -beta, -alpha, ply + 1, qd + 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    stand = evaluate(board)
    if stand >= beta:
        return beta
    if stand > alpha:
        alpha = stand
    if qd >= 8 or ply >= MAX_PLY:
        return alpha

    caps = []
    enemy_color = not board.turn
    for m in board.generate_legal_captures():
        v = _victim_value(board, m)
        if stand + v + 200 < alpha and not m.promotion:  # delta pruning
            continue
        att = board.piece_type_at(m.from_square)
        # bad-capture pruning: giving up more than we win onto a defended square
        if (not m.promotion and v + 50 < PV[att] + (10000 if att == KING else 0)
                and board.is_attacked_by(enemy_color, m.to_square)):
            continue
        caps.append((10 * v - ATT[att] + (10000 if m.promotion else 0), m))
    # quiet queen promotions (only possible with a pawn on the 7th rank)
    seventh = chess.BB_RANK_7 if board.turn else chess.BB_RANK_2
    if board.pawns & board.occupied_co[board.turn] & seventh:
        for m in board.legal_moves:
            if m.promotion == QUEEN and not board.is_capture(m):
                caps.append((10000 + PV[QUEEN], m))
    caps.sort(key=lambda x: x[0], reverse=True)

    for _, m in caps:
        board.push(m)
        score = -quiesce(board, -beta, -alpha, ply + 1, qd + 1)
        board.pop()
        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha


# ----------------------------------------------------------------------------
# Negamax with alpha-beta + transposition table
# ----------------------------------------------------------------------------
def negamax(board, depth, alpha, beta, ply, allow_null=True):
    _tick()

    if ply > 0:
        if board.halfmove_clock >= 100:
            return 0
        if board.halfmove_clock >= 4 and board.is_repetition(2):
            return 0

    in_check = board.is_check()
    if ply >= MAX_PLY - 4:
        return evaluate(board)  # hard ply guard (keeps killer/history tables in range)
    if in_check and ply < MAX_PLY - 8:
        depth += 1  # check extension
    if depth <= 0:
        return quiesce(board, alpha, beta, ply, 0)

    # mate-distance pruning
    alpha = max(alpha, -MATE + ply)
    beta = min(beta, MATE - ply - 1)
    if alpha >= beta:
        return alpha

    orig_alpha, orig_beta = alpha, beta
    key = _key(board)
    tt_move = None
    entry = TT.get(key)
    if entry is not None:
        e_depth, e_flag, e_score, e_move = entry
        tt_move = e_move
        if e_depth >= depth:
            if e_score > MATE - 200:
                e_score -= ply
            elif e_score < -MATE + 200:
                e_score += ply
            if e_flag == EXACT:
                return e_score
            if e_flag == LOWER and e_score >= beta:
                return e_score
            if e_flag == UPPER and e_score <= alpha:
                return e_score

    # static-eval based pruning (not in check, not near mate scores)
    static = None
    can_fut = False
    if not in_check and ply > 0 and depth <= 3 and abs(beta) < MATE - 200 and abs(alpha) < MATE - 200:
        static = evaluate(board)
        if static - 120 * depth >= beta:          # reverse futility pruning
            return static - 120 * depth
        can_fut = depth == 1 and static + 150 <= alpha   # frontier futility

    # null-move pruning: give the opponent a free move; if we still beat beta, prune
    if (allow_null and not in_check and depth >= 3 and ply > 0 and beta < MATE - 200
            and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
        board.push(chess.Move.null())
        r = 3 if depth >= 6 else 2
        score = -negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, False)
        board.pop()
        if score >= beta:
            return beta

    moves = list(board.legal_moves)
    if not moves:
        return (-MATE + ply) if in_check else 0
    # (a colliding TT move that isn't legal simply never matches in order_moves)
    moves, quiets = order_moves(board, moves, tt_move, ply)
    best = -INF
    best_move = None

    for i, m in enumerate(moves):
        quiet = quiets[i]
        if can_fut and i > 0 and quiet and not board.gives_check(m):
            continue
        board.push(m)
        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        else:
            red = 0
            if i >= 3 and depth >= 3 and quiet and not in_check and not board.is_check():
                red = 1 if i < 8 else 2  # late move reduction
            score = -negamax(board, depth - 1 - red, -alpha - 1, -alpha, ply + 1)
            if score > alpha and red:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1)
            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        board.pop()
        if score > best:
            best = score
            best_move = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if quiet:
                        ks = KILLERS[ply]
                        idx = m.from_square * 64 + m.to_square
                        if ks[0] != idx:
                            ks[1] = ks[0]
                            ks[0] = idx
                        HISTORY[idx] = min(HISTORY[idx] + depth * depth, 600000)
                    break

    # store in TT (adjust mate scores to be ply-independent)
    if best <= orig_alpha:
        flag = UPPER
    elif best >= orig_beta:
        flag = LOWER
    else:
        flag = EXACT
    store = best
    if store > MATE - 200:
        store += ply
    elif store < -MATE + 200:
        store -= ply
    if len(TT) < 2 * TT_MAX:  # never clear mid-search (a big clear could eat the clock)
        TT[key] = (depth, flag, store, best_move)
    return best


_partial = None


def root_search(board, depth, prev_best):
    """One full-depth root iteration. Keeps a usable partial result in _partial,
    because the previous best move is searched first: any later move that
    becomes best has been proven better at this depth."""
    global _partial
    moves = list(board.legal_moves)
    moves, _ = order_moves(board, moves, prev_best, 0)
    alpha, beta = -INF, INF
    best_move = moves[0]
    best_score = -INF
    for i, m in enumerate(moves):
        board.push(m)
        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, 1)
        else:
            score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1)
            if score > alpha:
                score = -negamax(board, depth - 1, -beta, -alpha, 1)
        board.pop()
        if score > best_score:
            best_score = score
            best_move = m
            if score > alpha:
                alpha = score
            _partial = (m, score)
    TT[_key(board)] = (depth, EXACT, best_score, best_move)
    return best_move, best_score


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global _deadline, _nodes, _partial
    start = time.perf_counter()
    legal = list(board.legal_moves)
    if len(legal) == 1:
        return legal[0]
    if len(PAWN_CACHE) > PAWN_CACHE_MAX - 1000:
        PAWN_CACHE.clear()
    if len(TT) > TT_MAX:
        TT.clear()  # done here, before the deadline is set, so it is counted in the budget

    budget = max(0.03, time_limit * 0.82 - 0.03)
    _deadline = start + budget
    _nodes = 0
    for ks in KILLERS:
        ks[0] = ks[1] = None
    # age history so old games' info fades
    for i in range(4096):
        HISTORY[i] >>= 1

    best = legal[0]
    try:
        work = board.copy()  # search on a copy; a timeout can't corrupt the caller's board
        for depth in range(1, MAX_PLY):
            _partial = None
            move, score = root_search(work, depth, best)
            if move in legal:
                best = move
            if score > MATE - 200 or score < -MATE + 200:
                break
    except Timeout:
        if _partial is not None and _partial[0] in legal:
            best = _partial[0]  # use the unfinished iteration's proven-better move
    except Exception:
        pass  # never crash: fall back to best move so far

    return best if best in legal else legal[0]