"""
Chessbot League 2026 - bot.py (v3)

Negamax + alpha-beta, iterative deepening, transposition table,
MVV-LVA / SEE / killer / history move ordering, quiescence search,
O(1) repetition tracking, and a tapered evaluation (material, PSTs,
pawn structure + blockaded passers, opening development, king safety +
trapped-rook / castling-rights / capped attack zone, safe mobility +
trapped-piece / pawn-threat detection, rook files & coordination,
bishop pair, endgame mop-up, 50-move progress scaling).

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
PV = [0, 100, 320, 330, 500, 900, 0]            # piece values
SEE_PV = (0, 100, 320, 330, 500, 900, 20000)    # piece values for SEE
PHASE_W = [0, 0, 1, 1, 2, 4, 0]                 # game-phase weights (max 24)
# attacker value for MVV-LVA (king is the "most valuable" attacker)
ATT = [0, 100, 320, 330, 500, 900, 10000]
ATK_W = (0, 0, 2, 2, 3, 5, 0)                   # king-zone attacker weights

EXACT, LOWER, UPPER = 0, 1, 2

_BB_ALL = chess.BB_ALL
_NOT_A = _BB_ALL ^ chess.BB_FILE_A
_NOT_H = _BB_ALL ^ chess.BB_FILE_H

# ----------------------------------------------------------------------------
# Piece-square tables (written from White's view, rank 8 first, a-file first)
# ----------------------------------------------------------------------------
_P = [
    0, 0, 0, 0, 0, 0, 0, 0,
    50, 50, 50, 50, 50, 50, 50, 50,
    10, 10, 20, 30, 30, 20, 10, 10,
    5, 5, 15, 30, 30, 15, 5, 5,
    0, 0, 12, 28, 28, 12, 0, 0,
    5, -5, -5, 5, 5, -5, -5, 5,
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
    -30, -20, -15, -15, -15, -15, -20, -30,
    -20, -10, 0, 5, 5, 0, -10, -20,
    -15, 5, 15, 20, 20, 15, 5, -15,
    -15, 5, 18, 22, 22, 18, 5, -15,
    -15, 5, 15, 20, 20, 15, 5, -15,
    -15, 0, 12, 15, 15, 12, 0, -15,
    -20, -10, 0, 5, 5, 0, -10, -20,
    -25, -18, -15, -15, -15, -15, -18, -25,
]
_B = [
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10, 0, 0, 0, 0, 0, 0, -10,
    -10, 5, 10, 12, 12, 10, 5, -10,
    -10, 5, 12, 15, 15, 12, 5, -10,
    -10, 8, 12, 15, 15, 12, 8, -10,
    -10, 10, 12, 12, 12, 12, 10, -10,
    -10, 12, 5, 5, 5, 5, 12, -10,
    -20, -12, -12, -12, -12, -12, -12, -20,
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
    -40, -50, -50, -60, -60, -50, -50, -40,
    -40, -50, -50, -60, -60, -50, -50, -40,
    -35, -45, -45, -55, -55, -45, -45, -35,
    -30, -40, -40, -50, -50, -40, -40, -30,
    -25, -35, -35, -45, -45, -35, -35, -25,
    -15, -25, -25, -30, -30, -25, -25, -15,
    10, 10, -10, -30, -30, -15, 10, 10,
    20, 30, 12, -25, -25, -12, 30, 20,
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
KING_ADJ_FILES = tuple(
    tuple(af for af in (f - 1, f + 1) if 0 <= af <= 7) for f in range(8)
)
_R1_LEFT = tuple(sum(1 << f for f in range(0, kf)) for kf in range(8))
_R1_RIGHT = tuple(sum(1 << f for f in range(kf + 1, 8)) for kf in range(8))
_R8_LEFT = tuple(m << 56 for m in _R1_LEFT)
_R8_RIGHT = tuple(m << 56 for m in _R1_RIGHT)

PASSED_MASK = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
SHIELD_MASK = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
KING_ZONE = [0] * 64  # tight 9-square king ring
CMD = [0] * 64        # centre manhattan distance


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
        KING_ZONE[sq] = chess.BB_KING_ATTACKS[sq] | (1 << sq)
        CMD[sq] = max(3 - f, f - 4) + max(3 - r, r - 4)


_build_masks()

PASS_MG = [0, 5, 8, 15, 28, 50, 85, 0]
PASS_EG = [0, 10, 15, 25, 45, 90, 160, 0]
MOB_BASE = [0, 0, 3, 4, 6, 9, 0]
MOB_W = [0, 0, 3, 4, 2, 1, 0]

# ----------------------------------------------------------------------------
# Evaluation (returns centipawns from the side-to-move's point of view)
# ----------------------------------------------------------------------------
COLORS = (chess.WHITE, chess.BLACK)


PAWN_CACHE = {}
PAWN_CACHE_MAX = 60000
_PA = chess.BB_PAWN_ATTACKS
_KG = chess.BB_KING_ATTACKS
_KN = chess.BB_KNIGHT_ATTACKS
_DA, _DM = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
_RA, _RM = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
_FA, _FM = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS


def _pawn_terms(wp, bp):
    """Pawn PST + structure + passed-pawn bitboards (White's point of view).
    Depends only on pawn placement, so it is cached by (wp, bp)."""
    mg = 0
    eg = 0
    w_passed = 0
    b_passed = 0
    for color, own_p, enemy_p in ((chess.WHITE, wp, bp), (chess.BLACK, bp, wp)):
        tmg = T_MG[color][1]
        teg = T_EG[color][1]
        passed = PASSED_MASK[color]
        smg = 0
        seg = 0
        pbb = 0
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
                pbb |= lsb
                rk = (sq >> 3) if color else 7 - (sq >> 3)
                smg += PASS_MG[rk]
                seg += PASS_EG[rk]
        if color:
            mg += smg
            eg += seg
            w_passed = pbb
        else:
            mg -= smg
            eg -= seg
            b_passed = pbb
    return mg, eg, w_passed, b_passed


def _stm_under_pawn_attack(board):
    """True if the side to move has any non-pawn piece attacked by an enemy pawn."""
    turn = board.turn
    occ_co = board.occupied_co
    ep = board.pawns & occ_co[not turn]
    if turn:
        ep_att = ((ep & _NOT_A) >> 9) | ((ep & _NOT_H) >> 7)
    else:
        ep_att = (((ep & _NOT_A) << 7) | ((ep & _NOT_H) << 9)) & _BB_ALL
    return bool((board.knights | board.bishops | board.rooks | board.queens) & occ_co[turn] & ep_att)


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
    mg, eg, w_passed, b_passed = pt

    # Discount passed pawns directly blockaded by an enemy piece
    if w_passed:
        blocked = (w_passed << 8) & occ_co[False]
        while blocked:
            lsb = blocked & -blocked
            rk = ((lsb.bit_length() - 1) >> 3) - 1
            blocked ^= lsb
            mg -= (PASS_MG[rk] * 2) // 5
            eg -= (PASS_EG[rk] * 2) // 5
    if b_passed:
        blocked = (b_passed >> 8) & occ_co[True]
        while blocked:
            lsb = blocked & -blocked
            rk = 6 - ((lsb.bit_length() - 1) >> 3)
            blocked ^= lsb
            mg += (PASS_MG[rk] * 2) // 5
            eg += (PASS_EG[rk] * 2) // 5

    # Pawn attack bitboards (used for safe mobility, trapped pieces, and static threats)
    wp_att = (((wp & _NOT_A) << 7) | ((wp & _NOT_H) << 9)) & _BB_ALL
    bp_att = ((bp & _NOT_A) >> 9) | ((bp & _NOT_H) >> 7)

    phase = 0
    mat = [bp.bit_count() * 100, wp.bit_count() * 100]  # [black, white]

    kings = board.kings
    wk_bb = kings & occ_co[True]
    bk_bb = kings & occ_co[False]
    wk = wk_bb.bit_length() - 1 if wk_bb else None
    bk = bk_bb.bit_length() - 1 if bk_bb else None
    king_sq = (bk, wk)

    for color in COLORS:
        own = occ_co[color]
        own_p = wp if color else bp
        enemy_p = bp if color else wp
        enemy_p_att = bp_att if color else wp_att
        safe_mask = ~own & ~enemy_p_att
        tmg = T_MG[color]
        teg = T_EG[color]
        smg = 0
        seg = 0
        m = 0

        # Opening development: penalize minor pieces left on the back rank
        back_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
        undev_minors = ((knights | bishops) & own & back_rank).bit_count()
        smg -= 12 * undev_minors

        # Static pawn threats on our non-pawn pieces
        own_knights = knights & own
        own_bishops = bishops & own
        own_rooks = rooks & own
        own_queens = queens & own
        if enemy_p_att:
            p_threats = (
                ((own_knights | own_bishops) & enemy_p_att).bit_count() * 35
                + (own_rooks & enemy_p_att).bit_count() * 55
                + (own_queens & enemy_p_att).bit_count() * 80
            )
            smg -= p_threats
            seg -= p_threats

        has_queen = bool(own_queens)
        enemy_ksq = king_sq[not color]
        enemy_kz = KING_ZONE[enemy_ksq] if enemy_ksq is not None else 0
        atk_cnt = 0
        atk_w = 0

        for pt, bb in ((2, own_knights), (3, own_bishops), (4, own_rooks), (5, own_queens)):
            if pt == 3 and bb.bit_count() >= 2:
                smg += 30
                seg += 40
            t_mg = tmg[pt]
            t_eg = teg[pt]
            base = MOB_BASE[pt]
            w = MOB_W[pt]
            pv = PV[pt]
            ph = PHASE_W[pt]
            aw = ATK_W[pt]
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
                    # Penalize early queen excursions before minor pieces develop
                    if undev_minors >= 2 and not (lsb & back_rank):
                        smg -= 10 * undev_minors

                safe_mob = (att & safe_mask).bit_count()
                mob = (safe_mob - base) * w
                smg += mob
                seg += mob

                # Trapped-piece penalty (for pieces off the back rank with no safe escape)
                if not (lsb & back_rank):
                    if pt == 5:
                        if safe_mob == 0:
                            smg -= 70
                            seg -= 40
                        elif safe_mob == 1:
                            smg -= 35
                            seg -= 20
                    elif safe_mob == 0 and (pt == 2 or pt == 3):
                        smg -= 50
                        seg -= 30

                if enemy_kz:
                    kz_hits = att & enemy_kz
                    if kz_hits:
                        atk_cnt += 1
                        atk_w += aw + (1 if kz_hits.bit_count() > 1 else 0)

                if pt == 4:
                    f = sq & 7
                    if not (own_p & FILE_MASK[f]):
                        if not (enemy_p & FILE_MASK[f]):
                            smg += 15
                            seg += 10
                        else:
                            smg += 8
                            seg += 5
                    if att & own_rooks:
                        smg += 10
                        seg += 12

        # --- king-zone attack danger (capped so it never outweighs real material)
        if atk_cnt >= 2:
            danger = (atk_w * atk_w * 3) >> 1
            if danger > 160:
                danger = 160
            if not has_queen:
                danger //= 3
            smg += danger

        # --- king: PST + castling rights + trapped rook + wing pawn shield + open files
        if board.has_castling_rights(color):
            smg += 15
        ksq = king_sq[color]
        if ksq is not None:
            smg += tmg[6][ksq]
            seg += teg[6][ksq]
            kf = ksq & 7
            # Wing pawn shield (true castled files: a, b, c, g, h — not d, e, f)
            shield_w = 10 if (kf <= 2 or kf >= 6) else 3
            smg += shield_w * (own_p & SHIELD_MASK[color][ksq]).bit_count()
            # Penalize trapping a back-rank rook after losing castling rights (Chess960-safe)
            if color:
                if ksq < 8:
                    if kf >= 4 and (own_rooks & _R1_RIGHT[kf]) and not board.has_kingside_castling_rights(True):
                        smg -= 35
                    elif kf <= 3 and (own_rooks & _R1_LEFT[kf]) and not board.has_queenside_castling_rights(True):
                        smg -= 35
            else:
                if ksq >= 56:
                    if kf >= 4 and (own_rooks & _R8_RIGHT[kf]) and not board.has_kingside_castling_rights(False):
                        smg -= 35
                    elif kf <= 3 and (own_rooks & _R8_LEFT[kf]) and not board.has_queenside_castling_rights(False):
                        smg -= 35

            if not (own_p & FILE_MASK[kf]):
                smg -= 30 if not (enemy_p & FILE_MASK[kf]) else 20
            for af in KING_ADJ_FILES[kf]:
                if not (own_p & FILE_MASK[af]):
                    smg -= 18 if not (enemy_p & FILE_MASK[af]) else 12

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
    if phase <= 10:
        diff = mat[1] - mat[0]
        if wk is not None and bk is not None and (diff >= 100 or diff <= -100):
            dist = abs((wk & 7) - (bk & 7)) + abs((wk >> 3) - (bk >> 3))
            if diff > 0:
                mop = 6 * CMD[bk] + 4 * (14 - dist)
            else:
                mop = -(6 * CMD[wk] + 4 * (14 - dist))
            if -200 < diff < 200:
                mop //= 2
            score += mop

    # --- anti-shuffling: decay score as 50-move draw approaches
    hmc = board.halfmove_clock
    if hmc > 20:
        score = (score * max(10, 120 - hmc)) // 100

    return (score + 10) if board.turn else (-score + 10)


# ----------------------------------------------------------------------------
# Static Exchange Evaluation (SEE)
# ----------------------------------------------------------------------------
def see_ge(board, move, threshold=0):
    """Fast bitboard Static Exchange Evaluation: True if capture sequence on
    move.to_square scores at least `threshold` centipawns for side to move."""
    fr = move.from_square
    to = move.to_square
    ptat = board.piece_type_at
    att = ptat(fr)
    vic = ptat(to)
    promo = move.promotion
    if promo:
        gain = (SEE_PV[vic] if vic else 0) + SEE_PV[promo] - SEE_PV[PAWN]
        next_val = SEE_PV[promo]
    elif vic is None:
        # en passant capture
        gain = SEE_PV[PAWN]
        next_val = SEE_PV[PAWN]
    else:
        gain = SEE_PV[vic]
        next_val = SEE_PV[att]

    if att == KING:
        return gain >= threshold

    balance = gain - threshold
    if balance < 0:
        return False
    balance -= next_val
    if balance >= 0:
        return True

    turn = board.turn
    occ = board.occupied ^ (1 << fr)
    if vic is None and not promo:
        occ ^= 1 << (to - 8 if turn else to + 8)

    pawns = board.pawns
    knights = board.knights
    b_q = board.bishops | board.queens
    r_q = board.rooks | board.queens
    kings = board.kings
    occ_co = board.occupied_co

    attackers = (
        (_PA[False][to] & pawns & occ_co[True])
        | (_PA[True][to] & pawns & occ_co[False])
        | (_KN[to] & knights)
        | (_KG[to] & kings)
        | (_DA[to][_DM[to] & occ] & b_q)
        | ((_RA[to][_RM[to] & occ] | _FA[to][_FM[to] & occ]) & r_q)
    ) & occ

    stm = not turn
    res = True
    bishops = board.bishops
    rooks = board.rooks
    queens = board.queens

    while True:
        stm_att = attackers & occ_co[stm]
        if not stm_att:
            break
        bb = stm_att & pawns
        if bb:
            pt = PAWN
        else:
            bb = stm_att & knights
            if bb:
                pt = KNIGHT
            else:
                bb = stm_att & bishops
                if bb:
                    pt = BISHOP
                else:
                    bb = stm_att & rooks
                    if bb:
                        pt = ROOK
                    else:
                        bb = stm_att & queens
                        if bb:
                            pt = QUEEN
                        else:
                            # King can only recapture if opponent has no attackers left
                            return res if (attackers & occ_co[not stm]) else (not res)

        res = not res
        balance = -balance - 1 - SEE_PV[pt]
        if balance >= 0:
            break

        lsb = bb & -bb
        occ ^= lsb
        if pt == PAWN or pt == BISHOP or pt == QUEEN:
            attackers |= _DA[to][_DM[to] & occ] & b_q
        if pt == ROOK or pt == QUEEN:
            attackers |= (_RA[to][_RM[to] & occ] | _FA[to][_FM[to] & occ]) & r_q
        attackers &= occ
        stm = not stm

    return res


# ----------------------------------------------------------------------------
# Search state
# ----------------------------------------------------------------------------
class Timeout(Exception):
    pass


TT = {}
TT_MAX = 120000
REP_COUNT = {}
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
    """Sort: TT move, good captures (SEE >= 0, MVV-LVA), promotions, killers,
    history quiets, bad captures (SEE < 0).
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
            is_cap = bool((enemy >> to) & 1) or (to == ep and bool((pawns >> fr) & 1))
            scored.append((10 ** 8, m, not is_cap))
        elif (enemy >> to) & 1:
            mvv = 10 * PV[ptat(to)] - ATT[ptat(fr)]
            if see_ge(board, m, 0):
                scored.append((10 ** 6 + mvv, m, False))
            else:
                scored.append((-100000 + mvv, m, False))
        elif to == ep and (pawns >> fr) & 1:
            if see_ge(board, m, 0):
                scored.append((10 ** 6 + 900, m, False))
            else:
                scored.append((-100000 + 900, m, False))
        elif code == k1:
            scored.append((8 * 10 ** 5, m, True))
        elif code == k2:
            scored.append((7 * 10 ** 5, m, True))
        else:
            scored.append((hist[code], m, True))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [x[1] for x in scored], [x[2] for x in scored]


# ----------------------------------------------------------------------------
# Quiescence search: only captures and queen promotions at the leaves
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

    turn = board.turn
    ptat = board.piece_type_at
    caps = []
    for m in board.generate_legal_captures():
        v = _victim_value(board, m)
        if not m.promotion:
            if stand + v + 250 < alpha:   # delta pruning
                continue
            if not see_ge(board, m, 0):   # SEE bad-capture pruning
                continue
        att = ptat(m.from_square)
        caps.append((10 * v - ATT[att] + (10000 if m.promotion else 0), m))

    # quiet queen promotions (only possible with a pawn on the 7th rank)
    seventh = chess.BB_RANK_7 if turn else chess.BB_RANK_2
    if board.pawns & board.occupied_co[turn] & seventh:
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

    key = _key(board)
    if ply > 0:
        hmc = board.halfmove_clock
        if hmc >= 100:
            return 0
        if hmc >= 4 and REP_COUNT.get(key, 0) >= 1:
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

    # static-eval based pruning (guarded against pawn threats and deep horizons)
    can_fut = False
    if (not in_check and ply > 0 and depth <= 2
            and abs(beta) < MATE - 200 and abs(alpha) < MATE - 200
            and not _stm_under_pawn_attack(board)):
        static = evaluate(board)
        if static - 180 * depth >= beta:          # reverse futility pruning
            return static - 180 * depth
        can_fut = depth == 1 and static + 240 <= alpha   # frontier futility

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
    moves, quiets = order_moves(board, moves, tt_move, ply)
    k1, k2 = KILLERS[ply]
    best = -INF
    best_move = None

    prev_rep = REP_COUNT.get(key, 0)
    REP_COUNT[key] = prev_rep + 1

    for i, m in enumerate(moves):
        quiet = quiets[i]
        board.push(m)
        gives_chk = board.is_check()
        if can_fut and i > 0 and quiet and not gives_chk:
            board.pop()
            continue
        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1)
        else:
            red = 0
            if i >= 3 and depth >= 3 and quiet and not in_check and not gives_chk:
                code = m.from_square * 64 + m.to_square
                if code != k1 and code != k2:
                    red = 2 if (depth >= 5 and i >= 10) else 1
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

    if prev_rep:
        REP_COUNT[key] = prev_rep
    else:
        del REP_COUNT[key]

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

    # Seed O(1) repetition table from recent reversible history
    REP_COUNT.clear()
    tmp = board.copy()
    k = _key(tmp)
    REP_COUNT[k] = 1
    steps = tmp.halfmove_clock
    while steps > 0 and tmp.move_stack:
        tmp.pop()
        k = _key(tmp)
        REP_COUNT[k] = REP_COUNT.get(k, 0) + 1
        steps -= 1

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