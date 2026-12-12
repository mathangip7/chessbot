"""
Chessbot League 2026 - bot.py (v5.0)

Built directly on v4.4's search & 5-stage lazy move generation, with upgraded
king-safety & positional calibration:
- King-zone defender bonus + attack-danger mitigation for nearby friendly minors
- O(1) X-ray battery detection (R+Q / R+R files/ranks, B+Q diagonals through shield)
- Extended forward king ring (2 ranks ahead) + back-2-rank heavy infiltration alarm
- Higher cracked-shelter danger cap (up to 480 cp) & earlier pruning safety guard
- Fixed doubled-pawn shield accounting + ram-blocked flank storm discount
- Strict outer-flank (a/b/g/h) early storm detection (never central d/e pushes)
- Opposite-wing storm/attack scaling + mild same-side castling preference (with queens)

All rules come from python-chess (legal_moves, push, pop), nothing is hard-coded.
"""
import gc
import time
from operator import itemgetter
import chess

gc.disable()  # no reference cycles here; avoids random garbage-collection pauses mid-move

# ----------------------------------------------------------------------------
# Constants
# ----------------------------------------------------------------------------
INF = 10 ** 6
MATE = 100000
MAX_PLY = 64
MAX_HIST = 16384

PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING = 1, 2, 3, 4, 5, 6
PV = [0, 100, 320, 330, 500, 900, 0]            # piece values
SEE_PV = (0, 100, 320, 330, 500, 900, 20000)    # piece values for SEE
PHASE_W = [0, 0, 1, 1, 2, 4, 0]                 # game-phase weights (max 24)
# attacker value for MVV-LVA (king is the "most valuable" attacker)
ATT = [0, 100, 320, 330, 500, 900, 10000]
ATK_W = (0, 0, 2, 2, 3, 5, 0)                   # king-zone attacker weights

EXACT, LOWER, UPPER = 0, 1, 2

_KEY0 = itemgetter(0)
_BB_ALL = chess.BB_ALL
_NOT_A = _BB_ALL ^ chess.BB_FILE_A
_NOT_H = _BB_ALL ^ chess.BB_FILE_H
_CORNERS = chess.BB_A1 | chess.BB_H1 | chess.BB_A8 | chess.BB_H8
_CENTER_FILES = chess.BB_FILE_D | chess.BB_FILE_E
_OUTER_FLANK_FILES = chess.BB_FILE_A | chess.BB_FILE_B | chess.BB_FILE_G | chess.BB_FILE_H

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
    -35, -24, -18, -15, -15, -18, -24, -35,
    -25, -10, 0, 5, 5, 0, -10, -25,
    -24, 5, 15, 20, 20, 15, 5, -24,
    -24, 5, 18, 22, 22, 18, 5, -24,
    -24, 5, 15, 20, 20, 15, 5, -24,
    -22, 0, 12, 15, 15, 12, 0, -22,
    -22, -10, 0, 5, 5, 0, -10, -22,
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
# Masks for pawn structure / king safety / defenders / infiltration / storms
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
SHIELD_R1 = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
SHIELD_R2 = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
STORM_MASK = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}
KING_ZONE_INNER = [0] * 64                                         # tight 9-square king ring
KING_ZONE_FWD = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}     # 3 squares 2 ranks ahead
DEFENDER_ZONE = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}     # friendly minor defense box
INFIL_ZONE = {chess.WHITE: [0] * 64, chess.BLACK: [0] * 64}        # back-2-rank heavy intrusion
CMD = [0] * 64                                                     # centre manhattan distance


def _build_masks():
    w_back2 = chess.BB_RANK_1 | chess.BB_RANK_2
    b_back2 = chess.BB_RANK_8 | chess.BB_RANK_7
    w_back3 = w_back2 | chess.BB_RANK_3
    b_back3 = b_back2 | chess.BB_RANK_6
    w_close = chess.BB_RANK_2 | chess.BB_RANK_3
    b_close = chess.BB_RANK_7 | chess.BB_RANK_6

    for sq in range(64):
        f, r = sq & 7, sq >> 3
        files = FILE_MASK[f] | ADJ_MASK[f]
        wm = bm = 0
        for rr in range(8):
            rank_bb = chess.BB_RANKS[rr]
            if rr > r:
                wm |= files & rank_bb
            if rr < r:
                bm |= files & rank_bb
        PASSED_MASK[chess.WHITE][sq] = wm
        PASSED_MASK[chess.BLACK][sq] = bm

        # Split pawn shield: 1 rank ahead (untouched) vs 2 ranks ahead (pushed)
        SHIELD_R1[chess.WHITE][sq] = (files & chess.BB_RANKS[r + 1]) if r < 7 else 0
        SHIELD_R2[chess.WHITE][sq] = (files & chess.BB_RANKS[r + 2]) if r < 6 else 0
        SHIELD_R1[chess.BLACK][sq] = (files & chess.BB_RANKS[r - 1]) if r > 0 else 0
        SHIELD_R2[chess.BLACK][sq] = (files & chess.BB_RANKS[r - 2]) if r > 1 else 0

        # Enemy pawn storm zone:
        # - Close ranks (2-3 / 7-6): all king-wing files
        # - Mid rank (4 / 5): exclude central d/e files for wing kings so normal d4/d5 don't misfire
        # - Early rank (5 / 4): outer flank files (a/b/g/h) only to catch early a4/h4 flank storms
        sfiles = files | (FILE_MASK[0] if f == 2 else 0) | (FILE_MASK[7] if f == 5 else 0)
        is_wing_f = f <= 2 or f >= 5
        mid_files = (sfiles & ~_CENTER_FILES) if is_wing_f else sfiles
        early_files = sfiles & _OUTER_FLANK_FILES

        if r <= 1:
            STORM_MASK[chess.WHITE][sq] = (
                (sfiles & w_close)
                | (mid_files & chess.BB_RANK_4)
                | (early_files & chess.BB_RANK_5)
            )
        if r >= 6:
            STORM_MASK[chess.BLACK][sq] = (
                (sfiles & b_close)
                | (mid_files & chess.BB_RANK_5)
                | (early_files & chess.BB_RANK_4)
            )

        inner = chess.BB_KING_ATTACKS[sq] | (1 << sq)
        KING_ZONE_INNER[sq] = inner

        # Forward king ring (3 squares 2 ranks ahead for back-2-rank kings)
        if r <= 1:
            KING_ZONE_FWD[chess.WHITE][sq] = SHIELD_R2[chess.WHITE][sq]
        if r >= 6:
            KING_ZONE_FWD[chess.BLACK][sq] = SHIELD_R2[chess.BLACK][sq]

        # Friendly minor defender zone (includes f-file for h-corner, c-file for a-corner)
        dfiles = files | (FILE_MASK[2] if f == 0 else 0) | (FILE_MASK[5] if f == 7 else 0)
        DEFENDER_ZONE[chess.WHITE][sq] = (dfiles & w_back3) if r <= 1 else inner
        DEFENDER_ZONE[chess.BLACK][sq] = (dfiles & b_back3) if r >= 6 else inner

        # Back-2-rank heavy infiltration zone (within 3 files of king)
        near_files = 0
        for ff in range(max(0, f - 3), min(8, f + 4)):
            near_files |= FILE_MASK[ff]
        if r <= 1:
            INFIL_ZONE[chess.WHITE][sq] = w_back2 & near_files
        if r >= 6:
            INFIL_ZONE[chess.BLACK][sq] = b_back2 & near_files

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

PAWN_SIZE = 1 << 15
PAWN_MASK = PAWN_SIZE - 1
PAWN_CACHE = [None] * PAWN_SIZE

_PA = chess.BB_PAWN_ATTACKS
_KG = chess.BB_KING_ATTACKS
_KN = chess.BB_KNIGHT_ATTACKS
_DA, _DM = chess.BB_DIAG_ATTACKS, chess.BB_DIAG_MASKS
_RA, _RM = chess.BB_RANK_ATTACKS, chess.BB_RANK_MASKS
_FA, _FM = chess.BB_FILE_ATTACKS, chess.BB_FILE_MASKS

# Set by full evaluate() for side to move; guards shallow static pruning in negamax()
_last_stm_unsafe = False
_root_color = chess.WHITE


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


def evaluate(board, alpha=-INF, beta=INF):
    """Tapered evaluation with v5.0 king-safety calibration and an O(1) lazy
    gate when (alpha, beta) is supplied by quiesce()."""
    global _last_stm_unsafe
    pawns = board.pawns
    knights, bishops, rooks, queens = board.knights, board.bishops, board.rooks, board.queens

    # Cheap dead-draw check: nothing but kings and at most one minor piece.
    if not (pawns | rooks | queens) and (knights | bishops).bit_count() <= 1:
        _last_stm_unsafe = False
        return 0

    occ = board.occupied
    occ_co = board.occupied_co
    w_occ = occ_co[True]
    b_occ = occ_co[False]
    wp = pawns & w_occ
    bp = pawns & b_occ

    pidx = ((wp >> 8) ^ (wp >> 23) ^ (wp >> 38)
            ^ ((bp >> 8) * 131) ^ (bp >> 22) ^ (bp >> 37)) & PAWN_MASK
    pslot = PAWN_CACHE[pidx]
    if pslot is not None and pslot[0] == wp and pslot[1] == bp:
        mg, eg, w_passed, b_passed = pslot[2], pslot[3], pslot[4], pslot[5]
    else:
        mg, eg, w_passed, b_passed = _pawn_terms(wp, bp)
        PAWN_CACHE[pidx] = (wp, bp, mg, eg, w_passed, b_passed)

    # Pre-split piece bitboards & O(1) material/phase counts (reused in full eval)
    wn, bn = knights & w_occ, knights & b_occ
    wb, bb_b = bishops & w_occ, bishops & b_occ
    wr, br = rooks & w_occ, rooks & b_occ
    wq, bq = queens & w_occ, queens & b_occ

    wn_c, bn_c = wn.bit_count(), bn.bit_count()
    wb_c, bb_c = wb.bit_count(), bb_b.bit_count()
    wr_c, br_c = wr.bit_count(), br.bit_count()
    wq_c, bq_c = wq.bit_count(), bq.bit_count()

    phase = wn_c + bn_c + wb_c + bb_c + 2 * (wr_c + br_c) + 4 * (wq_c + bq_c)
    if phase > 24:
        phase = 24

    turn = board.turn
    hmc = board.halfmove_clock

    # --- O(1) lazy eval gate (active only in quiesce() when window is finite)
    if alpha > -INF and hmc <= 20:
        mat_diff = (
            (wn_c - bn_c) * 320 + (wb_c - bb_c) * 330
            + (wr_c - br_c) * 500 + (wq_c - bq_c) * 900
        )
        lazy = (mg * phase + eg * (24 - phase)) // 24 + mat_diff
        lazy_stm = (lazy + 10) if turn else (-lazy + 10)
        margin = 340 + phase * 10  # 340 cp in EG, up to 580 cp in MG (safe for 480 cp danger cap)
        if lazy_stm - margin >= beta:
            return beta
        if lazy_stm + margin <= alpha:
            return lazy_stm + margin

    # Discount passed pawns directly blockaded by an enemy piece
    if w_passed:
        blocked = (w_passed << 8) & b_occ
        while blocked:
            lsb = blocked & -blocked
            rk = ((lsb.bit_length() - 1) >> 3) - 1
            blocked ^= lsb
            mg -= (PASS_MG[rk] * 2) // 5
            eg -= (PASS_EG[rk] * 2) // 5
    if b_passed:
        blocked = (b_passed >> 8) & w_occ
        while blocked:
            lsb = blocked & -blocked
            rk = 6 - ((lsb.bit_length() - 1) >> 3)
            blocked ^= lsb
            mg += (PASS_MG[rk] * 2) // 5
            eg += (PASS_EG[rk] * 2) // 5

    # Pawn attack bitboards (used for safe mobility, trapped pieces, and static threats)
    wp_att = (((wp & _NOT_A) << 7) | ((wp & _NOT_H) << 9)) & _BB_ALL
    bp_att = ((bp & _NOT_A) >> 9) | ((bp & _NOT_H) >> 7)

    kings = board.kings
    wk_bb = kings & w_occ
    bk_bb = kings & b_occ
    wk = wk_bb.bit_length() - 1 if wk_bb else None
    bk = bk_bb.bit_length() - 1 if bk_bb else None
    king_sq = (bk, wk)

    # Opposite-wing vs same-wing castled king geometry
    wk_f = (wk & 7) if wk is not None else -1
    bk_f = (bk & 7) if bk is not None else -1
    w_wing_back = wk is not None and wk < 16 and (wk_f <= 2 or wk_f >= 5)
    b_wing_back = bk is not None and bk >= 48 and (bk_f <= 2 or bk_f >= 5)
    both_wings = w_wing_back and b_wing_back
    opp_wings = both_wings and (abs(wk_f - bk_f) >= 4)
    same_wings = both_wings and (abs(wk_f - bk_f) <= 2)

    # Pass 1: King shelter, defenders, castling rights, trapped rooks, open files & storms
    cr = board.castling_rights
    king_weakness = [0, 0]
    king_defenders = [0, 0]
    k_smg = [0, 0]
    k_seg = [0, 0]

    for color in COLORS:
        own_p = wp if color else bp
        enemy_p = bp if color else wp
        own_rooks = wr if color else br
        own_minors = (wn | wb) if color else (bn | bb_b)
        enemy_heavy = (br | bq) if color else (wr | wq)
        has_cr = (cr & chess.BB_RANK_1) if color else (cr & chess.BB_RANK_8)
        smg = 15 if has_cr else 0
        seg = 0
        weakness = 0

        ksq = king_sq[color]
        if ksq is not None:
            smg += T_MG[color][6][ksq]
            seg += T_EG[color][6][ksq]
            kf = ksq & 7
            kr = ksq >> 3

            # Split pawn shield with doubled-pawn deduplication
            is_wing = kf <= 2 or kf >= 6
            r1_w = 14 if is_wing else 4
            r2_w = 6 if is_wing else 2
            r1_bb = own_p & SHIELD_R1[color][ksq]
            r2_bb = own_p & SHIELD_R2[color][ksq] & ~((r1_bb << 8) if color else (r1_bb >> 8))
            r1_cnt = r1_bb.bit_count()
            r2_cnt = r2_bb.bit_count()
            smg += r1_w * r1_cnt + r2_w * r2_cnt

            on_back_two = (kr <= 1) if color else (kr >= 6)
            if on_back_two:
                if r1_cnt == 0:
                    weakness += 1 if r2_cnt >= 2 else 2
                elif r1_cnt == 1 and r2_cnt == 0:
                    weakness += 1
                if kf == 3 or kf == 4:
                    weakness += 1
            else:
                weakness += 3

            # Friendly minor-piece defenders near our king (when opponent has heavy pieces)
            if enemy_heavy:
                def_cnt = (own_minors & DEFENDER_ZONE[color][ksq]).bit_count()
                if def_cnt > 3:
                    def_cnt = 3
                king_defenders[color] = def_cnt
                smg += def_cnt * 12

            # Penalize trapping a back-rank rook after losing castling rights (Chess960-safe, O(1))
            if color:
                if ksq < 8:
                    if kf >= 4 and (own_rooks & _R1_RIGHT[kf]) and not (cr & _R1_RIGHT[kf]):
                        smg -= 35
                    elif kf <= 3 and (own_rooks & _R1_LEFT[kf]) and not (cr & _R1_LEFT[kf]):
                        smg -= 35
            else:
                if ksq >= 56:
                    if kf >= 4 and (own_rooks & _R8_RIGHT[kf]) and not (cr & _R8_RIGHT[kf]):
                        smg -= 35
                    elif kf <= 3 and (own_rooks & _R8_LEFT[kf]) and not (cr & _R8_LEFT[kf]):
                        smg -= 35

            # Open and semi-open files on and adjacent to king
            fmask = FILE_MASK[kf]
            if not (own_p & fmask):
                if not (enemy_p & fmask):
                    smg -= 32
                    weakness += 2
                else:
                    smg -= 22
                    weakness += 1
            for af in KING_ADJ_FILES[kf]:
                afm = FILE_MASK[af]
                if not (own_p & afm):
                    if not (enemy_p & afm):
                        smg -= 18
                        weakness += 1
                    else:
                        smg -= 12

            # Enemy pawn storm against back-two-rank king (ram-blocked discount + opp-wing scale)
            if on_back_two and enemy_heavy:
                storm_bb = enemy_p & STORM_MASK[color][ksq]
                while storm_bb:
                    lsb = storm_bb & -storm_bb
                    psq = lsb.bit_length() - 1
                    storm_bb ^= lsb
                    pr = psq >> 3
                    pfm = FILE_MASK[psq & 7]
                    if color:
                        dist = pr
                        ram_blocked = bool((lsb >> 8) & own_p)
                        unopposed = not (own_p & pfm & (lsb - 1))
                    else:
                        dist = 7 - pr
                        ram_blocked = bool((lsb << 8) & own_p)
                        unopposed = not (own_p & pfm & ~((lsb << 1) - 1))

                    if dist == 1:
                        pen = 36
                        dw = 2
                    elif dist == 2:
                        pen = 42 if unopposed else 28
                        dw = 2 if unopposed else 1
                    elif dist == 3:
                        pen = 20 if unopposed else 12
                        dw = 1 if unopposed else 0
                    else:
                        pen = 12 if unopposed else 6
                        dw = 0

                    if ram_blocked:
                        pen >>= 1
                        dw = 0
                    if opp_wings:
                        pen = (pen * 7) // 5

                    smg -= pen
                    weakness += dw

        king_weakness[color] = weakness
        k_smg[color] = smg
        k_seg[color] = seg

    # Pass 2: Pieces, safe mobility, development, rooks & enhanced king-zone danger
    pawn_threatened = [False, False]
    atk_danger = [0, 0]

    for color in COLORS:
        if color:
            own, own_p, enemy_p, own_passed = w_occ, wp, bp, w_passed
            enemy_p_att = bp_att
            own_knights, own_bishops, own_rooks, own_queens = wn, wb, wr, wq
            has_bpair = wb_c >= 2
            has_2rooks = wr_c >= 2
            enemy_mr_ge2 = (bn_c + bb_c + br_c) >= 2
        else:
            own, own_p, enemy_p, own_passed = b_occ, bp, wp, b_passed
            enemy_p_att = wp_att
            own_knights, own_bishops, own_rooks, own_queens = bn, bb_b, br, bq
            has_bpair = bb_c >= 2
            has_2rooks = br_c >= 2
            enemy_mr_ge2 = (wn_c + wb_c + wr_c) >= 2

        safe_mask = ~own & ~enemy_p_att
        tmg = T_MG[color]
        teg = T_EG[color]
        smg = k_smg[color]
        seg = k_seg[color]

        # Opening development: penalize minor pieces left on the back rank
        back_rank = chess.BB_RANK_1 if color else chess.BB_RANK_8
        undev_minors = ((own_knights | own_bishops) & back_rank).bit_count()
        smg -= 12 * undev_minors

        if has_bpair:
            smg += 30
            seg += 40

        # Static pawn threats on our non-pawn pieces
        if enemy_p_att:
            p_minors = ((own_knights | own_bishops) & enemy_p_att).bit_count()
            p_rooks = (own_rooks & enemy_p_att).bit_count()
            p_queens = (own_queens & enemy_p_att).bit_count()
            if p_minors or p_rooks or p_queens:
                pawn_threatened[color] = True
                p_threats = p_minors * 35 + p_rooks * 55 + p_queens * 80
                smg -= p_threats
                seg -= p_threats

        has_queen = bool(own_queens)
        enemy_ksq = king_sq[not color]
        if enemy_ksq is not None:
            enemy_kz_inner = KING_ZONE_INNER[enemy_ksq]
            enemy_kz_fwd = KING_ZONE_FWD[not color][enemy_ksq]
            enemy_infil = INFIL_ZONE[not color][enemy_ksq]
        else:
            enemy_kz_inner = enemy_kz_fwd = enemy_infil = 0
        atk_cnt = 0
        atk_w = 0

        for pt, bb in ((2, own_knights), (3, own_bishops), (4, own_rooks), (5, own_queens)):
            if not bb:
                continue
            t_mg = tmg[pt]
            t_eg = teg[pt]
            base = MOB_BASE[pt]
            w = MOB_W[pt]
            aw = ATK_W[pt]
            fwd_aw = (aw >> 1) or 1
            while bb:
                lsb = bb & -bb
                sq = lsb.bit_length() - 1
                bb ^= lsb
                smg += t_mg[sq]
                seg += t_eg[sq]
                if pt == 2:
                    att = _KN[sq]
                elif pt == 3:
                    att = _DA[sq][_DM[sq] & occ]
                elif pt == 4:
                    att = _RA[sq][_RM[sq] & occ] | _FA[sq][_FM[sq] & occ]
                else:
                    att = (_DA[sq][_DM[sq] & occ] | _RA[sq][_RM[sq] & occ]
                           | _FA[sq][_FM[sq] & occ])
                    # Penalize early queen raids (especially into enemy territory)
                    if undev_minors >= 2 and not (lsb & back_rank):
                        smg -= 12 * undev_minors
                        if (sq >= 32) if color else (sq < 32):
                            smg -= 30
                    # Penalize corner-stranded queens while opponent still has pieces
                    if (lsb & _CORNERS) and enemy_mr_ge2:
                        smg -= 30
                        seg -= 15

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

                if enemy_kz_inner:
                    counted = False
                    kz_hits = att & enemy_kz_inner
                    if kz_hits:
                        counted = True
                        atk_cnt += 1
                        atk_w += aw + (1 if (kz_hits & (kz_hits - 1)) else 0)
                    elif enemy_kz_fwd and (att & enemy_kz_fwd):
                        counted = True
                        atk_cnt += 1
                        atk_w += fwd_aw
                    if pt >= 4 and (lsb & enemy_infil):
                        if not counted:
                            atk_cnt += 1
                        atk_w += 2

                if pt == 4:
                    fmask = FILE_MASK[sq & 7]
                    if not (own_p & fmask):
                        if not (enemy_p & fmask):
                            smg += 15
                            seg += 10
                        else:
                            smg += 8
                            seg += 5
                    if att & own_rooks:
                        smg += 10
                        seg += 12
                    # Rook on the 7th rank
                    if color:
                        if (sq >> 3) == 6 and ((bk is not None and bk >= 56) or (bp & chess.BB_RANK_7)):
                            smg += 20
                            seg += 30
                    else:
                        if (sq >> 3) == 1 and ((wk is not None and wk < 8) or (wp & chess.BB_RANK_2)):
                            smg += 20
                            seg += 30
                    # Rook behind own passed pawn
                    pf_bb = own_passed & fmask
                    if pf_bb:
                        if color:
                            if sq < (pf_bb & -pf_bb).bit_length() - 1:
                                smg += 10
                                seg += 18
                        else:
                            if sq > pf_bb.bit_length() - 1:
                                smg += 10
                                seg += 18

        # --- O(1) X-ray battery sensing (R+Q / R+R files & ranks, B+Q diagonals through shield)
        if enemy_ksq is not None:
            enemy_shield = enemy_p & SHIELD_R1[not color][enemy_ksq]
            own_rq = own_rooks | own_queens
            if own_rq & (own_rq - 1):
                occ_x = occ ^ own_rq ^ enemy_shield
                xrq = (_RA[enemy_ksq][_RM[enemy_ksq] & occ_x]
                       | _FA[enemy_ksq][_FM[enemy_ksq] & occ_x]) & own_rq
                if xrq & (xrq - 1):
                    atk_cnt += 1
                    atk_w += 3
            own_bq = own_bishops | own_queens
            if own_bq & (own_bq - 1):
                occ_x = occ ^ own_bq ^ enemy_shield
                xbq = _DA[enemy_ksq][_DM[enemy_ksq] & occ_x] & own_bq
                if xbq & (xbq - 1):
                    atk_cnt += 1
                    atk_w += 3

        # --- dynamic king-zone attack danger (mitigated by defenders, higher cap on cracked shelters)
        ew = king_weakness[not color]
        danger = 0
        if atk_cnt >= 2:
            danger = (atk_w * atk_w * 3) >> 1
            if ew >= 2:
                danger += ew * atk_w * 3
            if opp_wings:
                danger = (danger * 6) // 5
            danger -= king_defenders[not color] * 16
            if danger < 0:
                danger = 0
            cap = 130 + (ew * 70 if ew < 5 else 350)
            if danger > cap:
                danger = cap
            if not has_queen:
                danger = (danger >> 1) if has_2rooks else (danger // 3)
            smg += danger
        elif atk_cnt == 1 and has_queen and ew >= 3:
            danger = min(80, atk_w * ew * 3)
            smg += danger
        atk_danger[color] = danger

        if color:
            mg += smg
            eg += seg
        else:
            mg -= smg
            eg -= seg

    # --- mild same-side castling preference (only with queens on board and healthy wing shelter)
    if same_wings and wq and bq and king_weakness[_root_color] <= 1:
        if _root_color:
            mg += 16
        else:
            mg -= 16

    score = (mg * phase + eg * (24 - phase)) // 24

    # --- endgame heuristics: king-to-passed-pawn proximity + mop-up
    if phase <= 10 and wk is not None and bk is not None:
        wk_f, wk_r = wk & 7, wk >> 3
        bk_f, bk_r = bk & 7, bk >> 3
        bb = w_passed
        while bb:
            lsb = bb & -bb
            psq = lsb.bit_length() - 1
            bb ^= lsb
            pr = psq >> 3
            if pr >= 3:
                pf = psq & 7
                own_d = max(abs(wk_f - pf), abs(wk_r - pr))
                ene_d = max(abs(bk_f - pf), abs(bk_r - pr))
                score += (ene_d * 4 - own_d * 2) * (pr - 2)
        bb = b_passed
        while bb:
            lsb = bb & -bb
            psq = lsb.bit_length() - 1
            bb ^= lsb
            pr = psq >> 3
            rk = 7 - pr
            if rk >= 3:
                pf = psq & 7
                own_d = max(abs(bk_f - pf), abs(bk_r - pr))
                ene_d = max(abs(wk_f - pf), abs(wk_r - pr))
                score -= (ene_d * 4 - own_d * 2) * (rk - 2)

        diff = (
            (wp.bit_count() - bp.bit_count()) * 100
            + (wn_c - bn_c) * 320 + (wb_c - bb_c) * 330
            + (wr_c - br_c) * 500 + (wq_c - bq_c) * 900
        )
        if diff >= 100 or diff <= -100:
            dist = abs(wk_f - bk_f) + abs(wk_r - bk_r)
            if diff > 0:
                mop = 6 * CMD[bk] + 4 * (14 - dist)
            else:
                mop = -(6 * CMD[wk] + 4 * (14 - dist))
            if -200 < diff < 200:
                mop //= 2
            score += mop

    # --- anti-shuffling: decay score as 50-move draw approaches
    if hmc > 20:
        score = (score * max(10, 120 - hmc)) // 100

    _last_stm_unsafe = pawn_threatened[turn] or (atk_danger[not turn] >= 65)
    return (score + 10) if turn else (-score + 10)


# ----------------------------------------------------------------------------
# Static Exchange Evaluation (SEE)
# ----------------------------------------------------------------------------
def see_ge(board, move, threshold=0):
    """Fast bitboard Static Exchange Evaluation: True if exchange sequence on
    move.to_square scores at least `threshold` centipawns for side to move.
    Supports captures, en passant, promotions, and quiet checking moves."""
    fr = move.from_square
    to = move.to_square
    ptat = board.piece_type_at
    att = ptat(fr)
    vic = ptat(to)
    promo = move.promotion
    ep = board.ep_square
    is_ep = False

    if promo:
        gain = (SEE_PV[vic] if vic else 0) + SEE_PV[promo] - SEE_PV[PAWN]
        next_val = SEE_PV[promo]
    elif vic is None:
        if to == ep and att == PAWN:
            is_ep = True
            gain = SEE_PV[PAWN]
            next_val = SEE_PV[PAWN]
        else:
            gain = 0
            next_val = SEE_PV[att]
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
    if is_ep:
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
TT_MAX = 150000
_gen = 0

REP_COUNT = {}
KILLERS = [[None, None] for _ in range(MAX_PLY + 4)]
HISTORY = [[0] * 4096, [0] * 4096]
COUNTERMOVE = [[None] * 4096, [None] * 4096]
_deadline = 0.0
_nodes = 0
_last_depth = 0


def _tick():
    global _nodes
    _nodes += 1
    if (_nodes & 63) == 0 and time.perf_counter() > _deadline:
        raise Timeout()


def _key(board):
    return hash(board._transposition_key())


def _tt_store(key, depth, flag, score, best_move, ply):
    """Depth-preserving TT store: never clobbers a deeper same-key entry from
    recent moves with a shallower iterative-deepening result."""
    store = score
    if store > MATE - 200:
        store += ply
    elif store < -MATE + 200:
        store -= ply
    old = TT.get(key)
    if old is None:
        if len(TT) < 2 * TT_MAX:
            TT[key] = (depth, flag, store, best_move, _gen)
    elif depth >= old[0] or (flag == EXACT and old[1] != EXACT) or old[4] < _gen - 4:
        TT[key] = (depth, flag, store, best_move or old[3], _gen)


def _victim_value(board, move):
    pt = board.piece_type_at(move.to_square)
    return PV[pt] if pt else 100  # en passant -> pawn


def order_root_moves(board, moves, prev_best):
    """Full move ordering for root_search()."""
    turn = board.turn
    enemy = board.occupied_co[not turn]
    ep = board.ep_square
    pawns = board.pawns
    ptat = board.piece_type_at
    hist = HISTORY[turn]
    scored = []
    for m in moves:
        if m == prev_best:
            scored.append((10 ** 8, m))
            continue
        fr = m.from_square
        to = m.to_square
        promo = m.promotion
        if promo:
            if (enemy >> to) & 1:
                s = 10 ** 6 + 10 * PV[ptat(to)] - ATT[1] + PV[promo]
            else:
                s = 9 * 10 ** 5 + PV[promo]
            scored.append((s, m))
        elif (enemy >> to) & 1:
            v_pv = PV[ptat(to)]
            a_pt = ptat(fr)
            mvv = 10 * v_pv - ATT[a_pt]
            if v_pv >= PV[a_pt] or see_ge(board, m, 0):
                scored.append((10 ** 6 + mvv, m))
            else:
                scored.append((-100000 + mvv, m))
        elif to == ep and ((pawns >> fr) & 1):
            scored.append((10 ** 6 + 900, m))
        else:
            scored.append((hist[fr * 64 + to], m))
    scored.sort(key=_KEY0, reverse=True)
    return [x[1] for x in scored]


def _staged_moves(board, tt_move, ply, prev_code):
    """Lazy 5-stage move generator strictly using python-chess:
    1. TT move
    2. Good captures (SEE >= 0) & quiet queen promotions
    3. Killers & countermove (no full quiet generation needed if they cut off)
    4. Remaining quiet moves (to_mask=~enemy), sorted by gravity history
    5. Bad captures (SEE < 0) & underpromotions
    Yields (move, is_quiet, allow_lmr)."""
    turn = board.turn
    own = board.occupied_co[turn]
    enemy = board.occupied_co[not turn]
    ep = board.ep_square
    pawns = board.pawns
    ptat = board.piece_type_at

    # --- Stage 1: TT move
    tt_m = None
    if tt_move is not None and board.is_legal(tt_move):
        tt_m = tt_move
        fr = tt_m.from_square
        to = tt_m.to_square
        is_cap = bool((enemy >> to) & 1) or (to == ep and bool((pawns >> fr) & 1))
        yield tt_m, (not tt_m.promotion) and (not is_cap), False

    # --- Stage 2: Good captures (SEE >= 0) & quiet queen promotions
    good_caps = []
    bad_caps = []
    for m in board.generate_legal_captures():
        if m == tt_m:
            continue
        fr = m.from_square
        to = m.to_square
        promo = m.promotion
        if promo:
            v_pv = PV[ptat(to)]
            if promo == QUEEN:
                good_caps.append((10 ** 6 + 10 * v_pv + PV[QUEEN], m))
            else:
                bad_caps.append((-50000 + 10 * v_pv + PV[promo], m))
        else:
            vic_pt = ptat(to)
            if vic_pt is None:  # en passant
                good_caps.append((10 ** 6 + 900, m))
            else:
                v_pv = PV[vic_pt]
                a_pt = ptat(fr)
                mvv = 10 * v_pv - ATT[a_pt]
                if v_pv >= PV[a_pt] or see_ge(board, m, 0):
                    good_caps.append((10 ** 6 + mvv, m))
                else:
                    bad_caps.append((-100000 + mvv, m))

    pawns_7th = pawns & own & (chess.BB_RANK_7 if turn else chess.BB_RANK_2)
    if pawns_7th:
        back_empty = (chess.BB_RANK_8 if turn else chess.BB_RANK_1) & (_BB_ALL ^ board.occupied)
        if back_empty:
            for m in board.generate_legal_moves(from_mask=pawns_7th, to_mask=back_empty):
                if m == tt_m:
                    continue
                if m.promotion == QUEEN:
                    good_caps.append((9 * 10 ** 5 + PV[QUEEN], m))
                else:
                    bad_caps.append((-60000 + PV[m.promotion], m))

    if good_caps:
        if len(good_caps) > 1:
            good_caps.sort(key=_KEY0, reverse=True)
        for _, m in good_caps:
            yield m, False, False

    # --- Stage 3: Killers & countermove (quiet moves tested via is_legal)
    k1, k2 = KILLERS[ply]
    cm = COUNTERMOVE[turn][prev_code] if prev_code >= 0 else None
    s3_0 = s3_1 = s3_2 = None
    for cand in (k1, k2, cm):
        if not cand or cand == -1 or cand == tt_m or cand == s3_0 or cand == s3_1:
            continue
        fr = cand.from_square
        to = cand.to_square
        if (not cand.promotion
                and not ((enemy >> to) & 1)
                and not (to == ep and ((pawns >> fr) & 1))
                and board.is_legal(cand)):
            if s3_0 is None:
                s3_0 = cand
            elif s3_1 is None:
                s3_1 = cand
            else:
                s3_2 = cand
            yield cand, True, False

    # --- Stage 4: Remaining quiet moves (to_mask covers all non-enemy squares, incl. Chess960 castling)
    hist = HISTORY[turn]
    not_enemy = _BB_ALL ^ enemy
    quiets = []
    for m in board.generate_legal_moves(to_mask=not_enemy):
        if m.promotion or m == tt_m or m == s3_0 or m == s3_1 or m == s3_2:
            continue
        fr = m.from_square
        to = m.to_square
        if to == ep and ((pawns >> fr) & 1):
            continue
        quiets.append((hist[fr * 64 + to], m))

    if quiets:
        if len(quiets) > 1:
            quiets.sort(key=_KEY0, reverse=True)
        for _, m in quiets:
            yield m, True, True

    # --- Stage 5: Bad captures (SEE < 0) & underpromotions
    if bad_caps:
        if len(bad_caps) > 1:
            bad_caps.sort(key=_KEY0, reverse=True)
        for _, m in bad_caps:
            yield m, False, False


# ----------------------------------------------------------------------------
# Quiescence search: captures, queen promotions, and fast first-ply safe checks
# ----------------------------------------------------------------------------
def quiesce(board, alpha, beta, ply, qd):
    _tick()

    if board.is_check():
        # In check there is no "stand pat": every legal evasion must be searched.
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply            # checkmate
        if qd >= 12 or ply >= MAX_PLY:
            return evaluate(board, alpha, beta)
        enemy = board.occupied_co[not board.turn]
        ep = board.ep_square
        pawns = board.pawns
        ptat = board.piece_type_at
        scored = []
        for m in moves:
            if m.promotion:
                scored.append((900000 + PV[m.promotion], m))
            elif (enemy >> m.to_square) & 1:
                scored.append((100000 + 10 * PV[ptat(m.to_square)] - ATT[ptat(m.from_square)], m))
            elif m.to_square == ep and ((pawns >> m.from_square) & 1):
                scored.append((100900, m))
            else:
                scored.append((0, m))
        if len(scored) > 1:
            scored.sort(key=_KEY0, reverse=True)
        for _, m in scored:
            board.push(m)
            score = -quiesce(board, -beta, -alpha, ply + 1, qd + 1)
            board.pop()
            if score >= beta:
                return beta
            if score > alpha:
                alpha = score
        return alpha

    stand = evaluate(board, alpha, beta)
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
        att = ptat(m.from_square)
        if not m.promotion:
            if stand + v + 250 < alpha:                    # delta pruning
                continue
            if v < PV[att] and not see_ge(board, m, 0):    # fast-path SEE pruning
                continue
        caps.append((10 * v - ATT[att] + (10000 if m.promotion else 0), m))

    # quiet queen promotions (only possible with a pawn on the 7th rank)
    own = board.occupied_co[turn]
    pawns_7th = board.pawns & own & (chess.BB_RANK_7 if turn else chess.BB_RANK_2)
    if pawns_7th:
        back_empty = (chess.BB_RANK_8 if turn else chess.BB_RANK_1) & (_BB_ALL ^ board.occupied)
        if back_empty:
            for m in board.generate_legal_moves(from_mask=pawns_7th, to_mask=back_empty):
                if m.promotion == QUEEN:
                    caps.append((10000 + PV[QUEEN], m))

    # first-ply safe direct checks with targeted from_mask (exact v4.0 horizon)
    if qd == 0 and stand + 180 >= alpha:
        enemy_color = not turn
        ek_bb = board.kings & board.occupied_co[enemy_color]
        if ek_bb:
            ek = ek_bb.bit_length() - 1
            occ = board.occupied
            empty = _BB_ALL ^ occ
            chk_n = _KN[ek] & empty
            chk_b = _DA[ek][_DM[ek] & occ] & empty
            chk_r = (_RA[ek][_RM[ek] & occ] | _FA[ek][_FM[ek] & occ]) & empty
            chk_q = chk_b | chk_r
            chk_p = _PA[enemy_color][ek] & empty
            chk_mask = chk_n | chk_q | chk_p
            if chk_mask:
                from_mask = 0
                if chk_n:
                    from_mask |= board.knights & own
                if chk_b:
                    from_mask |= board.bishops & own
                if chk_r:
                    from_mask |= board.rooks & own
                if chk_q:
                    from_mask |= board.queens & own
                if chk_p:
                    if turn:
                        p_from = (chk_p >> 8) | ((chk_p & chess.BB_RANK_4) >> 16)
                    else:
                        p_from = ((chk_p << 8) | ((chk_p & chess.BB_RANK_5) << 16)) & _BB_ALL
                    from_mask |= board.pawns & own & p_from
                if from_mask:
                    ep = board.ep_square
                    for m in board.generate_legal_moves(from_mask=from_mask, to_mask=chk_mask):
                        if m.promotion:
                            continue
                        to = m.to_square
                        att = ptat(m.from_square)
                        if to == ep and att == PAWN:
                            continue
                        to_bit = 1 << to
                        if ((att == KNIGHT and (to_bit & chk_n))
                                or (att == BISHOP and (to_bit & chk_b))
                                or (att == ROOK and (to_bit & chk_r))
                                or (att == QUEEN and (to_bit & chk_q))
                                or (att == PAWN and (to_bit & chk_p))):
                            if see_ge(board, m, 0):
                                caps.append((-1000 + PV[att], m))

    if len(caps) > 1:
        caps.sort(key=_KEY0, reverse=True)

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
# Negamax with alpha-beta + 5-stage lazy move generation
# ----------------------------------------------------------------------------
def negamax(board, depth, alpha, beta, ply, allow_null=True, prev_code=-1):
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
        e_depth, e_flag, e_score, tt_move, _ = entry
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

    # static-eval based pruning (disabled when under pawn threat or king danger)
    can_fut = False
    if not in_check and ply > 0 and depth <= 2 and abs(beta) < MATE - 200 and abs(alpha) < MATE - 200:
        static = evaluate(board)  # full eval: updates _last_stm_unsafe
        if not _last_stm_unsafe:
            if static - 180 * depth >= beta:                 # reverse futility pruning
                return static - 180 * depth
            if depth == 1:
                if static + 320 <= alpha:                    # depth-1 razoring
                    return quiesce(board, alpha, beta, ply, 0)
                can_fut = static + 240 <= alpha              # frontier futility

    # null-move pruning: give the opponent a free move; if we still beat beta, prune
    if (allow_null and not in_check and depth >= 3 and ply > 0 and beta < MATE - 200
            and board.occupied_co[board.turn] & ~(board.pawns | board.kings)):
        board.push(chess.Move.null())
        r = 3 if depth >= 6 else 2
        score = -negamax(board, depth - 1 - r, -beta, -beta + 1, ply + 1, False, -1)
        board.pop()
        if score >= beta:
            return beta

    turn = board.turn
    hist = HISTORY[turn]
    quiets_tried = []
    best = -INF
    best_move = None
    has_legal = False
    searched = 0

    prev_rep = REP_COUNT.get(key, 0)
    REP_COUNT[key] = prev_rep + 1

    for m, quiet, allow_lmr in _staged_moves(board, tt_move, ply, prev_code):
        has_legal = True
        m_code = m.from_square * 64 + m.to_square
        board.push(m)
        gives_chk = board.is_check()
        if can_fut and searched > 0 and quiet and not gives_chk:
            board.pop()
            continue

        if searched == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, True, m_code)
        else:
            red = 0
            if searched >= 3 and depth >= 3 and allow_lmr and not in_check and not gives_chk:
                red = 2 if (depth >= 5 and searched >= 10) else 1
            score = -negamax(board, depth - 1 - red, -alpha - 1, -alpha, ply + 1, True, m_code)
            if score > alpha and red:
                score = -negamax(board, depth - 1, -alpha - 1, -alpha, ply + 1, True, m_code)
            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, ply + 1, True, m_code)
        board.pop()
        searched += 1

        if score > best:
            best = score
            best_move = m
            if score > alpha:
                alpha = score
                if alpha >= beta:
                    if quiet:
                        ks = KILLERS[ply]
                        if ks[0] != m:
                            ks[1] = ks[0]
                            ks[0] = m
                        if prev_code >= 0:
                            COUNTERMOVE[turn][prev_code] = m
                        bonus = min(depth * depth * 16, 1600)
                        h = hist[m_code]
                        hist[m_code] = h + bonus - (h * bonus) // MAX_HIST
                        for q_code in quiets_tried:
                            qh = hist[q_code]
                            hist[q_code] = qh - bonus - (qh * bonus) // MAX_HIST
                    break
        if quiet:
            quiets_tried.append(m_code)

    if prev_rep:
        REP_COUNT[key] = prev_rep
    else:
        del REP_COUNT[key]

    if not has_legal:
        return (-MATE + ply) if in_check else 0

    if best <= orig_alpha:
        flag = UPPER
    elif best >= orig_beta:
        flag = LOWER
    else:
        flag = EXACT
    _tt_store(key, depth, flag, best, best_move, ply)
    return best


_partial = None


def _root_window(board, depth, moves, alpha, beta):
    """Search the root move list inside [alpha, beta]."""
    global _partial
    orig_alpha = alpha
    best_move = moves[0]
    best_score = -INF
    for i, m in enumerate(moves):
        m_code = m.from_square * 64 + m.to_square
        board.push(m)
        if i == 0:
            score = -negamax(board, depth - 1, -beta, -alpha, 1, True, m_code)
        else:
            score = -negamax(board, depth - 1, -alpha - 1, -alpha, 1, True, m_code)
            if alpha < score < beta:
                score = -negamax(board, depth - 1, -beta, -alpha, 1, True, m_code)
        board.pop()
        if score > best_score:
            best_score = score
            best_move = m
            if score > alpha:
                alpha = score
                _partial = (m, score)
            if alpha >= beta:
                break
    if orig_alpha < best_score < beta:
        _tt_store(_key(board), depth, EXACT, best_score, best_move, 0)
    return best_move, best_score


def root_search(board, depth, prev_best, prev_score):
    """One full-depth root iteration with aspiration windows for depth >= 3."""
    moves = order_root_moves(board, list(board.legal_moves), prev_best)
    if depth < 3 or abs(prev_score) >= MATE - 500:
        return _root_window(board, depth, moves, -INF, INF)

    delta = 35
    alpha = max(-INF, prev_score - delta)
    beta = min(INF, prev_score + delta)
    while True:
        move, score = _root_window(board, depth, moves, alpha, beta)
        if score <= alpha and alpha > -INF:
            alpha = max(-INF, alpha - delta) if delta < 300 else -INF
            delta *= 3
        elif score >= beta and beta < INF:
            beta = min(INF, beta + delta) if delta < 300 else INF
            delta *= 3
        else:
            return move, score
        if move != moves[0]:
            moves.remove(move)
            moves.insert(0, move)


# ----------------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------------
def get_move(board: chess.Board, time_limit: float) -> chess.Move:
    global _deadline, _nodes, _partial, _gen, _last_depth, _root_color
    start = time.perf_counter()
    legal = list(board.legal_moves)
    if len(legal) == 1:
        _nodes = 1
        _last_depth = 1
        return legal[0]

    _root_color = board.turn
    _gen += 1
    if len(TT) > TT_MAX:
        cutoff = _gen - 4
        stale = [k for k, v in TT.items() if v[4] < cutoff]
        for k in stale:
            del TT[k]
        if len(TT) > TT_MAX:
            TT.clear()

    if board.fullmove_number <= 1:
        for c in (0, 1):
            HISTORY[c] = [0] * 4096
            COUNTERMOVE[c] = [None] * 4096
    else:
        for c in (0, 1):
            HISTORY[c] = [h >> 1 for h in HISTORY[c]]

    # Seed O(1) repetition table from recent reversible history
    REP_COUNT.clear()
    k = _key(board)
    REP_COUNT[k] = 1
    steps = board.halfmove_clock
    if steps > 0 and board.move_stack:
        tmp = board.copy()
        while steps > 0 and tmp.move_stack:
            tmp.pop()
            k = _key(tmp)
            REP_COUNT[k] = REP_COUNT.get(k, 0) + 1
            steps -= 1

    # Round 1 (0.25s -> 0.228s), Round 2 (0.50s -> 0.460s), Round 3 (1.00s -> 0.920s)
    budget = max(0.03, min(time_limit * 0.92, time_limit - 0.022))
    _deadline = start + budget
    _nodes = 0
    _last_depth = 0
    for ks in KILLERS:
        ks[0] = ks[1] = None

    best = legal[0]
    prev_score = 0
    try:
        work = board.copy(stack=False)  # lean root copy; history already seeded in REP_COUNT
        for depth in range(1, MAX_PLY):
            _partial = None
            move, score = root_search(work, depth, best, prev_score)
            if move in legal:
                best = move
            prev_score = score
            _last_depth = depth
            if score > MATE - 200 or score < -MATE + 200:
                break
    except Timeout:
        if _partial is not None and _partial[0] in legal:
            best = _partial[0]  # use the unfinished iteration's proven-better move
    except Exception:
        pass  # never crash: fall back to best move so far

    return best if best in legal else legal[0]