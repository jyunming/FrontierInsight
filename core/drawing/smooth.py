"""A line given as points, drawn as the curve it stands for: for rods in the scene and for lines on the page.  Needs numpy only."""
import math
import numpy as np

CURVE = 30.0             # degrees: a line that turns less at each of several points is a sampled curve, else it has real corners


def unit(v):
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-12)


def runs_of_curve(q, closed):
    """Which points of a line lie on a sampled curve (several like bends one after the other), and its tangent there."""
    n = len(q)
    a, b = (np.roll(q, 1, 0), np.roll(q, -1, 0)) if closed else (np.r_[q[:1], q[:-1]], np.r_[q[1:], q[-1:]])
    d1, d2 = q - a, b - q
    l1, l2 = np.linalg.norm(d1, axis=1), np.linalg.norm(d2, axis=1)
    u1, u2 = unit(d1), unit(d2)
    turn = np.degrees(np.arccos(np.clip((u1 * u2).sum(1), -1, 1)))
    if not closed:
        turn[0] = turn[-1] = 0
    sense = np.cross(u1, u2)
    ok = (turn > .2) & (turn < CURVE)
    nxt = np.roll(np.arange(n), -1)
    like = ok & ok[nxt] & ((sense * sense[nxt]).sum(1) > 0) & (np.maximum(turn, turn[nxt]) < 4.5 * np.minimum(turn, turn[nxt]) + 1) & (l2 < 2.2 * np.minimum(np.where(l1 > 0, l1, np.inf), np.where(l2[nxt] > 0, l2[nxt], np.inf)))      # a long straight piece between two bends stays straight
    if not closed:
        like[-1] = False
    piece = np.zeros(n, bool)                                # piece[i]: from point i to the next lies on a curve
    i0 = 0
    if closed and not like.all():
        i0 = int(np.argmin(like)) + 1
    i = 0
    while i < n:
        j = i
        while j < n and like[(i0 + j) % n]:
            j += 1
        if j - i >= 3:
            for k in range(i, j):
                piece[(i0 + k) % n] = True
        i = max(j, i + 1)
    on = piece | np.roll(piece, 1) if closed else piece | np.r_[False, piece[:-1]]
    # the first and the last piece of a curve reach to the neighbour that is no bend itself
    t = unit(u1 * l2[:, None] + u2 * l1[:, None])
    med = np.median(l2[piece]) if piece.any() else 0
    grow_ = piece.copy()
    for i in np.nonzero(on)[0]:
        for k, e in ((i, (i + 1) % n), ((i - 1) % n, (i - 1) % n)):
            if (closed or 0 <= k < n - 1) and not grow_[k] and l2[k] < 1.7 * med and (turn[e] < CURVE):
                grow_[k] = True
    return grow_, t, turn, u1, u2


def smooth_line(q, closed, room, r, corner=None):
    """The same line with its curves drawn fine and its corners a little round; at least the middle half of each straight piece stays as it is."""
    n = len(q)
    if n < 3:
        return q
    piece, t, turn, u1, u2 = runs_of_curve(q, closed)
    out = []
    last = n if closed else n - 1
    for i in range(last):
        a, b = q[i], q[(i + 1) % n]
        out.append(a)
        if piece[i]:
            L = np.linalg.norm(b - a)
            j, d = (i + 1) % n, (b - a) / max(L, 1e-9)
            ta = t[i] if (piece[i - 1] if i or closed else False) else None
            tb = t[j] if piece[j] and (closed or j < n - 1) else None
            if ta is None and tb is None:
                continue
            ta = 2 * (tb @ d) * d - tb if ta is None else ta             # as in a circle
            tb = 2 * (ta @ d) * d - ta if tb is None else tb
            bow = math.acos(max(-1, min(1, float(ta @ tb))))
            k = min(12, max(1, math.ceil(math.sqrt(L * bow / 8 / room))))
            s = (np.arange(1, k) / k)[:, None]
            out += list((2 * s ** 3 - 3 * s ** 2 + 1) * a + (s ** 3 - 2 * s ** 2 + s) * L * ta + (3 * s ** 2 - 2 * s ** 3) * b + (s ** 3 - s ** 2) * L * tb)
    if not closed:
        out.append(q[-1])
    return corners(np.array(out), closed, r, corner) if r else np.array(out)


def corners(q, closed, r, corner=None):
    n, out = len(q), []
    for i in range(n):
        if not closed and i in (0, n - 1):
            out.append(q[i])
            continue
        a, b, c = q[i - 1], q[i], q[(i + 1) % n]
        u, w = a - b, c - b
        lu, lw = np.linalg.norm(u), np.linalg.norm(w)
        cos = float(np.clip(-(u @ w) / max(lu * lw, 1e-12), -1, 1))
        turn = math.acos(cos)
        if math.degrees(turn) < 14:
            out.append(b)
            continue
        k = min(corner, .48 * lu, .48 * lw) if corner else min(r * 1.1 * math.tan(min(turn, 2.4) / 2), .2 * lu, .2 * lw)
        p0, p1 = b + u / lu * k, b + w / lw * k
        m = max(3, int(math.degrees(turn) / 7))
        s = np.linspace(0, 1, m + 1)[:, None]
        out += list((1 - s) ** 2 * p0 + 2 * s * (1 - s) * b + s * s * p1)
    return np.array(out)


def smooth_flat(q, closed=False, room=.006):
    """The same for a line on the page (N x 2, mm); its real corners stay sharp."""
    q = np.array(q, float)
    keep = np.r_[True, np.linalg.norm(np.diff(q, axis=0), axis=1) > 1e-6]
    if keep.sum() < 5:
        return q
    return smooth_line(np.c_[q[keep], np.zeros(keep.sum())], closed, room, 0)[:, :2]
