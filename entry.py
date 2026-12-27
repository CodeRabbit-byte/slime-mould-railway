import json
import math
import sys
import threading
import time

import numpy as np
from numba import njit
from scipy.sparse.csgraph import minimum_spanning_tree
from scipy.spatial.distance import cdist

PEOPLE_NEAR, DETOUR, CUT_OFF = 0.737, 1.39, 0.033
SLOTS = 420
START_STEPS = 1500000
ROUNDS, ROUND_STEPS, HOT, COLD = 4, 250000, 0.5, 0.02
LAST_ROUND_BEGINS = 330
MAXD = 12
R2 = 0.9994 ** 2


def bin_people(people):
    X = np.asarray(people, float)
    gx = np.clip(np.floor(X[:, 0] + 32).astype(np.int64), 0, 63)
    gy = np.clip(np.floor(X[:, 1] + 32).astype(np.int64), 0, 63)
    key = gy * 64 + gx
    order = np.argsort(key, kind="stable")
    start = np.searchsorted(key[order], np.arange(64 * 64 + 1))
    return X[order, 0].copy(), X[order, 1].copy(), X[order, 2] / X[:, 2].sum(), start.astype(np.int64)


@njit(nogil=True)
def seg_d2(px, py, ax, ay, bx, by):
    dx, dy = bx - ax, by - ay
    l2 = dx * dx + dy * dy
    t = 0.0
    if l2 > 0:
        t = ((px - ax) * dx + (py - ay) * dy) / l2
        t = 0.0 if t < 0 else (1.0 if t > 1 else t)
    ex, ey = ax + t * dx - px, ay + t * dy - py
    return ex * ex + ey * ey


@njit(nogil=True)
def cover(ax, ay, bx, by, s, cx, cy, cw, start, cnt):
    got = 0.0
    if ay > by:
        ax, ay, bx, by = bx, by, ax, ay
    dy = by - ay
    r0 = max(0, int(math.floor(ay - 1 + 32)))
    r1 = min(63, int(math.floor(by + 1 + 32)))
    for r in range(r0, r1 + 1):
        lo, hi = r - 32 - 1.0, r - 32 + 2.0
        if dy > 1e-9:
            t0 = max(0.0, (lo - ay) / dy)
            t1 = min(1.0, (hi - ay) / dy)
            if t0 > t1:
                continue
            xa, xb = ax + (bx - ax) * t0, ax + (bx - ax) * t1
        else:
            xa, xb = ax, bx
        if xa > xb:
            xa, xb = xb, xa
        c0 = max(0, int(math.floor(xa - 1 + 32)))
        c1 = min(63, int(math.floor(xb + 1 + 32)))
        for k in range(start[r * 64 + c0], start[r * 64 + c1 + 1]):
            if seg_d2(cx[k], cy[k], ax, ay, bx, by) <= R2:
                if s > 0:
                    if cnt[k] == 0:
                        got += cw[k]
                    cnt[k] += 1
                else:
                    cnt[k] -= 1
                    if cnt[k] == 0:
                        got -= cw[k]
    return got


@njit(nogil=True)
def measure(n, npk, X, adj, deg, inv, wsum, wpair, held, B):
    keep, cadj, clen, cdeg, dist, hk, hn, seenv, disc, low, below, st, ptr, par, idx = B
    m = 0
    alive = 0
    for i in range(n):
        idx[i] = -1
        if deg[i] > 0:
            alive += 1
            if i < npk or deg[i] != 2:
                idx[i] = m
                keep[m] = i
                m += 1
        elif i < npk:
            return 1e9, 1.0, 0.0
    inner = 0
    for a in range(m):
        u = keep[a]
        cdeg[a] = deg[u]
        for j in range(deg[u]):
            prev, cur = u, adj[u, j]
            L = math.sqrt((X[u, 0] - X[cur, 0]) ** 2 + (X[u, 1] - X[cur, 1]) ** 2)
            while idx[cur] < 0:
                inner += 1
                nx = adj[cur, 0] if adj[cur, 0] != prev else adj[cur, 1]
                L += math.sqrt((X[nx, 0] - X[cur, 0]) ** 2 + (X[nx, 1] - X[cur, 1]) ** 2)
                prev, cur = cur, nx
            cadj[a, j] = idx[cur]
            clen[a, j] = L
    if m + inner // 2 != alive:
        return 1e9, 1.0, 0.0
    det = 0.0
    for s in range(npk):
        src = idx[s]
        for i in range(m):
            dist[i] = 1e18
        dist[src] = 0.0
        hk[0] = 0.0
        hn[0] = src
        size = 1
        while size > 0:
            d, u = hk[0], hn[0]
            size -= 1
            kd, kn = hk[size], hn[size]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and hk[c + 1] < hk[c]:
                    c += 1
                if hk[c] >= kd:
                    break
                hk[i] = hk[c]
                hn[i] = hn[c]
                i = c
            hk[i] = kd
            hn[i] = kn
            if d > dist[u]:
                continue
            for j in range(cdeg[u]):
                v = cadj[u, j]
                nd = d + clen[u, j]
                if nd < dist[v]:
                    dist[v] = nd
                    i = size
                    size += 1
                    while i > 0:
                        p = (i - 1) // 2
                        if hk[p] <= nd:
                            break
                        hk[i] = hk[p]
                        hn[i] = hn[p]
                        i = p
                    hk[i] = nd
                    hn[i] = v
        if s == 0:
            for i in range(m):
                if dist[i] > 1e17:
                    return 1e9, 1.0, 0.0
        for t in range(s + 1, npk):
            det += dist[idx[t]] * inv[s, t] * wpair[s, t]
    det /= wsum
    total = 0.0
    for i in range(npk):
        total += held[i]
    for i in range(m):
        disc[i] = 0
        below[i] = held[keep[i]] if keep[i] < npk else 0.0
        ptr[i] = 0
        par[i] = -1
    tick = 1
    st[0] = 0
    disc[0] = low[0] = tick
    sp = 1
    cut = 0.0
    while sp > 0:
        u = st[sp - 1]
        if ptr[u] < cdeg[u]:
            j = ptr[u]
            ptr[u] += 1
            v = cadj[u, j]
            if par[u] == u * MAXD + j:
                continue
            if v == u:
                continue
            if disc[v] == 0:
                tick += 1
                disc[v] = low[v] = tick
                for q in range(cdeg[v]):
                    if cadj[v, q] == u and clen[v, q] - clen[u, j] < 1e-9 and clen[u, j] - clen[v, q] < 1e-9:
                        par[v] = v * MAXD + q
                        break
                seenv[v] = j
                st[sp] = v
                sp += 1
            elif disc[v] < low[u]:
                low[u] = disc[v]
        else:
            sp -= 1
            if sp > 0:
                p = st[sp - 1]
                if low[u] < low[p]:
                    low[p] = low[u]
                if low[u] > disc[p] and below[u] > 1e-9 and below[u] < total - 1e-9:
                    cut += clen[p, seenv[u]]
                below[p] += below[u]
    return det, cut, 1.0


@njit(nogil=True)
def measure2(n, npk, X, adj, deg, inv, wsum, wpair, held, B, F):
    rd, up, upd, order, hub, hid, ca, da, cb, db, cid, cpos, vec, hd, hadj, hlen, hdeg, clen2, root, dep, hv, mark, mdist, bel = F
    top = 0
    alive = 0
    for i in range(n):
        rd[i] = deg[i]
        up[i] = -1
        hid[i] = -1
        cid[i] = -1
        bel[i] = held[i] if i < npk else 0.0
        if deg[i] > 0:
            alive += 1
        elif i < npk:
            return 1e9, 1.0, 0.0
        if deg[i] == 1:
            order[top] = i
            top += 1
    tot = 0.0
    for i in range(npk):
        tot += held[i]
    cut = 0.0
    q = 0
    while q < top:
        u = order[q]
        q += 1
        if rd[u] == 0:
            return measure(n, npk, X, adj, deg, inv, wsum, wpair, held, B)
        for j in range(deg[u]):
            v = adj[u, j]
            if up[v] < 0 or up[v] != u:
                if up[v] >= 0:
                    continue
                w = math.sqrt((X[u, 0] - X[v, 0]) ** 2 + (X[u, 1] - X[v, 1]) ** 2)
                up[u] = v
                upd[u] = w
                rd[u] = 0
                rd[v] -= 1
                if bel[u] > 1e-9 and bel[u] < tot - 1e-9:
                    cut += w
                bel[v] += bel[u]
                if rd[v] == 1:
                    order[top] = v
                    top += 1
                break
    H = 0
    for i in range(n):
        if rd[i] >= 3:
            hid[i] = H
            hub[H] = i
            H += 1
    if H == 0:
        return measure(n, npk, X, adj, deg, inv, wsum, wpair, held, B)
    seen = H + top
    nch = 0
    for a in range(H):
        u = hub[a]
        hdeg[a] = 0
        ca[u] = cb[u] = a
        da[u] = db[u] = 0.0
    for a in range(H):
        u = hub[a]
        for j in range(deg[u]):
            v = adj[u, j]
            if up[v] == u and rd[v] == 0:
                continue
            if hid[v] >= 0:
                if v > u:
                    w = math.sqrt((X[u, 0] - X[v, 0]) ** 2 + (X[u, 1] - X[v, 1]) ** 2)
                    b = hid[v]
                    hadj[a, hdeg[a]] = b; hlen[a, hdeg[a]] = w; hdeg[a] += 1
                    hadj[b, hdeg[b]] = a; hlen[b, hdeg[b]] = w; hdeg[b] += 1
                continue
            if cid[v] >= 0:
                continue
            prev, cur = u, v
            L = 0.0
            hb = 0.0
            while hid[cur] < 0:
                L += math.sqrt((X[prev, 0] - X[cur, 0]) ** 2 + (X[prev, 1] - X[cur, 1]) ** 2)
                cid[cur] = nch
                ca[cur] = a
                da[cur] = L
                seen += 1
                hb += bel[cur]
                nx = -1
                for z in range(deg[cur]):
                    y = adj[cur, z]
                    if y != prev and rd[y] > 0:
                        nx = y
                        break
                prev, cur = cur, nx
            L += math.sqrt((X[prev, 0] - X[cur, 0]) ** 2 + (X[prev, 1] - X[cur, 1]) ** 2)
            b = hid[cur]
            clen2[nch] = L
            cur2, pr2 = prev, cur
            while hid[cur2] < 0:
                cb[cur2] = b
                db[cur2] = L - da[cur2]
                nx = -1
                for z in range(deg[cur2]):
                    y = adj[cur2, z]
                    if y != pr2 and rd[y] > 0:
                        nx = y
                        break
                pr2, cur2 = cur2, nx
            nch += 1
            if hdeg[a] >= MAXD or hdeg[b] >= MAXD:
                return measure(n, npk, X, adj, deg, inv, wsum, wpair, held, B)
            hadj[a, hdeg[a]] = b; hlen[a, hdeg[a]] = L; hdeg[a] += 1
            hadj[b, hdeg[b]] = a; hlen[b, hdeg[b]] = L; hdeg[b] += 1
    if seen != alive:
        return 1e9, 1.0, 0.0
    hk, hn = B[5], B[6]
    for s in range(H):
        for i in range(H):
            hd[s, i] = 1e18
        hd[s, s] = 0.0
        hk[0] = 0.0
        hn[0] = s
        size = 1
        while size > 0:
            d, u = hk[0], hn[0]
            size -= 1
            kd, kn = hk[size], hn[size]
            i = 0
            while True:
                c = 2 * i + 1
                if c >= size:
                    break
                if c + 1 < size and hk[c + 1] < hk[c]:
                    c += 1
                if hk[c] >= kd:
                    break
                hk[i] = hk[c]
                hn[i] = hn[c]
                i = c
            hk[i] = kd
            hn[i] = kn
            if d > hd[s, u]:
                continue
            for j in range(hdeg[u]):
                v = hadj[u, j]
                nd = d + hlen[u, j]
                if nd < hd[s, v]:
                    hd[s, v] = nd
                    i = size
                    size += 1
                    while i > 0:
                        p = (i - 1) // 2
                        if hk[p] <= nd:
                            break
                        hk[i] = hk[p]
                        hn[i] = hn[p]
                        i = p
                    hk[i] = nd
                    hn[i] = v
        if s == 0:
            for i in range(H):
                if hd[0, i] > 1e17:
                    return 1e9, 1.0, 0.0
    for i in range(npk):
        u = i
        d = 0.0
        while rd[u] == 0:
            d += upd[u]
            u = up[u]
        root[i] = u
        dep[i] = d
        a, b = ca[u], cb[u]
        x, y = da[u] + d, db[u] + d
        for h in range(H):
            p1, p2 = x + hd[a, h], y + hd[b, h]
            vec[i, h] = p1 if p1 < p2 else p2
    det = 0.0
    for i in range(npk):
        ri = root[i]
        ci = cid[ri]
        marked = False
        for j in range(i + 1, npk):
            rj = root[j]
            if ri == rj:
                if not marked:
                    marked = True
                    u = i
                    d = 0.0
                    mark[u] = i + 1
                    mdist[u] = 0.0
                    while u != ri:
                        d += upd[u]
                        u = up[u]
                        mark[u] = i + 1
                        mdist[u] = d
                u = j
                d = 0.0
                while mark[u] != i + 1:
                    d += upd[u]
                    u = up[u]
                d += mdist[u]
            else:
                p1 = vec[i, ca[rj]] + da[rj]
                p2 = vec[i, cb[rj]] + db[rj]
                d = (p1 if p1 < p2 else p2) + dep[j]
                if ci >= 0 and ci == cid[rj]:
                    p3 = abs(da[ri] - da[rj]) + dep[i] + dep[j]
                    if p3 < d:
                        d = p3
            det += d * inv[i, j] * wpair[i, j]
        if marked:
            u = i
            while u != ri:
                mark[u] = 0
                u = up[u]
            mark[ri] = 0
    det /= wsum
    disc, low, below, st, ptr, par, seenv = B[8], B[9], B[10], B[11], B[12], B[13], B[7]
    for a in range(H):
        disc[a] = 0
        ptr[a] = 0
        par[a] = -1
        below[a] = bel[hub[a]]
    for i in range(n):
        if cid[i] >= 0 and bel[i] > 0:
            below[ca[i]] += bel[i] * 1e-6
    tick = 1
    st[0] = 0
    disc[0] = low[0] = 1
    sp = 1
    while sp > 0:
        u = st[sp - 1]
        if ptr[u] < hdeg[u]:
            j = ptr[u]
            ptr[u] += 1
            v = hadj[u, j]
            if v == u:
                continue
            if v == par[u]:
                m = 0
                for z in range(hdeg[u]):
                    if hadj[u, z] == v:
                        m += 1
                if m == 1:
                    continue
            if disc[v] == 0:
                tick += 1
                disc[v] = low[v] = tick
                par[v] = u
                seenv[v] = j
                st[sp] = v
                sp += 1
            elif disc[v] < low[u]:
                low[u] = disc[v]
        else:
            sp -= 1
            if sp > 0:
                p = st[sp - 1]
                if low[u] < low[p]:
                    low[p] = low[u]
                if low[u] > disc[p]:
                    cut += hlen[p, seenv[u]]
    return det, cut, 1.0


@njit(nogil=True)
def work(n, npk):
    return (np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64), np.zeros(n, np.int64),
            np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64), np.zeros(n),
            np.zeros(n, np.int64), np.zeros(n), np.zeros((npk, n)), np.zeros((n, n)), np.zeros((n, MAXD), np.int64),
            np.zeros((n, MAXD)), np.zeros(n, np.int64), np.zeros(n * MAXD), np.zeros(npk, np.int64), np.zeros(npk),
            np.zeros(1), np.zeros(n, np.int64), np.zeros(n), np.zeros(n))


@njit(nogil=True)
def anneal(seed, steps, T0, T1, npk, X, adj, deg, cx, cy, cw, start, inv, wpair, held,
           Pt, Dt, Ct, lam0, best_X, best_adj, best_deg, trace):
    np.random.seed(seed)
    n = len(X)
    cnt = np.zeros(len(cx), np.int64)
    B = (np.zeros(n, np.int64), np.zeros((n, MAXD), np.int64), np.zeros((n, MAXD)), np.zeros(n, np.int64),
         np.zeros(n), np.zeros(n * MAXD), np.zeros(n * MAXD, np.int64), np.zeros(n, np.int64),
         np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n), np.zeros(n, np.int64),
         np.zeros(n, np.int64), np.zeros(n, np.int64), np.zeros(n, np.int64))
    F = work(n, npk)
    wsum = 0.0
    for i in range(npk):
        for j in range(i + 1, npk):
            wsum += wpair[i, j]
    L = 0.0
    P = 0.0
    for u in range(n):
        for j in range(deg[u]):
            v = adj[u, j]
            if u < v:
                L += math.sqrt((X[u, 0] - X[v, 0]) ** 2 + (X[u, 1] - X[v, 1]) ** 2)
                P += cover(X[u, 0], X[u, 1], X[v, 0], X[v, 1], 1, cx, cy, cw, start, cnt)
    D, C, ok = measure2(n, npk, X, adj, deg, inv, wsum, wpair, held, B, F)
    lp, ld, lc = lam0[0], lam0[1], lam0[2]
    best = 1e18
    log_op = np.zeros(200, np.int64)
    log_a = np.zeros(200, np.int64)
    log_b = np.zeros(200, np.int64)
    log_x = np.zeros((200, 2))
    vp = vd = vc = 0.0
    nc = len(cx)
    tried = np.zeros(12, np.int64)
    acc = np.zeros(12, np.int64)
    old = np.zeros(MAXD, np.int64)
    ncut = np.zeros(1)
    for step in range(steps):
        T = T0 * (T1 / T0) ** (step / steps)
        k = 0
        dL = 0.0
        dP = 0.0
        r = np.random.random()
        eop = np.zeros(0, np.int64)
        mv = -1
        a1 = b1 = a2 = b2 = -1
        u = int(np.random.random() * n)
        while deg[u] == 0:
            u = int(np.random.random() * n)
        v = adj[u, int(np.random.random() * deg[u])]
        ops = 0
        scale = 0.05 + 1.2 * np.random.random() ** 2
        if r < 0.36:
            if u < npk:
                u = v
            if u < npk:
                continue
            mv = 0
        elif r < 0.44:
            mv = 1
        elif r < 0.52:
            mv = 2
        elif r < 0.60:
            mv = 3
        elif r < 0.70:
            mv = 4
        elif r < 0.78:
            mv = 5
        elif r < 0.86:
            mv = 6
        elif r < 0.91:
            mv = 7
        elif r < 0.96:
            mv = 8
        else:
            mv = 9
        free = -1
        if mv in (2, 4, 6, 7, 8):
            f = npk + int(np.random.random() * (n - npk))
            for q in range(n - npk):
                if deg[f] == 0:
                    free = f
                    break
                f += 1
                if f == n:
                    f = npk
            if free < 0:
                continue
        q = 0
        if mv == 0:
            nd = deg[u]
            for j in range(nd):
                old[j] = adj[u, j]
            for j in range(nd):
                log_op[q] = -1; log_a[q] = u; log_b[q] = old[j]; q += 1
            log_op[q] = 2; log_a[q] = u
            log_x[q, 0] = min(30.0, max(-30.0, X[u, 0] + scale * np.random.normal()))
            log_x[q, 1] = min(30.0, max(-30.0, X[u, 1] + scale * np.random.normal())); q += 1
            for j in range(nd):
                log_op[q] = 1; log_a[q] = u; log_b[q] = old[j]; q += 1
        elif mv == 1:
            log_op[q] = -1; log_a[q] = u; log_b[q] = v; q += 1
        elif mv == 2:
            f = free
            t = 0.2 + 0.6 * np.random.random()
            log_op[q] = -1; log_a[q] = u; log_b[q] = v; q += 1
            log_op[q] = 2; log_a[q] = f
            log_x[q, 0] = min(30.0, max(-30.0, X[u, 0] + t * (X[v, 0] - X[u, 0]) + scale * np.random.normal()))
            log_x[q, 1] = min(30.0, max(-30.0, X[u, 1] + t * (X[v, 1] - X[u, 1]) + scale * np.random.normal())); q += 1
            log_op[q] = 1; log_a[q] = u; log_b[q] = f; q += 1
            log_op[q] = 1; log_a[q] = v; log_b[q] = f; q += 1
        elif mv == 3:
            if u < npk or deg[u] != 2:
                u = v
            if u < npk or deg[u] > 2:
                continue
            a = adj[u, 0]
            log_op[q] = -1; log_a[q] = u; log_b[q] = a; q += 1
            if deg[u] == 2:
                b = adj[u, 1]
                log_op[q] = -1; log_a[q] = u; log_b[q] = b; q += 1
                log_op[q] = 1; log_a[q] = a; log_b[q] = b; q += 1
        elif mv == 4 or mv == 6:
            c = int(np.random.random() * nc)
            for z in range(12):
                c2 = int(np.random.random() * nc)
                if (cnt[c2] == 0) and (cnt[c] > 0 or cw[c2] > cw[c]):
                    c = c2
                if z > 3 and cnt[c] == 0 and np.random.random() < 0.3:
                    break
            if cnt[c] > 0:
                continue
            bd, ba, bb = 1e18, -1, -1
            for a in range(n):
                for j in range(deg[a]):
                    b = adj[a, j]
                    if a < b:
                        d2 = seg_d2(cx[c], cy[c], X[a, 0], X[a, 1], X[b, 0], X[b, 1]) * (0.6 + 0.8 * np.random.random())
                        if d2 < bd:
                            bd, ba, bb = d2, a, b
            f = free
            dd = math.sqrt(bd)
            px, py = cx[c], cy[c]
            if mv == 4 or bd > 1e8:
                t = 0.0
                ex, ey = X[bb, 0] - X[ba, 0], X[bb, 1] - X[ba, 1]
                l2 = ex * ex + ey * ey
                if l2 > 0:
                    t = min(1.0, max(0.0, ((px - X[ba, 0]) * ex + (py - X[ba, 1]) * ey) / l2))
                gx, gy = X[ba, 0] + t * ex, X[ba, 1] + t * ey
                pull = min(1.0, max(0.0, 1 - 0.95 * np.random.random() / max(dd, 0.3)))
                log_op[q] = -1; log_a[q] = ba; log_b[q] = bb; q += 1
                log_op[q] = 2; log_a[q] = f
                log_x[q, 0] = gx + (px - gx) * pull; log_x[q, 1] = gy + (py - gy) * pull; q += 1
                log_op[q] = 1; log_a[q] = ba; log_b[q] = f; q += 1
                log_op[q] = 1; log_a[q] = bb; log_b[q] = f; q += 1
            else:
                da = (px - X[ba, 0]) ** 2 + (py - X[ba, 1]) ** 2
                db = (px - X[bb, 0]) ** 2 + (py - X[bb, 1]) ** 2
                g = ba if da < db else bb
                dg = math.sqrt(min(da, db))
                pull = min(1.0, max(0.05, 1 - 0.95 * np.random.random() / max(dg, 0.3)))
                log_op[q] = 2; log_a[q] = f
                log_x[q, 0] = X[g, 0] + (px - X[g, 0]) * pull; log_x[q, 1] = X[g, 1] + (py - X[g, 1]) * pull; q += 1
                log_op[q] = 1; log_a[q] = g; log_b[q] = f; q += 1
        elif mv == 5:
            w = adj[v, int(np.random.random() * deg[v])]
            if w == u:
                continue
            log_op[q] = -1; log_a[q] = u; log_b[q] = v; q += 1
            log_op[q] = 1; log_a[q] = u; log_b[q] = w; q += 1
        elif mv == 7:
            w = adj[u, int(np.random.random() * deg[u])]
            if w == v:
                continue
            f = free
            s1, s2 = np.random.random(), np.random.random()
            s1, s2 = s1 * 0.7, s2 * 0.7
            log_op[q] = -1; log_a[q] = u; log_b[q] = v; q += 1
            log_op[q] = -1; log_a[q] = u; log_b[q] = w; q += 1
            log_op[q] = 2; log_a[q] = f
            log_x[q, 0] = X[u, 0] + 0.5 * s1 * (X[v, 0] - X[u, 0]) + 0.5 * s2 * (X[w, 0] - X[u, 0])
            log_x[q, 1] = X[u, 1] + 0.5 * s1 * (X[v, 1] - X[u, 1]) + 0.5 * s2 * (X[w, 1] - X[u, 1]); q += 1
            log_op[q] = 1; log_a[q] = u; log_b[q] = f; q += 1
            log_op[q] = 1; log_a[q] = v; log_b[q] = f; q += 1
            log_op[q] = 1; log_a[q] = w; log_b[q] = f; q += 1
        elif mv == 8:
            bd, ba, bb = 1e18, -1, -1
            for a in range(n):
                for j in range(deg[a]):
                    b = adj[a, j]
                    if a < b and a != u and b != u:
                        d2 = seg_d2(X[u, 0], X[u, 1], X[a, 0], X[a, 1], X[b, 0], X[b, 1]) * (0.2 + 1.6 * np.random.random())
                        if d2 < bd:
                            bd, ba, bb = d2, a, b
            if ba < 0:
                continue
            f = free
            ex, ey = X[bb, 0] - X[ba, 0], X[bb, 1] - X[ba, 1]
            l2 = ex * ex + ey * ey
            t = 0.0
            if l2 > 0:
                t = min(1.0, max(0.0, ((X[u, 0] - X[ba, 0]) * ex + (X[u, 1] - X[ba, 1]) * ey) / l2))
            if t < 0.05 or t > 0.95:
                g = ba if t < 0.05 else bb
                log_op[q] = 1; log_a[q] = u; log_b[q] = g; q += 1
            else:
                log_op[q] = -1; log_a[q] = ba; log_b[q] = bb; q += 1
                log_op[q] = 2; log_a[q] = f; log_x[q, 0] = X[ba, 0] + t * ex; log_x[q, 1] = X[ba, 1] + t * ey; q += 1
                log_op[q] = 1; log_a[q] = ba; log_b[q] = f; q += 1
                log_op[q] = 1; log_a[q] = bb; log_b[q] = f; q += 1
                log_op[q] = 1; log_a[q] = u; log_b[q] = f; q += 1
            if np.random.random() < 0.6 and deg[u] > 1:
                log_op[q] = -1; log_a[q] = u; log_b[q] = v; q += 1
        else:
            if u < npk:
                u, v = v, u
            if u < npk:
                continue
            nd = deg[u]
            for j in range(nd):
                old[j] = adj[u, j]
            for j in range(nd):
                log_op[q] = -1; log_a[q] = u; log_b[q] = old[j]; q += 1
            for j in range(nd):
                if old[j] != v:
                    log_op[q] = 1; log_a[q] = v; log_b[q] = old[j]; q += 1
        tried[mv] += 1
        done = 0
        bad = False
        for z in range(q):
            op, a, b = log_op[z], log_a[z], log_b[z]
            if op == 2:
                ox, oy = X[a, 0], X[a, 1]
                X[a, 0], X[a, 1] = log_x[z, 0], log_x[z, 1]
                log_x[z, 0], log_x[z, 1] = ox, oy
            else:
                pos = -1
                for j in range(deg[a]):
                    if adj[a, j] == b:
                        pos = j
                        break
                if op == 1:
                    if pos >= 0 or a == b:
                        log_op[z] = 0
                        done += 1
                        continue
                    if deg[a] >= MAXD - 1 or deg[b] >= MAXD - 1:
                        bad = True
                        break
                    adj[a, deg[a]] = b
                    deg[a] += 1
                    adj[b, deg[b]] = a
                    deg[b] += 1
                else:
                    if pos < 0:
                        log_op[z] = 0
                        done += 1
                        continue
                    deg[a] -= 1
                    adj[a, pos] = adj[a, deg[a]]
                    for j in range(deg[b]):
                        if adj[b, j] == a:
                            deg[b] -= 1
                            adj[b, j] = adj[b, deg[b]]
                            break
                dL += op * math.sqrt((X[a, 0] - X[b, 0]) ** 2 + (X[a, 1] - X[b, 1]) ** 2)
                dP += cover(X[a, 0], X[a, 1], X[b, 0], X[b, 1], op, cx, cy, cw, start, cnt)
            done += 1
        cur = L + lp * max(0.0, Pt - P) + ld * max(0.0, D - Dt) + lc * max(0.0, C / L - Ct)
        lim = cur - T * math.log(np.random.random() + 1e-300)
        nL, nP = L + dL, P + dP
        yes = False
        if not bad and nL + lp * max(0.0, Pt - nP) <= lim:
            nD, nC, ok = measure2(n, npk, X, adj, deg, inv, wsum, wpair, held, B, F)
            if ok > 0:
                new = nL + lp * max(0.0, Pt - nP) + ld * max(0.0, nD - Dt) + lc * max(0.0, nC / nL - Ct)
                yes = new <= lim
        if yes:
            L, P, D, C = nL, nP, nD, nC
            acc[mv] += 1
            if P >= Pt and D <= Dt and C <= Ct * L and L < best - 1e-9:
                best = L
                best_X[:] = X
                best_adj[:] = adj
                best_deg[:] = deg
        else:
            for z in range(done - 1, -1, -1):
                op, a, b = log_op[z], log_a[z], log_b[z]
                if op == 2:
                    X[a, 0], X[a, 1] = log_x[z, 0], log_x[z, 1]
                elif op != 0:
                    cover(X[a, 0], X[a, 1], X[b, 0], X[b, 1], -op, cx, cy, cw, start, cnt)
                    if op == 1:
                        for j in range(deg[a]):
                            if adj[a, j] == b:
                                deg[a] -= 1
                                adj[a, j] = adj[a, deg[a]]
                                break
                        for j in range(deg[b]):
                            if adj[b, j] == a:
                                deg[b] -= 1
                                adj[b, j] = adj[b, deg[b]]
                                break
                    else:
                        adj[a, deg[a]] = b
                        deg[a] += 1
                        adj[b, deg[b]] = a
                        deg[b] += 1
        if step % 200 == 0:
            up, dn = 1.01, 1 / 1.007
            lp = min(6000.0, max(150.0, lp * (up if P < Pt else dn)))
            ld = min(6000.0, max(20.0, ld * (up if D > Dt else dn)))
            lc = min(6000.0, max(5.0, lc * (up if C > Ct * L else dn)))
        if step % (steps // 20) == 0:
            z = step // (steps // 20)
            if z < 20:
                trace[z] = (L, P, D, C / L, best, lp, ld, lc)
    lam0[0], lam0[1], lam0[2] = lp, ld, lc
    return best, tried, acc


class Problem:
    def __init__(self, city, people_near):
        self.peaks = np.array(city["peaks"], float)
        self.k = len(self.peaks)
        self.cells = bin_people(city["people"])
        gap = cdist(self.peaks, self.peaks)
        self.tree = minimum_spanning_tree(gap).tocoo()
        np.fill_diagonal(gap, 1.0)
        self.inv = 1.0 / gap
        self.pairs = np.ones((self.k, self.k))
        self.held = np.ones(self.k)
        self.targets = (people_near, DETOUR, CUT_OFF)

    def shortest_tree(self):
        X = np.zeros((SLOTS, 2))
        X[:self.k] = self.peaks
        adj, deg = np.zeros((SLOTS, MAXD), np.int64), np.zeros(SLOTS, np.int64)
        for a, b in zip(self.tree.row, self.tree.col):
            adj[a, deg[a]] = b
            deg[a] += 1
            adj[b, deg[b]] = a
            deg[b] += 1
        return X, adj, deg

    def run(self, seed, steps, hot, state, lam):
        X, adj, deg = (s.copy() for s in state)
        best, lam = (X.copy(), adj.copy(), deg.copy()), lam.copy()
        km, _, _ = anneal(seed, steps, hot, COLD, self.k, X, adj, deg, *self.cells, self.inv, self.pairs, self.held,
                          *self.targets, lam, *best, np.zeros((20, 8)))
        return km, best, lam

    def both(self, jobs):
        out = [None] * len(jobs)

        def go(i):
            out[i] = self.run(*jobs[i])
        threads = [threading.Thread(target=go, args=(i,)) for i in range(len(jobs))]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return out


def solve(problem, began, share):
    lam = np.array([600.0, 200.0, 50.0])
    first = [(100 + j, START_STEPS // share, 3.0, problem.shortest_tree(), lam) for j in range(2)]
    pool = sorted(problem.both(first), key=lambda t: t[0])
    for r in range(ROUNDS):
        if time.time() - began > LAST_ROUND_BEGINS:
            break
        hot = HOT * (1 - r / ROUNDS) + 0.1 * r / ROUNDS
        turn = [(r + j) % len(pool) for j in range(2)]
        new = problem.both([(500 + 2 * r + j, ROUND_STEPS // share, hot, pool[i][1], pool[i][2]) for j, i in enumerate(turn)])
        for i, x in zip(turn, new):
            if x[0] < pool[i][0]:
                pool[i] = x
        if r == ROUNDS // 2:
            pool = sorted(pool, key=lambda t: t[0])[:1]
    return min(pool, key=lambda t: t[0])


def plain(problem, state):
    X, adj, deg = state
    used = [i for i in range(SLOTS) if i < problem.k or deg[i] > 0]
    new = {u: i for i, u in enumerate(used)}
    return {"nodes": [[float(q) for q in X[u]] for u in used],
            "links": [[new[u], new[int(v)]] for u in used for v in adj[u, :deg[u]] if u < v],
            "peaks": list(range(problem.k))}


def main():
    began = time.time()
    city = json.load(open(sys.argv[1]))
    for people_near, share in ((PEOPLE_NEAR, 1), (PEOPLE_NEAR - 0.08, 8), (PEOPLE_NEAR - 0.2, 8)):
        problem = Problem(city, people_near)
        km, state, _ = solve(problem, began, share)
        if km < 1e17:
            break
    else:
        state = problem.shortest_tree()
    json.dump(plain(problem, state), open(sys.argv[2], "w"))


if __name__ == "__main__":
    main()
