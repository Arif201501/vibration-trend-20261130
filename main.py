"""Vibration trend classification and onset estimation.

Reads one JSON line {"timestamps": [...], "values": [...]} from
MAKEFUN_INPUT_DIR (default /input), writes {"label": ...,
"onset_time": ...} to MAKEFUN_OUTPUT_DIR (default /output).
Log10 amplitude. Drops low inactive floor readings and isolated
glitches (glitches still count for rules A/B). Rules A/B: <15 active
readings or span <14 days -> insufficient_data. A confirmed change
needs >=6 readings spanning >=10 days before onset and >=7 spanning
>=14 days after, measured on the ELEVATED post-onset group. Rule C:
a 2-5 reading elevated tail with midpoint <7 days -> insufficient.
Onset for a rise is the baseline departure, found by extrapolating
the fitted rise line back to the baseline level. Deterministic.
"""

import bisect
import json
import math
import os

LABELS = ("sustained_rise", "step_stable", "spike_recovery",
          "no_change", "insufficient_data")


def med(a):
    s = sorted(a)
    n = len(s)
    if n == 0:
        return 0.0
    m = n // 2
    return s[m] if n % 2 else 0.5 * (s[m - 1] + s[m])


def clamp(x, lo, hi):
    return lo if x < lo else hi if x > hi else x


def floor_threshold(y):
    """Log-level below which readings count as inactive floor, or None."""
    s = sorted(y)
    n = len(s)
    if n < 6:
        return None
    best = None
    for i in range(2, n - 3):
        gap = s[i] - s[i - 1]
        if gap < 0.15:
            continue
        low, high = s[:i], s[i:]
        if med(high) - med(low) < 0.45:
            continue
        if med(low) > -0.85:
            continue
        if best is None or gap > best[0]:
            best = (gap, 0.5 * (s[i - 1] + s[i]))
    return None if best is None else best[1]


def robust_sigma(t, y):
    """Per-point noise (log dex) from successive differences."""
    n = len(y)
    if n < 3:
        return 0.05
    # subsample pairs for very long series: the MAD does not need 30k
    step = 1 if n <= 5000 else (n + 4999) // 5000
    idx = range(0, n - 1, step)
    gaps = [t[i + 1] - t[i] for i in idx]
    mg = med(gaps) or 1.0
    d = [y[i + 1] - y[i] for i in idx
         if t[i + 1] - t[i] <= 3.0 * mg]
    if len(d) < 3:
        d = [y[i + 1] - y[i] for i in idx]
    if not d:
        return 0.05
    dm = med(d)
    mad = med([abs(v - dm) for v in d])
    return clamp(1.4826 * mad / math.sqrt(2.0), 0.01, 0.30)


def flag_glitches(t, y, sig):
    """Isolated spikes: far from neighbours that agree with each other."""
    n = len(y)
    bad = [False] * n
    thr = max(0.30, 8.0 * sig)
    spread = max(0.20, 5.0 * sig)
    # interior points: median of 4 neighbours = (sum-min-max)/2, no lists
    for i in range(2, n - 2):
        a, b, c, d = y[i - 2], y[i - 1], y[i + 1], y[i + 2]
        mn = a if a < b else b
        if c < mn:
            mn = c
        if d < mn:
            mn = d
        mx = a if a > b else b
        if c > mx:
            mx = c
        if d > mx:
            mx = d
        if mx - mn > spread:
            continue
        if abs(y[i] - 0.5 * (a + b + c + d - mn - mx)) > thr:
            bad[i] = True
    for i in (0, 1, n - 2, n - 1):
        if i < 0 or i >= n:
            continue
        nb = y[max(0, i - 2):i] + y[i + 1:i + 3]
        if len(nb) < 2 or max(nb) - min(nb) > spread:
            continue
        nb.sort()
        m = len(nb)
        mid = nb[m // 2] if m % 2 else 0.5 * (nb[m // 2 - 1] + nb[m // 2])
        if abs(y[i] - mid) > thr:
            bad[i] = True
    return bad


def wmedian(pairs):
    """Median of values with weights (list of (value, weight))."""
    if not pairs:
        return 0.0
    tot = sum(w for _, w in pairs)
    acc = 0.0
    for v, w in sorted(pairs):
        acc += w
        if acc >= 0.5 * tot:
            return v
    return pairs[-1][0]


def classify(t_all, v_all):
    n = len(t_all)
    y = [math.log10(v) if v > 0 else -9.0 for v in v_all]
    # ---- 1. floor removal -> active readings (glitches kept for counts)
    thr = floor_threshold(y)
    act = [i for i in range(n) if thr is None or y[i] > thr]
    ta = [t_all[i] for i in act]
    ya = [y[i] for i in act]
    na = len(act)
    # ---- 3. rules A / B (glitches count as active timestamps)
    if na < 15 or (na and ta[-1] - ta[0] < 14.0):
        return "insufficient_data", None
    # ---- 2. glitch removal for level estimation
    sig = robust_sigma(ta, ya)
    bad = flag_glitches(ta, ya, sig)
    tc = [ta[i] for i in range(na) if not bad[i]]
    yc = [ya[i] for i in range(na) if not bad[i]]
    if len(tc) < 15:
        tc, yc = ta, ya
    if tc[-1] - tc[0] < 14.0:
        return "insufficient_data", None
    # ---- 4. time-binned medians
    span = tc[-1] - tc[0]
    wb = min(7.0, max(3.0, span / 30.0))
    bins = {}
    for tt, yy in zip(tc, yc):
        k = int((tt - tc[0]) // wb)
        bins.setdefault(k, []).append((tt, yy))
    bl = []
    for k in sorted(bins):
        pts = bins[k]
        bl.append((med([p[0] for p in pts]), med([p[1] for p in pts]),
                   len(pts), min(p[0] for p in pts), max(p[0] for p in pts)))
    m = len(bl)
    if m < 4:
        return tail_check(ta, ya, tc, yc, sig)
    # prefix counts / times for gates
    pc = [0]
    for b in bl:
        pc.append(pc[-1] + b[2])
    # prefix sums for O(1) two-constant SSE per split:
    # SSE(seg) = sum(w*lv^2) - 2*m*sum(w*lv) + m^2*sum(w)
    pw = [0.0] * (m + 1)
    pwl = [0.0] * (m + 1)
    pwll = [0.0] * (m + 1)
    for i, b in enumerate(bl):
        pw[i + 1] = pw[i] + b[2]
        pwl[i + 1] = pwl[i] + b[2] * b[1]
        pwll[i + 1] = pwll[i] + b[2] * b[1] * b[1]
    # suffix argmax of bin level and prefix max, so the spike scan is
    # O(m) instead of re-scanning the bins at every split
    sufpeak = [m - 1] * (m + 1)
    for i in range(m - 1, -1, -1):
        sufpeak[i] = i if bl[i][1] >= bl[sufpeak[i + 1]][1] else sufpeak[i + 1]
    premax = [bl[0][1]] * (m + 1)
    for i in range(1, m + 1):
        premax[i] = bl[i - 1][1] if bl[i - 1][1] > premax[i - 1] else premax[i - 1]
    # sweep the split across the bins, keeping the pre/post levels sorted
    # so the weighted median needs no re-sort at each split
    post_sorted = sorted((bl[i][1], bl[i][2]) for i in range(m))
    pre_sorted = []
    pre_tot = 0
    post_tot = pc[-1]

    def wmed_sorted(pairs, tot):
        acc = 0.0
        for v, w in pairs:
            acc += w
            if acc >= 0.5 * tot:
                return v
        return pairs[-1][0] if pairs else 0.0

    # ---- coarse scan over bin splits
    best = None          # (z, s, d, m_pre, m_post)
    best_spike = None    # (peak_z, s, m_pre, peak, t_peak)
    for s in range(1, m):
        item = (bl[s - 1][1], bl[s - 1][2])
        j = bisect.bisect_left(post_sorted, item)
        del post_sorted[j]
        bisect.insort(pre_sorted, item)
        pre_tot += item[1]
        post_tot -= item[1]
        npre, npost = pc[s], pc[-1] - pc[s]
        if npre < 6 or npost < 7:
            continue
        if bl[s - 1][4] - bl[0][3] < 10.0:
            continue
        if bl[-1][4] - bl[s][3] < 14.0:
            continue
        mpre = wmed_sorted(pre_sorted, pre_tot)
        mpost = wmed_sorted(post_sorted, post_tot)
        se = 1.25 * sig * math.sqrt(1.0 / npre + 1.0 / npost)
        d = mpost - mpre
        if d > 0 and d >= max(0.06, 4.0 * se):
            # two-constant SSE of this split: the true change minimises
            # within-segment scatter, while max-z drifts the split
            # earlier whenever the counts are more balanced.
            sse = (pwll[s] - 2.0 * mpre * pwl[s] + mpre * mpre * pw[s])
            sse += ((pwll[m] - pwll[s])
                    - 2.0 * mpost * (pwl[m] - pwl[s])
                    + mpost * mpost * (pw[m] - pw[s]))
            if best is None or sse < best[0]:
                best = (sse, s, d, mpre, mpost)
        # spike: elevation that recovers at least halfway
        pk = sufpeak[s]
        peak = bl[pk][1]
        # recovery is measured AFTER the peak bin, not from the median
        # of the last third of the post segment: for a gradual rise the
        # late median is below the peak too, which fakes a recovery.
        pp = bl[pk + 1:]
        if len(pp) < 2:
            continue
        pe = peak - mpre
        if pe >= max(0.10, 5.0 * se):
            # the peak must beat anything the pre segment ever reached
            # (a recurring cycle is not a spike) ...
            pre_max = premax[s]
            se_pre = 1.25 * sig / math.sqrt(max(1, npre))
            if peak - pre_max < max(0.06, 3.0 * se_pre):
                continue
            # ... and the elevation must be a single episode
            ep_thr = mpre + 0.5 * pe
            episodes = 0
            inside = False
            for b in bl[s:]:
                if b[1] > ep_thr:
                    if not inside:
                        episodes += 1
                        inside = True
                else:
                    inside = False
            if episodes != 1:
                continue
            pp_med = wmedian([(b[1], b[2]) for b in pp])
            if pp_med > mpre + 0.5 * pe:
                continue
            # enough readings after the peak to show a real recovery
            ai = bisect.bisect_right(tc, bl[pk][4])
            after = tc[ai:]
            if len(after) < 5 or after[-1] - after[0] < 3.0:
                continue
            rec = (peak - pp_med) / pe if pe > 0 else 0.0
            if rec >= 0.5:
                pz = pe / se if se > 0 else 99.0
                if best_spike is None or pz > best_spike[0]:
                    best_spike = (pz, s, mpre, peak, bl[pk][0])
    # A confirmed change must rest on the ELEVATED post-onset group
    # itself (>=6 readings spanning >=14 days), not on the post-split
    # gate on the elevated group, not the post-split segment
    if best is not None:
        _, s, d, mpre, _ = best
        t0 = 0.5 * (bl[s - 1][4] + bl[s][3])
        thr = mpre + 0.5 * d
        el = [tt for tt, yy in zip(tc, yc) if tt >= t0 and yy > thr]
        if len(el) < 6 or el[-1] - el[0] < 14.0:
            best = None
    if best_spike is not None:
        s = best_spike[1]
        mpre, peak = best_spike[2], best_spike[3]
        t0 = 0.5 * (bl[s - 1][4] + bl[s][3])
        # run of consecutive elevated readings (a noise bin has none)
        half = mpre + 0.5 * (peak - mpre)
        run = 0
        run_start = None
        run_y = []
        best_run = (0, 0.0)
        best_y = []
        for tt, yy in zip(tc, yc):
            if tt >= t0 and yy > half:
                if run == 0:
                    run_start = tt
                    run_y = []
                run += 1
                run_y.append(yy)
                if (run, tt - run_start) > best_run:
                    best_run = (run, tt - run_start)
                    best_y = run_y
            else:
                run = 0
        # a decaying restart transient is not a spike (short run
        # falling steadily from the first reading, not holding)
        decay = False
        if best_run[0] >= 3 and best_run[1] < 4.0 and len(best_y) >= 3:
            h = len(best_y) // 2
            if med(best_y[:h]) - med(best_y[h:]) > 0.08 \
                    and best_y[0] - best_y[-1] > 0.12:
                decay = True
        if best_run[0] >= 3 and best_run[1] >= 1.5 and not decay:
            on = spike_onset(tc, yc, t0, mpre, peak, best_spike[4])
            return "spike_recovery", on
    if best is not None:
        _, s, _, mpre, _ = best
        t0 = 0.5 * (bl[s - 1][4] + bl[s][3])
        # post shape: flat (step) or still climbing (rise)?  Judge on the
        # raw post readings, not bin medians: a bin straddling the change
        # (or an early half dominated by one late bin) poisons the test.
        pr = [(tt, yy) for tt, yy in zip(tc, yc) if tt >= t0]
        rising = False
        if len(pr) >= 4:
            t_end = pr[-1][0]
            cut1 = t0 + (t_end - t0) / 3.0
            cut2 = t0 + 2.0 * (t_end - t0) / 3.0
            e1 = [yy for tt, yy in pr if tt <= cut1]
            l1 = [yy for tt, yy in pr if tt >= cut2]
            if len(e1) < 2:
                e1 = [yy for _, yy in pr[:2]]
            if len(l1) < 2:
                l1 = [yy for _, yy in pr[-2:]]
            se_el = 1.25 * sig * math.sqrt(1.0 / len(e1) + 1.0 / len(l1))
            if med(l1) - med(e1) >= max(0.06, 3.0 * se_el):
                rising = True
            if not rising:
                # OLS slope over all post readings, with its own SE gate
                k = len(pr)
                mt = sum(p[0] for p in pr) / k
                my = sum(p[1] for p in pr) / k
                sxx = sum((p[0] - mt) ** 2 for p in pr)
                if sxx > 0:
                    sl = sum((p[0] - mt) * (p[1] - my) for p in pr) / sxx
                    ic = my - sl * mt
                    rss = sum((p[1] - (ic + sl * p[0])) ** 2 for p in pr)
                    se_sl = math.sqrt(rss / max(1, k - 2) / sxx)
                    pspan = t_end - t0
                    if sl * pspan >= max(0.06, 3.0 * se_sl * pspan):
                        rising = True
        if rising:
            on = cross_onset(tc, yc, t0, span, best[2])
            if on is None:
                on = rise_onset(tc, yc, t0, span)
            else:
                mpre, _ = early_level(tc, yc, span)
                on = rise_refine(tc, yc, on, mpre)
                on = rise_extend(tc, yc, on, mpre)
            return "sustained_rise", on
        on = cross_onset(tc, yc, t0, span, best[2], step=True)
        if on is None:
            on = step_onset(tc, yc, t0, span)
        return "step_stable", on
    return tail_check(ta, ya, tc, yc, sig)


def cross_onset(tc, yc, t0, span, dshift, step=False):
    """First sustained crossing of a threshold above the early level.

    The threshold sits above the slow wander of the pre-change level
    (twice its robust spread, at least 0.07 dex, at most 0.12 dex and
    60% of the detected shift).  A crossing counts only when the next
    three readings stay above it and the readings 3-28 days later do
    too, which rejects noise excursions and brief restart transients.
    Returns None when nothing crosses (caller falls back to the
    two-segment scan).
    """
    if len(tc) < 8:
        return None
    mpre, slev = early_level(tc, yc, span)
    off = min(max(0.07, 2.0 * slev), 0.12)
    # cap the offset by the shift measured against the SAME baseline:
    # median level just after the coarse change minus the early level
    post = yc[bisect.bisect_left(tc, t0):bisect.bisect_right(tc, t0 + 21.0)]
    if len(post) >= 3:
        dloc = med(post) - mpre
        if dloc > 0.05:
            off = min(off, 0.6 * dloc)
        elif dshift > 0:
            # local window does not yet show the new level (e.g. a gap
            # right after onset): use the coarse shift, not a collapsed cap
            off = min(off, 0.6 * dshift)
    elif dshift > 0:
        off = min(off, 0.6 * dshift)
    thr = mpre + off
    wl = 21.0 if step else max(45.0, 0.6 * span)
    lo, hi = t0 - wl, t0 + max(21.0, 0.35 * span)
    for j in range(1, len(tc)):
        if not (lo <= tc[j] <= hi):
            continue
        if yc[j] <= thr or yc[j - 1] > thr:
            continue
        nxt = yc[j:j + 3]
        if len(nxt) < 2 or med(nxt) <= thr:
            continue
        later = yc[bisect.bisect_left(tc, tc[j] + 3.0):
                   bisect.bisect_right(tc, tc[j] + 28.0)]
        if len(later) >= 2 and med(later) <= thr:
            continue
        # a real departure never dips back near the old level: if two
        # readings in the next 14 days fall back, this was a wander peak
        dips = [y for y in yc[j + 1:bisect.bisect_right(tc, tc[j] + 14.0)]
                if y < mpre + 0.25 * off]
        if len(dips) >= 2:
            continue
        return 0.5 * (tc[j - 1] + tc[j])
    return None


def early_level(tc, yc, span):
    """(median, robust spread) of the first fifth of the series."""
    cut = tc[0] + 0.2 * span
    early = yc[:bisect.bisect_right(tc, cut)]
    if len(early) < 6:
        early = yc[:6]
    mpre = med(early)
    mad = med([abs(v - mpre) for v in early])
    return mpre, clamp(1.4826 * mad, 0.02, 0.15)


def rise_refine(tc, yc, on, mpre):
    """Pull a rise onset back to where the early post line meets the
    pre level: a gradual rise crosses a fixed threshold days after it
    starts, but its fitted line does not."""
    pts = list(zip(tc[bisect.bisect_left(tc, on):
                       bisect.bisect_right(tc, on + 21.0)],
                   yc[bisect.bisect_left(tc, on):
                      bisect.bisect_right(tc, on + 21.0)]))
    if len(pts) < 4:
        return on
    k = len(pts)
    mt = sum(p[0] for p in pts) / k
    my = sum(p[1] for p in pts) / k
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den <= 0:
        return on
    slope = sum((p[0] - mt) * (p[1] - my) for p in pts) / den
    if slope <= 0.003:
        return on
    local = yc[bisect.bisect_left(tc, on - 21.0):bisect.bisect_left(tc, on)]
    base = med(local) if len(local) >= 4 else mpre
    if (slope * on + (my - slope * mt)) - base < 0.05:
        return on
    t_line = (base + 0.02 - (my - slope * mt)) / slope
    return clamp(t_line, on - 10.0, on)


def _ols(t, y, a, b):
    """OLS (slope, intercept) of y on t over [a, b], or None."""
    i = bisect.bisect_left(t, a)
    j = bisect.bisect_right(t, b)
    pts = list(zip(t[i:j], y[i:j]))
    if len(pts) < 4:
        return None
    k = len(pts)
    mt = sum(p[0] for p in pts) / k
    my = sum(p[1] for p in pts) / k
    den = sum((p[0] - mt) ** 2 for p in pts)
    if den <= 0:
        return None
    sl = sum((p[0] - mt) * (p[1] - my) for p in pts) / den
    return sl, my - sl * mt


def rise_extend(tc, yc, on, mpre):
    """Pull a slow-rise onset back to the baseline departure: fit the
    rise line over 45 days from the crossing, extrapolate to the
    baseline, then re-fit twice so a two-stage rise uses its early
    slope.  A steep rise is left alone."""
    r = _ols(tc, yc, on, on + 45.0)
    if r is None or r[0] >= 0.010:
        return on
    t = max(on - 45.0, min(on, (mpre - r[1]) / r[0]))
    prev = None
    for _ in range(2):
        r2 = _ols(tc, yc, t + 3.0, t + 28.0)
        if r2 is None or r2[0] <= 0.001:
            break
        # a refit slope collapsing vs the previous refit is noise
        if prev is not None and r2[0] < 0.7 * prev:
            break
        prev = r2[0]
        t2 = max(on - 45.0, min(t, (mpre - r2[1]) / r2[0]))
        t2 = max(t - 12.0, t2)
        if abs(t2 - t) < 0.5:
            return t2
        t = t2
    return t


def _window(tc, yc, t0, span):
    w = max(30.0, 0.35 * span)
    lo = t0 - w
    hi = t0 + w
    a = bisect.bisect_left(tc, lo)
    b = bisect.bisect_right(tc, hi)
    if b - a < 8:  # fall back to the whole series
        a, b = 0, len(tc)
    return tc[a:b], yc[a:b]


def _prefix(t, y):
    n = len(y)
    st = [0.0] * (n + 1)
    sy = [0.0] * (n + 1)
    stt = [0.0] * (n + 1)
    sty = [0.0] * (n + 1)
    syy = [0.0] * (n + 1)
    for i in range(n):
        st[i + 1] = st[i] + t[i]
        sy[i + 1] = sy[i] + y[i]
        stt[i + 1] = stt[i] + t[i] * t[i]
        sty[i + 1] = sty[i] + t[i] * y[i]
        syy[i + 1] = syy[i] + y[i] * y[i]
    return st, sy, stt, sty, syy


def _seg_sse(p, a, b):
    """SSE of the best constant fit on y[a:b] via prefix sums."""
    _, sy, _, _, syy = p
    k = b - a
    if k <= 0:
        return 0.0
    s = sy[b] - sy[a]
    return (syy[b] - syy[a]) - s * s / k


def step_onset(tc, yc, t0, span):
    t, y = _window(tc, yc, t0, span)
    p = _prefix(t, y)
    n = len(y)
    best = None
    for k in range(2, n - 1):
        c = _seg_sse(p, 0, k) + _seg_sse(p, k, n)
        if best is None or c < best[0]:
            best = (c, k)
    if best is None:
        return t[n // 2] if n else t0
    k = best[1]
    return 0.5 * (t[k - 1] + t[k])


def rise_onset(tc, yc, t0, span):
    """Constant-before / linear-after least-squares split."""
    t, y = _window(tc, yc, t0, span)
    p = _prefix(t, y)
    st, sy, stt, sty, syy = p
    n = len(y)
    best = None
    for k in range(2, n - 2):
        cpre = _seg_sse(p, 0, k)
        kk = n - k
        s_t = st[n] - st[k]
        s_y = sy[n] - sy[k]
        s_tt = stt[n] - stt[k]
        s_ty = sty[n] - sty[k]
        s_yy = syy[n] - syy[k]
        den = kk * s_tt - s_t * s_t
        if den > 1e-12:
            b_slope = (kk * s_ty - s_t * s_y) / den
            a_int = (s_y - b_slope * s_t) / kk
            sse = (s_yy - 2.0 * a_int * s_y - 2.0 * b_slope * s_ty
                   + kk * a_int * a_int + 2.0 * a_int * b_slope * s_t
                   + b_slope * b_slope * s_tt)
        else:
            sse = s_yy - s_y * s_y / kk
        c = cpre + max(0.0, sse)
        if best is None or c < best[0]:
            best = (c, k)
    if best is None:
        return step_onset(tc, yc, t0, span)
    k = best[1]
    return 0.5 * (t[k - 1] + t[k])


def spike_onset(tc, yc, t0, mpre, peak, tpeak=None):
    mid = mpre + 0.5 * (peak - mpre)
    if tpeak is None:
        lo, hi = t0 - 14.0, t0 + 14.0
    else:
        # search just before the peak bin: a wide window around the
        # split can catch an unrelated noise crossing days earlier
        lo, hi = tpeak - 10.0, tpeak + 2.0
    idx = [i for i in range(len(tc)) if lo <= tc[i] <= hi]
    if len(idx) < 4:
        idx = list(range(len(tc)))
    for j in idx:
        if yc[j] > mid:
            nxt = [yc[q] for q in idx if q >= j][:3]
            if len(nxt) >= 2 and med(nxt) > mid:
                prev = [tc[q] for q in idx if q < j]
                return 0.5 * (prev[-1] + tc[j]) if prev else tc[j]
    return tc[idx[len(idx) // 2]] if idx else t0


def tail_check(ta, ya, tc, yc, sig):
    """No confirmed change: rule C tail departure, else no_change."""
    if len(yc) < 8:
        return "no_change", None
    base = med(yc[:-6])
    thr = base + max(0.10, 4.0 * sig)
    # walk back from the end, tolerating one non-elevated reading
    j = len(yc) - 1
    elev = []
    misses = 0
    while j >= 0 and len(elev) < 8:
        if yc[j] > thr:
            elev.append(j)
        else:
            misses += 1
            if misses >= 2:
                break
        j -= 1
    cnt = len(elev)
    if cnt < 2:
        return "no_change", None
    elev.sort()
    t_first = tc[elev[0]]
    t_last = tc[elev[-1]]
    tlevel = med([yc[i] for i in elev])
    if tlevel - base < max(0.10, 4.0 * sig):
        return "no_change", None
    if cnt >= 6:
        # a 6+ reading tail spanning >=14 days would be a confirmed change;
        # anything shorter cannot be confirmed -> insufficient
        return ("insufficient_data", None) if t_last - t_first < 14.0 \
            else ("no_change", None)
    # rule C: 2-5 elevated readings, midpoint condition < 7 days
    prev = [ta[i] for i in range(len(ta)) if ta[i] < t_first]
    if not prev:
        return "no_change", None
    t_prev = prev[-1]
    if ta[-1] - 0.5 * (t_prev + t_first) >= 7.0:
        return "no_change", None
    # exclusions: return to an earlier high regime
    earlier = [yc[i] for i in range(len(yc)) if tc[i] < t_first]
    if earlier and sorted(earlier)[int(0.9 * (len(earlier) - 1))] \
            >= tlevel - max(0.08, 3.0 * sig):
        return "no_change", None
    # exclusions: decaying restart transient
    first_half = med([yc[i] for i in elev[:max(1, cnt // 2)]])
    second_half = med([yc[i] for i in elev[max(1, cnt // 2):]]) \
        if cnt > 1 else first_half
    if first_half - second_half > 0.08 and yc[elev[0]] - yc[elev[-1]] > 0.12:
        return "no_change", None
    return "insufficient_data", None


def solve_one(data):
    t = data["timestamps"]
    v = data["values"]
    if len(t) != len(v) or len(t) < 4:
        return "no_change", None
    try:
        label, onset = classify(list(t), list(v))
    except Exception:
        return "no_change", None
    if label in ("sustained_rise", "step_stable", "spike_recovery"):
        if onset is None or not math.isfinite(onset):
            onset = 0.5 * (t[0] + t[-1])
        onset = float(round(clamp(float(onset), float(t[0]), float(t[-1])), 4))
    else:
        onset = None
    return label, onset


def main():
    in_dir = os.environ.get("MAKEFUN_INPUT_DIR", "/input")
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    os.makedirs(out_dir, exist_ok=True)
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    for name in names:
        if not name.endswith(".in"):
            continue
        stem = name[:-3]
        out_path = os.path.join(out_dir, stem + ".out")
        try:
            with open(os.path.join(in_dir, name), "r",
                      encoding="utf-8") as f:
                data = json.loads(f.read())
            label, onset = solve_one(data)
        except Exception:
            label, onset = "no_change", None
        line = json.dumps({"label": label, "onset_time": onset},
                          separators=(",", ":")) + "\n"
        with open(out_path, "w", encoding="utf-8") as f:
            f.write(line)


if __name__ == "__main__":
    main()
