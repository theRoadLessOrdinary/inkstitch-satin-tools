#!/usr/bin/env python3
"""
Weave Paths (Ink/Stitch helper)

Select the closed outlines of 2+ strands that cross (e.g. a knot or braid; a
strand may also cross itself) and run. Each strand alternates over -> under ->
over along its own length. Where a strand goes under, its outline is cut and
closed along the edge of the strand on top, pushed out by the Gap setting
(mm, 0 = touching). Each cut piece becomes its own closed path.

How it works: wherever two outlines meet, the stretch of one outline that lies
inside the other band is found. Each crossing has 4 such stretches, 2 for each
strand part. The order of crossings along a strand comes from the outline
running out along one side and back along the other. Each strand has a phase
(starts over or under), solved together so both parts at every crossing
disagree; the first selected strand starts "over". The under part loses its 2
stretches, and the top part's 2 stretches become the cut ends.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import inkex
from inkex import EffectExtension, ShapeElement, PathElement

import bezier_geom as bg
import rung_rail_satin as rrs

POINT_DEDUP_TOL = 1e-2  # doc units - merges an intersection reported twice
                        # (e.g. right at a segment boundary) into one


def find_crossings(railA, railB, same=False):
    """All intersections between two Rail objects, as (sA, sB, point) in
    each rail's own arc-length parametrization."""
    hits = []
    for i, segA in enumerate(railA.segs):
        tsA, arclenA, _ = railA._tables[i]
        for j, segB in enumerate(railB.segs):
            if same and (j <= i + 1 or (i == 0 and j == len(railA.segs) - 1)):
                continue  # a loop against itself: skip each segment and its neighbours
            tsB, arclenB, _ = railB._tables[j]
            raw = bg.cubic_intersect(
                tuple(map(tuple, segA)), tuple(map(tuple, segB))
            )
            for t1, t2, pt in raw:
                sA = railA.seg_bounds[i] + float(np.interp(t1, tsA, arclenA))
                sB = railB.seg_bounds[j] + float(np.interp(t2, tsB, arclenB))
                hits.append((sA, sB, pt))
    return _dedup_by_point(hits)


def _dedup_by_point(hits):
    out = []
    for sA, sB, pt in hits:
        if any(abs(pt[0] - o[2][0]) < POINT_DEDUP_TOL and
               abs(pt[1] - o[2][1]) < POINT_DEDUP_TOL for o in out):
            continue
        out.append((sA, sB, pt))
    return out


def _s_to_seg_t(rail, s):
    i, local_s = rail.seg_index_at(s)
    ts, arclen, _ = rail._tables[i]
    t = float(np.interp(local_s, arclen, ts))
    return i, t


def _node(pt_in, pt, pt_out):
    return [list(pt_in), list(pt), list(pt_out)]


def crop_subpath(rail, s0, s1):
    """Return a new CSP subpath spanning arc-length [s0, s1] of `rail`,
    with proper De Casteljau splitting at both ends (not a polyline
    approximation) so curved rails stay exactly curved."""
    s0 = max(0.0, min(s0, rail.length))
    s1 = max(0.0, min(s1, rail.length))
    i0, t0 = _s_to_seg_t(rail, s0)
    i1, t1 = _s_to_seg_t(rail, s1)

    if i0 == i1:
        _, right0 = bg.split_cubic(*rail.segs[i0], t0)
        t1_local = (t1 - t0) / (1 - t0) if t0 < 1.0 else 0.0
        left_final, _ = bg.split_cubic(*right0, t1_local)
        p0, p1, p2, p3 = left_final
        return [_node(p0, p0, p1), _node(p2, p3, p3)]

    _, right0 = bg.split_cubic(*rail.segs[i0], t0)
    left1, _ = bg.split_cubic(*rail.segs[i1], t1)

    nodes = [_node(right0[0], right0[0], right0[1])]
    prev_out = right0[2]
    prev_pt = right0[3]
    for k in range(i0 + 1, i1):
        p0, p1, p2, p3 = rail.segs[k]
        nodes.append(_node(prev_out, prev_pt, p1))
        prev_out = p2
        prev_pt = p3
    p0, p1, p2, p3 = left1
    nodes.append(_node(prev_out, prev_pt, p1))
    nodes.append(_node(p2, p3, p3))
    return nodes


def _offset_nodes(nodes, d):
    """Shift each CSP node and its handles sideways by d (left of travel)."""
    out = []
    for k, node in enumerate(nodes):
        pin, pt, pout = (np.array(q, dtype=float) for q in node)
        t = pout - pin
        if np.linalg.norm(t) < 1e-12:
            a = nodes[k - 1][1] if k else node[1]
            b = nodes[k + 1][1] if k + 1 < len(nodes) else node[1]
            t = np.array(b, dtype=float) - np.array(a, dtype=float)
        n = rrs.unit_normal(t) * d
        out.append([list(pin + n), list(pt + n), list(pout + n)])
    return out


def _poly_hits(P, Q):
    """Fractional point indexes along polyline P where it crosses polyline Q."""
    a, r = P[:-1][:, None], (P[1:] - P[:-1])[:, None]
    c, q = Q[:-1][None], (Q[1:] - Q[:-1])[None]
    w = c - a
    den = r[..., 0] * q[..., 1] - r[..., 1] * q[..., 0]
    ok = np.abs(den) > 1e-15
    den = np.where(ok, den, 1.0)
    t = (w[..., 0] * q[..., 1] - w[..., 1] * q[..., 0]) / den
    u = (w[..., 0] * r[..., 1] - w[..., 1] * r[..., 0]) / den
    I, J = np.nonzero(ok & (t >= 0) & (t < 1) & (u >= 0) & (u < 1))
    return I + t[I, J]


def _crop_loop(rail, s0, s1):
    """CSP nodes along a closed rail from s0 forward to s1, wrapping past the start."""
    L = rail.length
    s0 %= L
    s1 = s0 + (s1 - s0) % L
    if s1 <= L:
        return crop_subpath(rail, s0, s1)
    a, b = crop_subpath(rail, s0, L), crop_subpath(rail, 0.0, s1 - L)
    a[-1][2] = b[0][2]
    return a + b[1:]


def _reverse(nodes):
    return [[o, p, i] for i, p, o in reversed(nodes)]


def _join(parts):
    """Concatenate node lists whose ends meet into one closed node list."""
    out = [list(map(list, n)) for n in parts[0]]
    for nodes in parts[1:]:
        out[-1][2] = list(nodes[0][2])
        out += [list(map(list, n)) for n in nodes[1:]]
    out[-1][1] = list(out[0][1])
    return out


def _signed_area(poly):
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _winding(poly, q):
    a = poly - q
    b = np.roll(a, -1, axis=0)
    ang = np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.sum(a * b, axis=1))
    return int(round(float(np.sum(ang)) / (2 * np.pi)))


class Loop:
    """One selected strand outline: a closed rail plus its outline polygon."""

    def __init__(self, el):
        csp = el.path.to_absolute().transform(el.composed_transform()).to_superpath()
        if len(csp) != 1:
            raise inkex.AbortExtension(
                f"Each selected path must be one closed outline ({el.get_id()} has {len(csp)} parts)."
            )
        sp = [list(map(list, n)) for n in csp[0]]
        if np.linalg.norm(np.subtract(sp[-1][1], sp[0][1])) > 1e-9:
            sp[-1][2] = list(sp[-1][1])
            sp.append([list(sp[0][1])] * 3)
        self.el = el
        self.rail = rrs.Rail(sp)
        self.poly = np.concatenate([t[2] for t in self.rail._tables])
        # +1 when the left normal points out of the band, -1 when it points in
        self.out = -1.0 if _signed_area(self.poly) > 0 else 1.0

    def outward(self, s):
        pt, t = self.rail.point_tangent(s % self.rail.length)
        return np.array(pt, dtype=float), rrs.unit_normal(t) * self.out


def _abort_layout():
    raise inkex.AbortExtension(
        "Couldn't sort out the crossings. Check that each strand is one closed outline, "
        "and that no two crossings overlap each other."
    )


def _strand_order(seq):
    """Passages along a strand, from the passages met going round its outline.
    The outline runs out along one side and back along the other, so a passage
    through both sides of the band shows up twice, mirrored. A passage seen once
    (a strand end tucked into another band, or one side only grazing it) is
    placed by where it falls on its side. Returns None if no split fits."""
    n = len(seq)
    twice = {x for x in seq if seq.count(x) == 2}
    for r in range(max(n, 1)):
        rot = seq[r:] + seq[:r]
        for cut in range(n + 1):
            a, b = rot[:cut], rot[cut:][::-1]
            if [x for x in a if x in twice] != [x for x in b if x in twice] or \
                    len([x for x in a if x in twice]) != len(twice):
                continue
            out, i, j = [], 0, 0
            while i < len(a) or j < len(b):
                if i < len(a) and a[i] not in twice:
                    out.append(a[i]); i += 1
                elif j < len(b) and b[j] not in twice:
                    out.append(b[j]); j += 1
                else:
                    out.append(a[i]); i += 1; j += 1
            return out
    return None


def find_weave(loops):
    """Find every crossing between strand outlines (a strand may cross itself).
    Returns (hits, intervals, crossings, orders):
      hits: (loop a, s on a, loop b, s on b) where two outlines meet.
      intervals: (loop, s0, s1, hit0, hit1), each a stretch of one outline that lies
        inside another band (or another stretch of its own band).
      crossings: per crossing, ([interval ids of part 0], [interval ids of part 1]).
      orders: per loop, its passages (crossing, part) in order along the strand."""
    hits = []
    for a in range(len(loops)):
        for b in range(a, len(loops)):
            L = loops[a].rail.length
            for sa, sb, _ in find_crossings(loops[a].rail, loops[b].rail, same=a == b):
                if a == b and min(abs(sa - sb), L - abs(sa - sb)) < 1e-3 * L:
                    continue  # where the outline closes on itself, not a crossing
                hits.append((a, sa, b, sb))
    ends = [[] for _ in loops]
    for h, (a, sa, b, sb) in enumerate(hits):
        ends[a].append((sa, h))
        ends[b].append((sb, h))

    intervals, by_hit = [], {}
    for li, lp in enumerate(loops):
        es = sorted(ends[li])
        L = lp.rail.length
        for k in range(len(es)):
            (s0, h0), (s1, h1) = es[k], es[(k + 1) % len(es)]
            s1 = s1 if k + 1 < len(es) else s1 + L
            other = {hits[h0][0], hits[h0][2]} & {hits[h1][0], hits[h1][2]}
            pt, n = lp.outward((s0 + s1) / 2.0)
            q = pt + n * max(1e-4 * L, 1e-6)
            if not any(_winding(loops[o].poly, q) for o in other):
                continue
            iv = len(intervals)
            intervals.append((li, s0, s1, h0, h1))
            for h in (h0, h1):
                by_hit.setdefault(h, []).append(iv)
    if len(by_hit) != len(hits) or any(len(v) != 2 for v in by_hit.values()):
        _abort_layout()

    crossings, cross_of = [], {}
    for start in range(len(intervals)):
        if start in cross_of:
            continue
        parts, iv, h = ([], []), start, intervals[start][3]
        while iv not in cross_of:
            cross_of[iv] = len(crossings)
            parts[len(parts[0]) - len(parts[1])].append(iv)
            h = intervals[iv][4] if intervals[iv][3] == h else intervals[iv][3]
            iv = next(j for j in by_hit[h] if j != iv)
        if len(parts[0]) != len(parts[1]) or len(parts[0]) not in (1, 2):
            _abort_layout()
        crossings.append(parts)

    orders = []
    for li in range(len(loops)):
        seq = [(cross_of[iv], int(iv in crossings[cross_of[iv]][1]))
               for iv in sorted((iv for iv, t in enumerate(intervals) if t[0] == li),
                                key=lambda iv: intervals[iv][1])]
        order = _strand_order(seq)
        if order is None:
            _abort_layout()
        orders.append(order)
    return hits, intervals, crossings, orders


def resolve_weave(orders):
    """Pick which part is on top at each crossing so every strand alternates
    over/under along its length. Returns {crossing: part on top}."""
    pos = {p: (li, k) for li, order in enumerate(orders) for k, p in enumerate(order)}
    phase = [None] * len(orders)
    for start in range(len(orders)):
        if phase[start] is not None:
            continue
        phase[start] = 0
        queue = [start]
        while queue:
            li = queue.pop()
            for k, (c, p) in enumerate(orders[li]):
                lj, kj = pos[(c, 1 - p)]
                if phase[lj] is None:
                    phase[lj] = (phase[li] + k + kj + 1) % 2
                    queue.append(lj)
    top = {}
    for li, order in enumerate(orders):
        for k, (c, p) in enumerate(order):
            if c not in top:
                top[c] = p if (k + phase[li]) % 2 == 0 else 1 - p
    return top


def _trim(loops, li, s, back, cap_poly, reach, step):
    """Arc length on loop li nearest s (searching backward if back, else forward)
    where its outline meets the polyline cap_poly."""
    ss = np.linspace(s - reach, s, int(reach / step) + 2) if back else \
        np.linspace(s, s + reach, int(reach / step) + 2)
    side = np.array([loops[li].outward(x)[0] for x in ss])
    found = [float(np.interp(i, np.arange(len(ss)), ss)) for i in _poly_hits(side, cap_poly)]
    if not found:
        raise inkex.AbortExtension("The gap is too large for one of the crossings. Try a smaller gap.")
    return max(found) if back else min(found)


def weave_pieces(loops, li, hits, intervals, crossings, top, gap):
    """Closed node lists for strand li after cutting it where it goes under.
    Returns None when the strand is never under."""
    removed = sorted((iv for c, parts in enumerate(crossings)
                      for iv in parts[1 - top[c]] if intervals[iv][0] == li),
                     key=lambda iv: intervals[iv][1])
    if not removed:
        return None
    cap_at = {}
    for c, parts in enumerate(crossings):
        for iv in parts[top[c]]:
            cap_at[(c, intervals[iv][3])] = iv
            cap_at[(c, intervals[iv][4])] = iv
    cross_of = {iv: c for c, parts in enumerate(crossings) for p in parts for iv in p}
    L = loops[li].rail.length
    step = L / 4000.0

    # kept arc k runs from the end of removed[k] to the start of removed[k + 1]
    n = len(removed)
    arcs = [[intervals[removed[k]][2], intervals[removed[(k + 1) % n]][1]] for k in range(n)]
    for a in arcs:
        if a[1] < a[0]:
            a[1] += L
    arc_after = {intervals[iv][4]: k for k, iv in enumerate(removed)}

    caps = {}  # arc k -> cap nodes from its end to the start of the next arc
    for k in range(n):
        h = intervals[removed[(k + 1) % n]][3]
        cap = cap_at.get((cross_of[removed[(k + 1) % n]], h))
        if cap is None:
            _abort_layout()
        m, c0, c1, ch0, ch1 = intervals[cap]
        h2 = ch1 if ch0 == h else ch0
        if h2 not in arc_after:
            _abort_layout()
        caps[k] = (cap, h, h2, arc_after[h2])

    if gap > 0:
        for k, (cap, h, h2, k2) in list(caps.items()):
            m, c0, c1, _, _ = intervals[cap]
            reach = (c1 - c0) + 4 * gap
            ms = np.linspace(c0 - reach, c1 + reach, int((c1 - c0 + 2 * reach) / step) + 2)
            cap_poly = np.array([loops[m].outward(x)[0] + loops[m].outward(x)[1] * gap for x in ms])
            arcs[k][1] = _trim(loops, li, arcs[k][1], True, cap_poly, reach, step)
            arcs[k2][0] = _trim(loops, li, arcs[k2][0], False, cap_poly, reach, step)
            caps[k] = (cap, h, h2, k2, ms, cap_poly)

    pieces, seen = [], set()
    for start in range(n):
        if start in seen:
            continue
        parts, k = [], start
        while k not in seen:
            seen.add(k)
            s0, s1 = arcs[k]
            if s1 - s0 < 1e-6:
                raise inkex.AbortExtension("The gap is too large for one of the crossings. Try a smaller gap.")
            parts.append(_crop_loop(loops[li].rail, s0, s1))
            cap, h, h2, k2 = caps[k][:4]
            m, c0, c1, ch0, _ = intervals[cap]
            if gap > 0:
                ms, cap_poly = caps[k][4:]
                a = parts[-1][-1][1]
                b = loops[li].outward(arcs[k2][0])[0]
                ia = int(np.argmin(np.linalg.norm(cap_poly - a, axis=1)))
                ib = int(np.argmin(np.linalg.norm(cap_poly - b, axis=1)))
                lo, hi = sorted((ms[ia], ms[ib]))
                nodes = _offset_nodes(_crop_loop(loops[m].rail, lo, hi), loops[m].out * gap)
                if ms[ia] > ms[ib]:
                    nodes = _reverse(nodes)
                nodes[0][1], nodes[-1][1] = list(a), list(b)
            else:
                nodes = _crop_loop(loops[m].rail, c0, c1)
                if ch0 != h:
                    nodes = _reverse(nodes)
            parts.append(nodes)
            k = k2
        pieces.append(_join(parts))
    return pieces


class WeavePaths(EffectExtension):
    def add_arguments(self, pars):
        pars.add_argument("--gap", type=float, default=0.0)

    def effect(self):
        sel = [e for e in self.svg.selection.get(ShapeElement)]
        if len(sel) < 1:
            raise inkex.AbortExtension("Select the strand outlines to weave.")
        loops = []
        for e in sel:
            if not isinstance(e, PathElement):
                if not hasattr(e, "to_path_element"):
                    raise inkex.AbortExtension("All selected objects must be paths.")
                e = e.to_path_element()
            loops.append(Loop(e))

        hits, intervals, crossings, orders = find_weave(loops)
        if not crossings:
            raise inkex.AbortExtension("The selected outlines don't cross.")
        top = resolve_weave(orders)
        gap = max(0.0, self.svg.unittouu(f"{self.options.gap}mm"))
        for li, lp in enumerate(loops):
            pieces = weave_pieces(loops, li, hits, intervals, crossings, top, gap)
            if pieces is None:
                continue
            el = lp.el
            parent = el.getparent()
            idx = list(parent).index(el)
            for k, nodes in enumerate(pieces):
                new_el = el.copy()
                path = rrs.make_csp([nodes]).to_path()
                path.append(inkex.paths.ZoneClose())
                new_el.path = path
                new_el.transform = -parent.composed_transform()
                new_el.set_id(f"{el.get_id()}_w{k}")
                parent.insert(idx + k + 1, new_el)
            el.delete()


if __name__ == "__main__":
    WeavePaths().run()
