#!/usr/bin/env python3
"""
Trim Under Shape

Select one closed shape plus the items under it: paths, satin columns, or
groups of them nested to any depth. The shape is the topmost selected item and
is deleted afterwards, as Path > Difference does.

- Anything the shape fully covers is deleted.
- A satin column the shape crosses on both rails the same number of times is
  split at the shape's outline into separate columns, and the covered pieces
  are deleted (the closed-shape cut of Cut Satin at Nodes).
- A satin column the shape bites on one side only gets the covered part of
  that rail replaced by the shape's edge (as Reroute Rail Along Shape does).
- On every cut satin piece, rungs that touch the shape, miss a rail, or are
  longer than a rail are deleted, a rail
  left wholly under the shape is replaced by the shape's edge, and a piece
  whose other rail is under 0.5 mm long is deleted as a sliver.
- Any other open path (running stitch) keeps only its pieces outside the shape.
- A closed path the shape partly covers is left alone and reported.
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import inkex
from inkex import EffectExtension, PathElement, Group

from reroute_rail import (Shape, world_superpath, subpath_closed, piece, point_at,
                          nodes_length, reroute_subpath, ring_arc, subpath_length, seg,
                          RerouteRail, MIN_PIECE)
from cut_satin_at_nodes import (CutSatinAtNodes, rail_setup, line_crossings,
                                close_subpath, shape_polygon, is_closed_cutter,
                                NODE_SNAP)
from rung_rail_satin import find_rail_indices
import bezier_geom as bg

SATIN = "{http://inkstitch.org/namespace}satin_column"


def sample(sp, n=8):
    pts = [sp[0][1]]
    for j in range(len(sp) - 1):
        pts += bg.flatten_cubic(sp[j][1], sp[j][2], sp[j + 1][0], sp[j + 1][1], n=n)[1:]
    return pts


def nearest_param(ring, pt, n=32):
    """Ring parameter (segment index + t) of the ring point closest to pt."""
    best = None
    for i in range(len(ring) - 1):
        pts = bg.flatten_cubic(ring[i][1], ring[i][2], ring[i + 1][0], ring[i + 1][1], n=n)
        for k, p in enumerate(pts):
            d = math.hypot(p[0] - pt[0], p[1] - pt[1])
            if best is None or d < best[0]:
                best = (d, i + k / n)
    return best[1]


def hit_count(a, b):
    """How many times subpaths a and b cross."""
    hits = []
    for i in range(len(a) - 1):
        for j in range(len(b) - 1):
            hits += bg.cubic_intersect(seg(a, i), seg(b, j))
    return len(bg.dedup_intersections(hits))


def outside_pieces(sp, shape):
    """Pieces of open subpath sp that lie outside the shape, as node lists."""
    stops = [0.0] + [c[0] for c in shape.crossings(sp)] + [float(len(sp) - 1)]
    out = []
    for u0, u1 in zip(stops, stops[1:]):
        part = piece(sp, u0, u1)
        if len(part) < 2 or nodes_length(part) < MIN_PIECE:
            continue
        if not shape.inside(point_at(sp, (u0 + u1) / 2.0)):
            out.append(part)
    return out


class TrimUnderShape(EffectExtension):
    def effect(self):
        items = list(self.svg.selection.rendering_order())
        if len(items) < 2 or not is_closed_cutter(items[-1]):
            raise inkex.AbortExtension(
                "Select one closed shape and the paths or groups under it. "
                "The closed shape has to be the topmost selected item.")
        self.cutter = cutter = items[-1]
        self.shape = Shape(world_superpath(cutter))
        self.stub = self.svg.unittouu("0.5mm")
        targets = []
        for it in items[:-1]:
            if isinstance(it, PathElement):
                targets.append(it)
            elif isinstance(it, Group):
                targets.extend(e for e in it.descendants() if isinstance(e, PathElement))
        self.deleted = self.cut = 0
        self.skipped = []
        for el in targets:
            if el is cutter:
                continue
            if self.covered(world_superpath(el)):
                self.remove(el)
            elif el.get(SATIN) and len(el.path.to_superpath()) >= 2:
                for p in self.trim_satin(el):
                    self.finish_satin(p)
            else:
                self.trim_path(el)
        if not self.deleted and not self.cut:
            inkex.errormsg("The shape doesn't cover any of the selected items. Nothing was changed.")
        else:
            cutter.getparent().remove(cutter)
        if self.skipped:
            inkex.errormsg("Left alone, check these by hand: " + ", ".join(self.skipped))

    def covered(self, csp):
        return all(self.shape.inside(p) for sp in csp for p in sample(sp))

    def remove(self, el):
        el.getparent().remove(el)
        self.deleted += 1

    def trim_path(self, el):
        out, changed = [], False
        for sp in world_superpath(el):
            if len(sp) < 2:
                continue
            if subpath_closed(sp):
                if self.shape.crossings(sp):
                    self.skipped.append(f"{el.get_id()} (closed path partly covered)")
                    return
                if self.shape.inside(sp[0][1]):
                    changed = True
                else:
                    out.append(sp)
                continue
            parts = outside_pieces(sp, self.shape)
            if not parts or self.shape.crossings(sp):
                changed = True
            out.extend(parts)
        if not out:
            self.remove(el)
        elif changed:
            RerouteRail.write_back(self, el, out)
            self.cut += 1

    def trim_satin(self, el):
        """Cut one satin column. Returns the changed pieces, rails first in each."""
        csp, ia, ib, rails = rail_setup(el)
        to_local = -el.composed_transform()
        path = self.cutter.path.to_absolute().transform(to_local @ self.cutter.composed_transform())
        line_csp, polygons = [], []
        for sp in path.to_superpath():
            sp = close_subpath(sp)
            line_csp.append(sp)
            polygons.append(shape_polygon(sp))
        cuts = {k: [(s, None) for s in line_crossings(rails[k], line_csp)
                    if NODE_SNAP < s < rails[k].length - NODE_SNAP] for k in (ia, ib)}
        if not cuts[ia] and not cuts[ib]:
            covered = [self.covered([csp[k]]) for k in (ia, ib)]
            if all(covered):
                self.remove(el)
            if all(covered) or not any(covered):
                return []
            wcsp = world_superpath(el)
            RerouteRail.write_back(self, el, [wcsp[ia], wcsp[ib]] +
                                   [sp for i, sp in enumerate(wcsp) if i not in (ia, ib)])
            return [el]
        self.cut += 1
        if len(cuts[ia]) == len(cuts[ib]):
            parent = el.getparent()
            before = set(parent)
            CutSatinAtNodes.cut_column(self, el, csp, ia, ib, rails, cuts, polygons)
            return [c for c in parent if c not in before]
        # One side bitten: route the covered rail part along the shape's edge.
        wcsp = world_superpath(el)
        new_rails = []
        for k in (ia, ib):
            parts, _ = reroute_subpath(wcsp[k], self.shape)
            if len(parts) != 1:
                self.skipped.append(f"{el.get_id()} (rail cut into {len(parts)} pieces)")
                return []
            new_rails.append(parts[0])
        rungs = [sp for i, sp in enumerate(wcsp) if i not in (ia, ib)]
        RerouteRail.write_back(self, el, new_rails + rungs)
        return [el]

    def finish_satin(self, el):
        """Clean one cut piece whose subpaths 0 and 1 are its rails."""
        csp = [list(sp) for sp in world_superpath(el)]
        if len(csp) < 2:
            return
        rails = csp[:2]
        rungs = [sp for sp in csp[2:]
                 if not self.shape.crossings(sp) and not self.shape.inside(sp[0][1])]
        under = [self.covered([r]) for r in rails]
        if all(under):
            self.remove(el)
            return
        if any(under):
            k = under.index(True)
            other = rails[1 - k]
            if subpath_length(other) < self.stub:
                self.remove(el)
                return
            ring = self.shape.rings[0]
            v0 = nearest_param(ring, other[0][1])
            v1 = nearest_param(ring, other[-1][1])
            fwd, back = ring_arc(ring, v0, v1, True), ring_arc(ring, v0, v1, False)
            rails[k] = fwd if nodes_length(fwd) <= nodes_length(back) else back
        # A rung must cross each rail once and be shorter than both, or it reads as a rail.
        shortest = min(subpath_length(r) for r in rails)
        rungs = [sp for sp in rungs if subpath_length(sp) < shortest
                 and hit_count(sp, rails[0]) == 1 and hit_count(sp, rails[1]) == 1]
        RerouteRail.write_back(self, el, rails + rungs)


if __name__ == "__main__":
    TrimUnderShape().run()
