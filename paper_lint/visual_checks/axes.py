"""Find independent Cartesian frames from nested PDF clips, spines and scales."""

import re
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict

import numpy as np
import pymupdf as pm


def w(b):
    return b[2] - b[0]


def h(b):
    return b[3] - b[1]


def area(b):
    return w(b) * h(b)


def overlap(b, c):
    return (pm.Rect(b) & pm.Rect(c)).get_area() / max(1e-6, area(b))


def pad(b, d):
    return pm.Rect(b) + (-d, -d, d, d)


def cx(b):
    return (b[0] + b[2]) / 2


def cy(b):
    return (b[1] + b[3]) / 2


def centers(seq, tol):
    out = []
    for v in sorted(seq):
        if not out or v - out[-1] > tol:
            out.append(v)
    return out


def segments(d):
    for item in d["items"]:
        if item[0] == "l":
            yield item[1], item[2]
        elif item[0] == "re":
            r = item[1]
            yield r.tl, r.tr
            yield r.tl, r.bl
            yield r.bl, r.br
            yield r.tr, r.br
        elif item[0] == "qu":
            q = item[1]
            yield q.ul, q.ur
            yield q.ul, q.ll
            yield q.ll, q.lr
            yield q.ur, q.lr


def native(box, paths, spans, *, scales_out=None, vertical_only=None):
    nums = [
        dict(b=s["bbox"], s=s["em"]) for s in spans if re.fullmatch(r"[+−–-]?\d*\.?\d+%?", s["text"].strip())
    ]
    em = float(np.median([s["s"] for s in nums])) if nums else 8
    segs = []
    clips = Counter()
    rects = []
    for i, d in enumerate(paths):
        if d["type"] == "clip":
            clips[tuple(d["scissor"])] += 1
            continue
        if (
            len(d["items"]) == 1
            and d["items"][0][0] in {"re", "qu"}
            and all(min(abs(p.x - q.x), abs(p.y - q.y)) < 0.08 for p, q in segments(d))
        ):
            rects.append(d["rect"])
        if not d.get("color"):
            continue
        lum = 1 - (1 - sum(d["color"]) / len(d["color"])) * d["stroke_opacity"]
        for p, q in segments(d):
            if abs(p.x - q.x) < 0.08:
                o, y, l, r = "v", p.x, p.y, q.y
            elif abs(p.y - q.y) < 0.08:
                o, y, l, r = "h", p.y, p.x, q.x
            else:
                continue
            if abs(l - r) > 0.48:
                segs.append(
                    dict(
                        o=o,
                        y=y,
                        l=min(l, r),
                        r=max(l, r),
                        lum=lum,
                        wd=d["width"] or 0,
                        dash=[] if not (d.get("dashes") or "").strip(" []0") else [1],
                        id=i,
                    )
                )
    a = dict(b=box, clips=clips.items(), rects=rects, em=em, nums=nums, segs=segs)
    result = []
    for entry in inspect(a):
        scales = entry["score"]
        stems = scales["stem"]
        if entry["style"] not in ("box", "open", "part"):
            continue
        if max(stems.values()) < 2 and max(scales["num"].values()) < 3:
            continue
        if (
            entry["reason"] == "L+ticks"
            and not entry["clip"]
            and (max(stems["L"], stems["R"]) < 2 or max(stems["T"], stems["B"]) < 2)
        ):
            continue
        ticks = [
            s["s"]
            for s in nums
            if any(
                s["b"] in boxes
                for side, boxes in entry["numbers"].items()
                if side in "LB" and scales["num"][side] >= 2
            )
        ]
        if scales_out is not None:
            scales_out[tuple(entry["b"])] = entry["numbers"]
        rect = pm.Rect(entry["b"])
        if vertical_only is not None and rect.width < rect.height:
            # Keep the full frame list for shared-scale plots and existing measurements.
            if all(max(stems[k], scales["num"][k]) < 2 for k in "TB"):
                vertical_only.add(tuple(rect))
        result.append((rect, entry["style"], float(np.median(ticks)) if ticks else None))
    return result


def screen_width(a):
    return min(23, max(13, 2.6 * a["em"]))


def screen_height(a):
    return min(16, max(8.5, 1.4 * a["em"]))


def okregion(a, b):
    return (
        w(b) >= screen_width(a)
        and h(b) >= screen_height(a)
        and area(b) < 0.965 * area(a["b"])
        and overlap(b, pad(a["b"], 0.15)) > 0.985
    )


def upright(s):
    return s["o"] == "v"


def samebox(r, b, eps=0.55):
    return max(abs(u - v) for u, v in zip(r, b)) <= eps


class SegmentIndex:
    def __init__(self, segs):
        self.seg = {"h": [], "v": []}
        for s in segs:
            self.seg[s["o"]].append(s)
        self.num = {}
        for key, items in self.seg.items():
            items.sort(key=lambda v: v["y"])
            self.num[key] = [s["y"] for s in items]

    def take(self, o, low, high):
        n = self.num[o]
        return self.seg[o][bisect_left(n, low) : bisect_right(n, high)]


def proposals(a, index):
    zones = {}

    def offer(b, reason, amount=1):
        k = tuple(round(z, 2) for z in b)
        if not okregion(a, k):
            return
        s = zones.setdefault(k, dict(b=tuple(b), clip=0, rect=0, joint=0))
        s[reason] += amount

    for b, n in a["clips"]:
        if n >= 1:
            offer(b, "clip", n)
    for b in a["rects"]:
        offer(b, "rect")
    # Exposed lower-left L. Stroke style matching reduces accidental horizontal-grid junctions.
    for l in index.seg["v"]:
        if l["r"] - l["l"] < screen_height(a) or l["dash"] or l["lum"] > 0.905:
            continue
        for d in index.take("h", l["r"] - 0.75, l["r"] + 0.75):
            if (
                d["r"] - d["l"] < screen_width(a)
                or abs(d["l"] - l["y"]) > 0.75
                or d["dash"]
                or d["lum"] > 0.905
            ):
                continue
            offer([l["y"], l["l"], d["r"], d["y"]], "joint")
    # Coalesce duplicate proposals within a single linewidth, retaining clip boundaries as the primary coordinates.
    out = []
    buckets = defaultdict(list)
    for item in sorted(zones.values(), key=lambda r: (-bool(r["clip"]), -r["rect"], -area(r["b"]))):
        b = item["b"]
        x = int(b[0])
        y = int(b[1])
        match = next(
            (
                u
                for m in range(x - 1, x + 2)
                for n in range(y - 1, y + 2)
                for u in buckets[m, n]
                if samebox(u["b"], b)
            ),
            None,
        )
        if match:
            for k in ("clip", "rect", "joint"):
                match[k] += item[k]
        else:
            out.append(item)
            buckets[x, y].append(item)
    return out


def side_info(a, b, idx):
    x, y, u, v = b
    out = {}
    for edge, way, pos, left, right in [
        ("L", "v", x, y, v),
        ("T", "h", y, x, u),
        ("R", "v", u, y, v),
        ("B", "h", v, x, u),
    ]:
        gap = 0.68
        span = right - left
        options = []
        for seg in idx.take(way, pos - gap, pos + gap):
            if (
                seg["r"] - seg["l"] < 0.82 * span
                or abs(seg["l"] - left) > max(gap, 0.09 * span)
                or abs(seg["r"] - right) > max(gap, 0.09 * span)
            ):
                continue
            if seg["lum"] > 0.98 or seg["wd"] > 0.15 * span:
                continue
            options.append(seg)
        if options:

            def order(s):
                return (s["dash"] != [], round(s["lum"], 2), abs(s["y"] - pos), -s["wd"], -s["id"])

            out[edge] = min(options, key=order)
    return out


def steminfo(a, b, idx):
    x, y, u, v = b
    em = a["em"]
    tol = min(0.55, 0.10 * em)
    tt = {}
    mm = {}
    for edge, axis, pos, l, r in [
        ("L", "h", x, y, v),
        ("R", "h", u, y, v),
        ("T", "v", y, x, u),
        ("B", "v", v, x, u),
    ]:
        found = []
        for seg in idx.take(axis, l - 0.25, r + 0.25):
            delta = seg["r"] - seg["l"]
            a0 = seg["l"] - pos
            b0 = seg["r"] - pos
            if delta < 0.5 or delta > min(10, 1.05 * em) or a0 > tol or b0 < -tol:
                continue
            if seg["lum"] > 0.9 or seg["wd"] > 1.35:
                continue
            if min(abs(a0), abs(b0)) > tol:
                continue
            found.append(seg)
        tt[edge] = centers([z["y"] for z in found], 0.5)
        mm[edge] = [z["id"] for z in found]
    return tt, mm


def numeric_ticks(a, b, stems):
    x, y, u, v = b
    e = a["em"]
    result = {}
    for edge in "LTRB":
        slots = []
        for o in a["nums"]:
            r = o["b"]
            em = o["s"]
            if em < 1.4 or em > min(3 * e, 0.75 * max(w(b), h(b))):
                continue
            if edge in "LR":
                t = cy(r)
                g = x - r[2] if edge == "L" else r[0] - u
                if t < y - 0.7 * em or t > v + 0.7 * em:
                    continue
            else:
                t = cx(r)
                g = y - r[3] if edge == "T" else r[1] - v
                if t < x - 0.7 * em or t > u + 0.7 * em:
                    continue
            # A legend can sit just above the actual x scale. Only count labels
            # registered to this edge's ticks, or directly beside a stemless spine.
            marked = len(stems[edge]) >= 2
            if marked and not any(abs(t - pos) <= 0.55 * em for pos in stems[edge]):
                continue
            if -0.28 * em <= g <= (1.55 if marked else 0.75) * em:
                slots.append((t, g, r))
        # A numeric scale needs aligned terminals. An isolated label is not a scale.
        if slots:
            best = max(([v for v in slots if abs(v[1] - z[1]) <= 0.60 * e] for z in slots), key=len)
        else:
            best = []
        result[edge] = [x[2] for x in best]
    return result


def inside_origin(sides, idx):
    # Four quadrants may each be emitted as an L at the origin. The origin is not a panel corner.
    if not {"L", "B"} <= sides.keys():
        return False
    l, d = sides["L"], sides["B"]

    def continuation(s, reverse):
        span = s["r"] - s["l"]
        for t in idx.take(s["o"], s["y"] - 0.33, s["y"] + 0.33):
            if abs(t["wd"] - s["wd"]) > 0.15 or abs(t["lum"] - s["lum"]) > 0.12 or t["dash"]:
                continue
            if t["r"] - t["l"] < 0.32 * span:
                continue
            if abs((t["r"] - s["l"]) if reverse else (t["l"] - s["r"])) < 0.65:
                return True
        return False

    return continuation(l, False) and continuation(d, True)


def inspect_axis(a, prop, idx):
    b = prop["b"]
    sides = side_info(a, b, idx)
    stems, tids = steminfo(a, b, idx)
    nums = numeric_ticks(a, b, stems)
    nc = {k: len(centers([cy(z) if k in "LR" else cx(z) for z in num], 0.75)) for k, num in nums.items()}
    tc = {k: len(v) for k, v in stems.items()}
    sides0 = {k: s for k, s in sides.items() if not s["dash"] and s["lum"] < 0.91}
    is_l = "L" in sides0 and "B" in sides0
    strong_l = is_l and max(sides0[k]["lum"] for k in "LB") < 0.86
    if is_l:
        ref = max(sides0[k]["lum"] for k in "LB")
        spines = {k: s for k, s in sides0.items() if k in "LB" or s["lum"] <= ref + 0.12}
        style = "box" if len(spines) == 4 else "open" if len(spines) == 2 else "part"
    else:
        spines = sides0
        style = "none" if not spines else "partial"
    score = dict(num=nc, stem=tc, crop=prop["clip"], rect=prop["rect"], joint=prop["joint"], style=style)
    n = max(nc.values())
    nt = max(tc.values())
    reason = None
    # Repeated clipping to the same frame is also evidence for plots with shared scales.
    if (
        strong_l
        and n >= 2
        and (nt >= 2 or (nc["L"] >= 2 and nc["B"] >= 2) or (prop["clip"] >= 2 and max(nc["L"], nc["B"]) >= 3))
    ):
        reason = "L+scale"
    elif strong_l and max(tc["L"], tc["B"]) >= 2 and (prop["clip"] >= 2 or sum(tc.values()) >= 4):
        reason = "L+ticks"
    elif is_l and nt >= 2 and n >= 2:
        reason = "faintL+scale"
    elif (prop["clip"] >= 2 and prop["rect"]) and nt >= 2:
        reason = "clip+scale"
    if reason and style == "open" and not prop["clip"] and not prop["rect"] and inside_origin(spines, idx):
        return dict(**prop, score=score, accepted=False, discard="interior-origin")
    if reason is None:
        return dict(**prop, score=score, accepted=False)
    return dict(
        **prop,
        score=score,
        accepted=True,
        reason=reason,
        style=style,
        spines=spines,
        ticks=stems,
        numbers=nums,
        stem_ids=tids,
    )


def conflicts(b, other, limit, independent):
    """Suppress repeated outlines and partial overlaps, retaining independently scaled insets."""
    small, large = sorted((b, other), key=area)
    coverage = overlap(small, large)
    if coverage <= limit:
        return False
    inset = (
        coverage >= 0.98
        and area(small) < 0.75 * area(large)
        and small[0] > large[0] + 1.5
        and small[3] < large[3] - 1.5
    )
    return not (inset and independent)


def inspect(a):
    index = SegmentIndex(a["segs"])
    candidates = []
    for prop in proposals(a, index):
        candidates.append(inspect_axis(a, prop, index))
    out = []
    for e in sorted((c for c in candidates if c["accepted"]), key=lambda c: -area(c["b"])):
        # An inset needs its own two scales, not just numbers near one outer spine.
        independent = all(e["score"]["stem"][side] >= 2 for side in "LB")
        if not any(conflicts(e["b"], old["b"], 0.20, independent) for old in out):
            out.append(e)
    out.sort(key=lambda u: (u["b"][1], u["b"][0]))
    return out


def supported(rgb, origin, z, b):
    """Check that the proposed left and bottom spines survived clipping and overpainting."""
    x, y, u, v = [round(t * z - origin[i % 2]) for i, t in enumerate(b)]
    dx = round((u - x) * 0.03)
    dy = round((v - y) * 0.03)
    margin = round(0.65 * z)
    lhs = rgb[y + dy : v - dy, max(0, x - margin) : x + margin + 1]
    base = rgb[max(0, v - margin) : v + margin + 1, x + dx : u - dx]
    return (
        lhs.size
        and base.size
        and (lhs.min(axis=(1, 2)) <= 242).mean() >= 0.8
        and (base.min(axis=(0, 2)) <= 242).mean() >= 0.8
    )


def dark_segments(u, scale, limit, depth=224):
    # u is 8-bit grayscale. Join tiny interruptions, require visibility and linear contrast.
    m, n = u.shape
    if n < limit or m < 8:
        return []
    k = u <= depth
    k = k.copy(order="C")
    # Close small internal dropout while retaining endpoints.
    for j in (1, 2):
        if j == 2 and scale < 3:
            break
        bridge = k[:, : -j - 1] & k[:, j + 1 :]
        for t in range(1, j + 1):
            k[:, t : n - j - 1 + t] |= bridge
    edges = np.flatnonzero(np.diff(np.pad(k, ((0, 0), (1, 1))), axis=1))
    if edges.size < 2:
        return []
    edge2 = edges.reshape(-1, 2)
    wide = edge2[edge2[:, 1] - edge2[:, 0] >= limit]
    if not wide.size:
        return []
    gap = max(2, round(scale * 1.5))
    offset = max(1, round(0.25 * scale))
    out = []
    for l, r in wide:
        y, x = divmod(int(l), n + 1)
        end = int(r) % (n + 1)
        if y < gap or y + gap >= m:
            continue
        row = u[y, x:end]
        if (row <= depth).mean() < 0.82:
            continue
        # A plot spine usually has a light strip on at least one side. Thick fills lack two independent strips.
        left = u[y - gap, x:end]
        right = u[y + gap, x:end]
        white1 = (left >= 239).mean()
        white2 = (right >= 239).mean()
        if max(white1, white2) < 0.46 or min(white1, white2) < 0.07:
            continue
        center = 255 - float(row.mean())
        delta1 = float(left.mean()) - 255 + center
        delta2 = float(right.mean()) - 255 + center
        if min(delta1, delta2) < -center * 0.6 or max(delta1, delta2) < 17:
            continue
        if np.std(row) > 76:
            continue
        # Reject dark areas without a local ridge, including color fills with a bright edge.
        if min(float(u[y - offset, x:end].mean()), float(u[y + offset, x:end].mean())) + 2 < 255 - center:
            continue
        out.append((y, x, end, center, white1, white2))
    # Suppress duplicate detections of the two antialiased edges.
    selected = []
    for a in sorted(out, key=lambda q: -(q[2] - q[1]) * q[3]):
        if any(
            abs(a[0] - b[0]) <= max(1, scale * 0.9)
            and (min(a[2], b[2]) - max(a[1], b[1])) > 0.74 * min(a[2] - a[1], b[2] - b[1])
            for b in selected
        ):
            continue
        selected.append(a)
    return sorted(selected)


def project_runs(mask, lim=1, gap=0):
    x = np.flatnonzero(np.diff(np.r_[False, mask, False])).reshape(-1, 2)
    runs = []
    for l, r in x:
        if runs and l - runs[-1][1] <= gap:
            runs[-1] = (runs[-1][0], int(r))
        else:
            runs.append((int(l), int(r)))
    return [(l, r) for l, r in runs if r - l >= lim]


def count_ticks(m, axis, lo, hi, z, sign, depth):
    near, far = max(1, round(0.75 * z)), round(2.4 * z)
    strip = (
        m[max(axis - far, 0) : max(0, axis - near), lo:hi] if sign < 0 else m[axis + near : axis + far, lo:hi]
    )
    runs = project_runs((strip < depth).any(axis=0))
    return sum(a > z * 0.15 and b < hi - lo - z * 0.15 and b - a <= 2 * z for a, b in runs)


def pixel_proposals(m, lines, cols, z, depth):
    gap = max(2, round(1.6 * z))
    allow = max(3, round(z * 4.75))
    X = [v[0] for v in cols]
    Y = [v[0] for v in lines]

    def along(v, index, point, delta):
        return v[bisect_left(index, point - delta) : bisect_right(index, point + delta)]

    def close(x, y, step=gap):
        return abs(x - y) <= step

    def side_score(l, start, end, direct):
        err1 = abs(l[1] - start)
        err2 = abs(l[2] - end)
        if err1 > allow or err2 > allow or min(err1, err2) > gap:
            return 0
        return l[3] / (1 + (err1 + err2) / max(gap, 2))

    for b in lines:
        bottom, l, r = b[:3]
        for a in along(cols, X, l, allow):
            left, t, u = a[:3]
            if not close(bottom, u, allow) or left >= r or bottom <= t:
                continue
            if not close(bottom, u) and not close(left, l):
                continue
            R = along(cols, X, r, gap)
            T = along(lines, Y, t, gap)
            tt = [q for q in T if side_score(q, left, r, "h")]
            rr = [q for q in R if side_score(q, t, bottom, "v")]
            rt = max(rr, key=lambda q: side_score(q, t, bottom, "v"), default=None)
            top = max(tt, key=lambda q: side_score(q, left, r, "h"), default=None)
            right = rt[0] if rt else r - 1
            y = top[0] if top else t
            if bottom - y < 9 * z or right - left < 14 * z:
                continue
            if (
                top
                and rt
                and count_ticks(m.T, left, y, bottom, z, -1, depth) >= 2
                and count_ticks(m, bottom, left, right, z, 1, depth) >= 2
            ):
                yield [left, y, right, bottom]


def raster_frames(rgb, origin, zoom, images, frames):
    """A raster frame needs all four sides and repeated exterior ticks in both directions."""
    gray = (
        54 * rgb[:, :, 0].astype(np.uint16)
        + 183 * rgb[:, :, 1].astype(np.uint16)
        + 19 * rgb[:, :, 2].astype(np.uint16)
    ) >> 8
    hlines = dark_segments(gray, zoom, 15 * zoom)
    vlines = dark_segments(gray.T, zoom, 9 * zoom)
    candidates = pixel_proposals(gray, hlines, vlines, zoom, 224)
    for item in sorted(candidates, key=area, reverse=True):
        b = pm.Rect([(q + 0.5 + origin[j % 2]) / zoom for j, q in enumerate(item)])
        if not any(overlap(b, r) >= 0.95 for r in images):
            continue
        if not any(conflicts(b, r, 0.1, independent=True) for r, _, _ in frames):
            frames.append((b, "box", None))
