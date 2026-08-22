"""Stage 2: analytics over the track table.

Identity resolution lives here: ByteTrack/BoT-SORT IDs are per-appearance, so one person
who steps out of frame comes back as a new track_id. `resolve_identities` merges those
back together using each track's colour signature plus the fact that one person cannot be
in two places at once.
"""
import cv2
import numpy as np
import pandas as pd


def anchors(df, anchor="bottom_center"):
    x = (df.x1 + df.x2) / 2
    return x, (df.y2 if anchor == "bottom_center" else (df.y1 + df.y2) / 2)


def zone_columns(df, zones, anchor="bottom_center"):
    """One boolean column per zone, computed once. Every zone metric reads these."""
    ax, ay = anchors(df, anchor)
    pts = np.column_stack([ax, ay]).astype(np.float32)
    out = df.copy()
    for name, poly in zones.items():
        a = np.array(poly, np.int32)
        out[f"in_{name}"] = [cv2.pointPolygonTest(a, (float(x), float(y)), False) >= 0
                             for x, y in pts]
    return out


def classify_tracks(df, zones, cfg):
    """track_id -> staff | customer | walk_through | passer_by.

    Zone decides where someone is; dwell decides whether standing there means anything.
    At the counter the stairs and the customer's standing spot are ~40 px apart under this
    camera angle, so no polygon separates them — dwell plus travel does. A customer stands;
    someone crossing the frame covers more than their own height doing it.
    """
    d = zone_columns(df, zones, cfg.get("anchor", "bottom_center"))
    ax, ay = anchors(d, cfg.get("anchor", "bottom_center"))
    d = d.assign(_ax=ax, _ay=ay)
    frac = d.groupby("track_id")[[f"in_{z}" for z in zones]].mean()
    dwell = d.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min())
    g = d.groupby("track_id")
    # movement in body-heights, so perspective does not make far-away people look still
    travel = (np.hypot(g._ax.max() - g._ax.min(), g._ay.max() - g._ay.min())
              / (d.y2 - d.y1).groupby(d.track_id).median())

    role = {}
    for tid in frac.index:
        f = frac.loc[tid]
        if f["in_staff_zone"] >= cfg["staff_threshold"] and dwell[tid] >= cfg["staff_min_seconds"]:
            role[tid] = "staff"
        elif f.get("in_passersby", 0) >= 0.5:
            role[tid] = "passer_by"
        elif f["in_customer_side"] >= 0.5:
            standing = (dwell[tid] >= cfg["customer_min_seconds"]
                        and travel[tid] <= cfg["customer_max_travel"])
            role[tid] = "customer" if standing else "walk_through"
        else:
            role[tid] = "walk_through"
    return pd.Series(role, name="role")


def load_signatures(path):
    df = pd.read_parquet(path)
    return {int(r.track_id): np.asarray(r.sig, dtype=np.float64) for r in df.itertuples()}


def _distance(a, b):
    """1 - histogram intersection: 0 = identical, 1 = no shared colour mass."""
    return 1.0 - float(np.minimum(a, b).sum())


def resolve_identities(df, sigs, mergeable=None, threshold=0.55, overlap_tolerance=0.5):
    """track_id -> person_id. Walks tracks in start order, matching each to the closest
    known person whose timeline does not overlap it.

    `mergeable` is the set of track_ids whose appearance can be trusted — in practice the
    ones inside the shop. On the backlit stairs everyone is a dark silhouette against a
    lamp, so every signature matches every other; tracks outside the set stay separate,
    which is also what a pass-by count wants.
    """
    span = df.groupby("track_id").video_time_s.agg(["min", "max"])
    persons = []  # {"sig": mean histogram, "n": frames behind it, "iv": [(start, end)]}
    mapping = {}

    for tid in span["min"].sort_values().index:
        t0, t1 = span.loc[tid, "min"], span.loc[tid, "max"]
        sig = sigs.get(int(tid))
        ok = sig is not None and (mergeable is None or int(tid) in mergeable)
        best, best_d = None, threshold
        if ok:
            for i, p in enumerate(persons):
                if p["sig"] is None:
                    continue
                # a person cannot overlap themselves in time — this rules out most bad merges
                if any(t0 < b - overlap_tolerance and a + overlap_tolerance < t1
                       or a - overlap_tolerance <= t0 <= b + overlap_tolerance
                       for a, b in p["iv"]):
                    continue
                d = _distance(sig, p["sig"])
                if d < best_d:
                    best, best_d = i, d
        if best is None:
            persons.append({"sig": sig if ok else None, "n": 1, "iv": [(t0, t1)]})
            best = len(persons) - 1
        else:
            p = persons[best]
            p["sig"] = (p["sig"] * p["n"] + sig) / (p["n"] + 1)  # running mean
            p["n"] += 1
            p["iv"].append((t0, t1))
        mapping[int(tid)] = best + 1
    return mapping


def visits(df, mapping, return_gap_seconds=300.0):
    """Per person: visit count and total seconds on camera. Two appearances separated by
    more than `return_gap_seconds` count as separate visits — that is a repeat customer."""
    d = df.assign(person_id=df.track_id.map(mapping))
    out = []
    for pid, g in d.groupby("person_id"):
        span = g.groupby("track_id").video_time_s.agg(["min", "max"]).sort_values("min")
        n, prev_end = 1, span.iloc[0]["max"]
        for _, r in span.iloc[1:].iterrows():
            if r["min"] - prev_end > return_gap_seconds:
                n += 1
            prev_end = max(prev_end, r["max"])
        out.append((pid, len(span), n, span["max"].max() - span["min"].min(),
                    float(g.video_time_s.max() - g.video_time_s.min())))
    return pd.DataFrame(out, columns=["person_id", "tracks", "visits", "span_s", "seen_s"])


def _self_check():
    red = np.zeros(128); red[0] = 1.0
    blue = np.zeros(128); blue[64] = 1.0
    df = pd.DataFrame({
        "track_id":     [1, 1, 2, 2, 3, 3],
        "video_time_s": [0.0, 5.0, 6.0, 9.0, 20.0, 25.0],  # 1 then 3 are the same red person
        "y1": 0.0, "y2": 400.0,
    })
    m = resolve_identities(df, {1: red, 2: blue, 3: red})
    assert m[1] == m[3], f"same colour, disjoint in time, must merge: {m}"
    assert m[1] != m[2], f"different colour must not merge: {m}"

    # same colour but overlapping in time -> two people, never one
    df2 = pd.DataFrame({"track_id": [1, 1, 2, 2], "video_time_s": [0.0, 9.0, 3.0, 12.0],
                        "y1": 0.0, "y2": 400.0})
    m2 = resolve_identities(df2, {1: red, 2: red})
    assert m2[1] != m2[2], f"overlapping tracks cannot be one person: {m2}"

    # tracks outside the trusted set never merge, however alike they look
    assert len(set(resolve_identities(df, {1: red, 2: blue, 3: red}, mergeable=set()).values())) == 3

    v = visits(df, m, return_gap_seconds=5.0)
    assert v.loc[v.person_id == m[1], "visits"].iloc[0] == 2, "20 s gap is a return visit"
    print("self-check ok")


if __name__ == "__main__":
    _self_check()
