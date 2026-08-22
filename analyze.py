"""Stages 2 and 3: analytics over the track table, then the report.

Order is load-bearing and enforced by `analyze_video`: filter -> classify -> resolve
identities. A ghost track that reaches identity resolution can be merged into a real
person and inflate their numbers, so filtering happens once, in `load_tracks`.
"""
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


# --- loading and geometry ---------------------------------------------------------------

def anchors(df, anchor="bottom_center"):
    x = (df.x1 + df.x2) / 2
    return x, (df.y2 if anchor == "bottom_center" else (df.y1 + df.y2) / 2)


def zone_columns(df, zones, anchor="bottom_center"):
    """One boolean column per zone, computed once. Every zone metric reads these."""
    ax, ay = anchors(df, anchor)
    out = df.copy()
    for name, poly in zones.items():
        a = np.array(poly, np.int32)
        out[f"in_{name}"] = [cv2.pointPolygonTest(a, (float(x), float(y)), False) >= 0
                             for x, y in zip(ax, ay)]
    return out


def dwell_times(df):
    """Per track, last sighting minus first — from video_time_s, never row counts."""
    return df.groupby("track_id").video_time_s.agg(lambda s: s.max() - s.min())


def load_tracks(path, cfg):
    """The single filter point: every metric downstream counts the same population."""
    if not cfg.get("zones"):
        raise SystemExit("no zones in config.yaml — run --draw-zones first")
    df = pd.read_parquet(path)
    keep = dwell_times(df)
    keep = keep[keep >= cfg["min_track_seconds"]].index
    return zone_columns(df[df.track_id.isin(keep)].copy(), cfg["zones"],
                        cfg.get("anchor", "bottom_center"))


# --- roles ------------------------------------------------------------------------------

def classify_tracks(df, zones, cfg):
    """track_id -> staff | customer | walk_through | passer_by.

    Zone says where someone is; dwell and travel say whether standing there means anything.
    At the counter the stairs and a customer's standing spot are ~40 px apart under this
    camera, so no polygon separates them. A customer stands; someone crossing covers more
    than their own height doing it — normalised by box height, so perspective cannot make a
    distant walker look still.
    """
    d = zone_columns(df, zones, cfg.get("anchor", "bottom_center"))
    ax, ay = anchors(d, cfg.get("anchor", "bottom_center"))
    d = d.assign(_ax=ax, _ay=ay)
    frac = d.groupby("track_id")[[f"in_{z}" for z in zones]].mean()
    dwell = dwell_times(d)
    g = d.groupby("track_id")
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


# --- occupancy and zones ----------------------------------------------------------------

def occupancy_timeline(df, roles=None):
    """People per second, taking the max within each 1-second bucket so a brief spike
    survives; averaging would hide exactly the moment worth seeing.

    Counting tracks rather than resolved persons is safe here: the bucket takes the max
    over frames, and two tracks belonging to one person can never share a frame because
    `resolve_identities` refuses to merge tracks that overlap in time.
    """
    d = df.assign(second=df.video_time_s.astype(int))

    def per_second(frame):
        if frame.empty:
            return pd.Series(dtype=int)
        return frame.groupby(["second", "frame_idx"]).track_id.nunique().groupby("second").max()

    tl = per_second(d).rename("total").reset_index()
    if roles is not None:
        r = d.assign(role=d.track_id.map(roles))
        for column, want in (("staff", "staff"), ("customers", "customer")):
            counts = per_second(r[r.role == want])
            tl[column] = tl.second.map(counts).fillna(0).astype(int)
    return tl


def top_dwellers(people, n=5):
    """The people who spent longest on camera — the ones worth going back to the video for."""
    return people.sort_values("seen_s", ascending=False).head(n)


def peak_occupancy(timeline):
    if timeline.empty:
        return 0, None
    i = timeline.total.idxmax()
    return int(timeline.total[i]), int(timeline.second[i])


def _episodes(times, inside):
    """Contiguous (start, end) runs where `inside` is True."""
    out, start = [], None
    for k, v in enumerate(inside):
        if v and start is None:
            start = times[k]
        elif not v and start is not None:
            out.append((start, times[k - 1]))
            start = None
    if start is not None:
        out.append((start, times[-1]))
    return out


def zone_stats(df, zones, cfg):
    """Per zone: entry events and mean time spent inside per entry."""
    d = zone_columns(df, zones, cfg.get("anchor", "bottom_center")).sort_values(
        ["track_id", "video_time_s"])
    out = {}
    for z in zones:
        entries, durations = 0, []
        for _, g in d.groupby("track_id"):
            for a, b in _episodes(g.video_time_s.to_numpy(), g[f"in_{z}"].to_numpy()):
                entries += 1
                durations.append(b - a)
        out[z] = {"entries": entries,
                  "mean_dwell_s": float(np.mean(durations)) if durations else 0.0}
    return pd.DataFrame(out).T


def _merge(intervals, tolerance=0.0):
    merged = []
    for a, b in sorted(intervals):
        if merged and a - merged[-1][1] <= tolerance:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    return merged


def service_episodes(df, roles):
    """Stretches with a customer present while staff are present.

    Defined over *roles*, not raw zones: staff_zone covers ground no customer stands on,
    so a zone-based definition would fire on anyone crossing the far walkway.
    """
    span = df.groupby("track_id").video_time_s.agg(["min", "max"])
    def spans(want):
        ids = [t for t in span.index if roles.get(t) == want]
        return _merge([[span.loc[t, "min"], span.loc[t, "max"]] for t in ids])

    staff, customers = spans("staff"), spans("customer")
    overlaps = [(max(a, c), min(b, d)) for a, b in staff for c, d in customers
                if min(b, d) > max(a, c)]
    return len(overlaps), float(sum(b - a for a, b in overlaps))


# --- identity ---------------------------------------------------------------------------

def load_signatures(path):
    df = pd.read_parquet(path)
    return {int(r.track_id): np.asarray(r.sig, dtype=np.float64) for r in df.itertuples()}


def _distance(a, b):
    """1 - histogram intersection: 0 = identical, 1 = no shared colour mass."""
    return 1.0 - float(np.minimum(a, b).sum())


def resolve_identities(df, sigs, mergeable=None, threshold=0.55, overlap_tolerance=0.5):
    """track_id -> person_id. Tracker IDs are per-appearance: step out of frame and you
    come back as a new one. Each track is matched to the closest known person under two
    constraints — appearance distance, and the fact that one person cannot be in two
    places at once, which rules out most bad merges for free.

    `mergeable` is the set of track_ids whose appearance can be trusted. Backlit people
    are all the same dark silhouette, so every signature there matches every other; tracks
    outside the set stay separate, which is what a pass-by count wants anyway.
    """
    span = df.groupby("track_id").video_time_s.agg(["min", "max"])
    persons, mapping = [], {}

    for tid in span["min"].sort_values().index:
        t0, t1 = span.loc[tid, "min"], span.loc[tid, "max"]
        sig = sigs.get(int(tid))
        ok = sig is not None and (mergeable is None or int(tid) in mergeable)
        best, best_d = None, threshold
        if ok:
            for i, p in enumerate(persons):
                if p["sig"] is None:
                    continue
                # overlapping in time by more than jitter means two different people
                if any(min(b, t1) - max(a, t0) > overlap_tolerance for a, b in p["iv"]):
                    continue
                d = _distance(sig, p["sig"])
                if d < best_d:
                    best, best_d = i, d
        if best is None:
            persons.append({"sig": sig if ok else None, "n": 1, "iv": [(t0, t1)]})
            best = len(persons) - 1
        else:
            p = persons[best]
            p["sig"] = (p["sig"] * p["n"] + sig) / (p["n"] + 1)   # running mean
            p["n"] += 1
            p["iv"].append((t0, t1))
        mapping[int(tid)] = best + 1
    return mapping


def visits(df, mapping, return_gap_seconds=300.0):
    """Per person: visit count, span, and time actually on camera.

    `seen_s` sums the individual stretches; `span_s` is last sighting minus first. They
    differ by the gaps, and reporting the span as dwell would overstate every merged person.
    """
    d = df.assign(person_id=df.track_id.map(mapping))
    out = []
    for pid, g in d.groupby("person_id"):
        span = g.groupby("track_id").video_time_s.agg(["min", "max"]).sort_values("min")
        n, prev_end = 1, span.iloc[0]["max"]
        for _, r in span.iloc[1:].iterrows():
            if r["min"] - prev_end > return_gap_seconds:
                n += 1
            prev_end = max(prev_end, r["max"])
        out.append((pid, len(span), n,
                    span["max"].max() - span["min"].min(),
                    float((span["max"] - span["min"]).sum())))
    return pd.DataFrame(out, columns=["person_id", "tracks", "visits", "span_s", "seen_s"])


# --- report -----------------------------------------------------------------------------

def _md_table(frame, index_name):
    """ponytail: three lines instead of a tabulate dependency for one table."""
    head = f"| {index_name} | " + " | ".join(frame.columns) + " |"
    rule = "|---" * (len(frame.columns) + 1) + "|"
    fmt = lambda v: f"{v:g}" if isinstance(v, (int, float, np.number)) else str(v)
    body = [f"| {i} | " + " | ".join(fmt(v) for v in r) + " |"
            for i, r in zip(frame.index, frame.to_numpy())]
    return "\n".join([head, rule, *body])


def _clock(seconds, start_time):
    if start_time is None:
        return f"{int(seconds // 60)}:{int(seconds % 60):02d}"
    return (pd.Timestamp(start_time) + pd.Timedelta(seconds=seconds)).strftime("%H:%M:%S")


def _charts(out_dir, timeline, people, zstats, start_time):
    charts = out_dir / "charts"
    charts.mkdir(exist_ok=True)

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.stackplot(timeline.second, timeline.get("staff", 0), timeline.get("customers", 0),
                 labels=["staff", "customers"], colors=["#4c78a8", "#f58518"])
    ax.plot(timeline.second, timeline.total, color="#333", lw=1, label="total")
    ax.set_xlabel("wall clock" if start_time else "seconds from start")
    ax.set_ylabel("people")
    ax.set_title("Occupancy")
    if start_time:
        ax.xaxis.set_major_formatter(
            matplotlib.ticker.FuncFormatter(lambda s, _: _clock(s, start_time)))
    ax.legend(loc="upper right")
    fig.tight_layout(); fig.savefig(charts / "occupancy.png", dpi=110); plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    ax.hist(people.seen_s, bins=12, color="#4c78a8")
    ax.set_xlabel("seconds on camera"); ax.set_ylabel("people")
    ax.set_title("Time on camera per person")
    fig.tight_layout(); fig.savefig(charts / "dwell_hist.png", dpi=110); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].bar(zstats.index, zstats.entries, color="#4c78a8")
    axes[0].set_title("Entries per zone")
    axes[1].bar(zstats.index, zstats.mean_dwell_s, color="#f58518")
    axes[1].set_title("Mean dwell per entry (s)")
    for a in axes:
        a.tick_params(axis="x", rotation=20)
    fig.tight_layout(); fig.savefig(charts / "zones.png", dpi=110); plt.close(fig)


def analyze_video(out_dir, cfg):
    """Stages 2 and 3 end to end. Reads the parquet, writes metrics, charts, summary."""
    out_dir = Path(out_dir)
    df = load_tracks(out_dir / "tracks.parquet", cfg)
    if df.empty:
        print("warning: no tracks survived filtering — report will be empty")
    role = classify_tracks(df, cfg["zones"], cfg)

    sig_path = out_dir / "signatures.parquet"
    sigs = load_signatures(sig_path) if sig_path.exists() else {}
    if not sigs:
        print("warning: no signatures.parquet — identity merging skipped, counts are per-track")
    trusted = set(role[role.isin(["staff", "customer"])].index)
    mapping = resolve_identities(df, sigs, mergeable=trusted,
                                 threshold=cfg["identity_threshold"])

    people = visits(df, mapping, cfg["return_gap_seconds"])
    # a person's role is the strongest role any of their tracks earned
    order = ["staff", "customer", "walk_through", "passer_by"]
    per_person = {}
    for tid, pid in mapping.items():
        r = role.get(tid, "walk_through")
        if pid not in per_person or order.index(r) < order.index(per_person[pid]):
            per_person[pid] = r
    people["role"] = people.person_id.map(per_person)

    timeline = occupancy_timeline(df, role)
    peak, peak_at = peak_occupancy(timeline)
    zstats = zone_stats(df, cfg["zones"], cfg)
    episodes, episode_seconds = service_episodes(df, role)
    start_time = cfg.get("start_time")

    customers = people[people.role == "customer"]
    metrics = {
        "tracks_after_filter": int(df.track_id.nunique()),
        "unique_people": int(len(people)),
        "people_by_role": people.role.value_counts().to_dict(),
        "repeat_visitors": int((people.visits > 1).sum()),
        "peak_occupancy": peak,
        "peak_at": _clock(peak_at, start_time) if peak_at is not None else None,
        "customer_seconds_mean": float(customers.seen_s.mean()) if len(customers) else 0.0,
        "customer_seconds_median": float(customers.seen_s.median()) if len(customers) else 0.0,
        "zones": zstats.to_dict("index"),
        "service_episodes": {"count": episodes, "total_seconds": round(episode_seconds, 1)},
        "top_dwellers": top_dwellers(people).round(1).to_dict("records"),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    _charts(out_dir, timeline, people, zstats, start_time)

    by_role = metrics["people_by_role"]
    (out_dir / "summary.md").write_text(f"""# {out_dir.name}

**{by_role.get('customer', 0)} customers · {by_role.get('staff', 0)} staff · \
{by_role.get('passer_by', 0)} passers-by · peak {peak} people at {metrics['peak_at']}**

| Metric | Value |
|---|---|
| Unique people | {len(people)} |
| Customers | {by_role.get('customer', 0)} |
| Staff | {by_role.get('staff', 0)} |
| Passers-by | {by_role.get('passer_by', 0)} |
| Walk-throughs | {by_role.get('walk_through', 0)} |
| Repeat visitors | {metrics['repeat_visitors']} |
| Peak occupancy | {peak} at {metrics['peak_at']} |
| Mean time per customer | {metrics['customer_seconds_mean']:.1f} s |
| Median time per customer | {metrics['customer_seconds_median']:.1f} s |

## Per zone

{_md_table(zstats.round(1), 'zone')}

## Longest on camera

{_md_table(top_dwellers(people).set_index('person_id')[['role', 'tracks', 'visits', 'seen_s']].round(1), 'person')}

`tracks` is how many tracker IDs that person was split across before identity resolution
merged them — a number worth watching, since a high count on a short `seen_s` means the
detector kept losing them.

![occupancy](charts/occupancy.png)
![dwell](charts/dwell_hist.png)
![zones](charts/zones.png)

## Approximate — treat with suspicion

**Service episodes: {episodes}, totalling {episode_seconds:.0f} s.** A stretch with a
customer present while staff are present. It compounds both zone polygons, the anchor
choice, the dwell and travel thresholds, *and* the staff heuristic — it is the first
number to distrust.

## Known limitations

- **Passer-by counts are an upper bound.** On the backlit staircase every person reduces
  to the same dark silhouette, so identity merging is deliberately not applied there. One
  person walking past twice counts twice.
- **Repeat visitors are same-recording only.** Identity matches clothing colour, not faces.
- **Staff classification is positional.** Everything right of the counter's floor edge is
  `staff_zone`, so anyone crossing the far walkway is counted as staff.
- Times are {'wall clock, from the configured start_time' if start_time else
  'relative to video start (set start_time in config.yaml for wall clock)'}.
""")
    print(f"{len(people)} people ({by_role}) · peak {peak} at {metrics['peak_at']} · "
          f"{episodes} service episodes")
    return metrics
