"""Analytics as pure functions over synthetic track tables. No video, no model."""
import numpy as np
import pandas as pd
import pytest

import analyze

ZONES = {
    "staff_zone":    [[0, 0], [100, 0], [100, 100], [0, 100]],
    "customer_side": [[200, 0], [300, 0], [300, 100], [200, 100]],
    "passersby":     [[400, 0], [500, 0], [500, 100], [400, 100]],
}
CFG = {
    "anchor": "bottom_center", "min_track_seconds": 1.0,
    "staff_threshold": 0.5, "staff_min_seconds": 1.5,
    "customer_min_seconds": 5.0, "customer_max_travel": 1.0,
    "identity_threshold": 0.55, "return_gap_seconds": 300.0,
    "zones": ZONES,
}


def rows(track_id, times, xs, ys, height=40.0, fps=15.0, stride=3):
    """One row per time; box is `height` tall with its bottom-centre anchor at (x, y)."""
    xs = [xs] * len(times) if np.isscalar(xs) else xs
    ys = [ys] * len(times) if np.isscalar(ys) else ys
    return pd.DataFrame({
        "frame_idx": [int(round(t * fps / stride)) * stride for t in times],
        "video_time_s": times, "track_id": track_id, "confidence": 0.9,
        "x1": [x - 10 for x in xs], "x2": [x + 10 for x in xs],
        "y1": [y - height for y in ys], "y2": ys,
    })


def sig(bin_index):
    s = np.zeros(128)
    s[bin_index] = 1.0
    return s


# --- filtering: the single point where the population is decided ------------------------

def test_short_tracks_filtered_before_counting(tmp_path):
    df = pd.concat([rows(1, [0.0, 2.0, 4.0], 50, 50),
                    rows(2, [0.0, 0.4], 50, 50)])            # 0.4 s ghost
    p = tmp_path / "tracks.parquet"
    df.to_parquet(p, index=False)
    out = analyze.load_tracks(p, CFG)
    assert set(out.track_id) == {1}


def test_load_tracks_fails_fast_without_zones(tmp_path):
    p = tmp_path / "tracks.parquet"
    rows(1, [0.0, 2.0], 50, 50).to_parquet(p, index=False)
    with pytest.raises(SystemExit, match="draw-zones"):
        analyze.load_tracks(p, {**CFG, "zones": {}})


def test_dwell_from_time_not_rows():
    """frame_idx gaps of 3 — dwell must still be 10 s. The stride-bookkeeping canary."""
    df = rows(1, [0.0, 5.0, 10.0], 50, 50)
    assert list(df.frame_idx) == [0, 75, 150]                  # genuinely gapped
    assert analyze.dwell_times(df)[1] == pytest.approx(10.0)


# --- occupancy -------------------------------------------------------------------------

def test_occupancy_max_within_second():
    """Two people at t=1.2, one at t=1.8. The 1-second bucket reports the spike."""
    df = pd.concat([rows(1, [1.2, 1.8], 50, 50), rows(2, [1.2], 60, 50)])
    tl = analyze.occupancy_timeline(df)
    assert tl.loc[tl.second == 1, "total"].iloc[0] == 2


def test_id_switch_within_a_second_does_not_inflate_occupancy():
    """One person, two sequential track IDs inside the same second, is still one person.
    Holds because the bucket maxes over frames and the two tracks never share one."""
    df = pd.concat([rows(1, [1.0, 1.2], 50, 50), rows(2, [1.4, 1.8], 50, 50)])
    assert analyze.occupancy_timeline(df).total.max() == 1


def test_two_people_in_one_frame_count_twice():
    df = pd.concat([rows(1, [1.0, 1.2], 50, 50), rows(2, [1.0, 1.2], 60, 50)])
    assert analyze.occupancy_timeline(df).total.max() == 2


def test_top_dwellers_ranked_by_time_on_camera():
    people = pd.DataFrame({"person_id": [1, 2, 3], "seen_s": [5.0, 40.0, 12.0],
                           "role": ["customer", "customer", "passer_by"]})
    top = analyze.top_dwellers(people, n=2)
    assert list(top.person_id) == [2, 3]


def test_peak_equals_timeline_max():
    df = pd.concat([rows(1, [0.0, 1.2, 2.0], 50, 50), rows(2, [1.2, 2.0], 60, 50)])
    tl = analyze.occupancy_timeline(df)
    count, _ = analyze.peak_occupancy(tl)
    assert count == tl.total.max()


# --- roles -----------------------------------------------------------------------------

def test_staff_threshold_boundary():
    """Exactly 0.5 of frames inside staff_zone is staff — the comparison is inclusive."""
    df = pd.concat([rows(1, [0.0, 1.0], 50, 50),        # inside staff_zone
                    rows(1, [2.0, 3.0], 250, 50)])      # inside customer_side
    assert analyze.classify_tracks(df, ZONES, CFG)[1] == "staff"


def test_staff_min_seconds_guard():
    """A 0.5 s track fully inside staff_zone is not staff — guard is seconds, not rows."""
    df = rows(1, [0.0, 0.5], 50, 50)
    assert analyze.classify_tracks(df, ZONES, CFG)[1] != "staff"


def test_customer_needs_dwell_and_stillness():
    still = rows(1, [0.0, 5.0, 10.0], 250, 50)                       # 10 s, no movement
    brief = rows(2, [0.0, 2.0], 250, 50)                             # 2 s, no movement
    crossing = rows(3, [0.0, 5.0, 10.0], [205, 250, 295], 50)        # 10 s, 90 px travel
    role = analyze.classify_tracks(pd.concat([still, brief, crossing]), ZONES, CFG)
    assert role[1] == "customer"
    assert role[2] == "walk_through"        # failed dwell
    assert role[3] == "walk_through"        # failed travel: 90 px over a 40 px box


def test_travel_is_normalised_by_height():
    """Same 30 px of movement: fine for a tall near box, disqualifying for a short far one."""
    near = rows(1, [0.0, 5.0, 10.0], [235, 250, 265], 50, height=100.0)
    far = rows(2, [0.0, 5.0, 10.0], [235, 250, 265], 50, height=20.0)
    role = analyze.classify_tracks(pd.concat([near, far]), ZONES, CFG)
    assert role[1] == "customer"
    assert role[2] == "walk_through"


# --- zone stats ------------------------------------------------------------------------

def test_zone_entry_reentry():
    """In, out, back in — that is two entries, not one and not three."""
    df = rows(1, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
              [250, 250, 350, 350, 250, 250], 50)     # in, in, out, out, in, in
    stats = analyze.zone_stats(df, ZONES, CFG)
    assert stats.loc["customer_side", "entries"] == 2


# --- service episodes ------------------------------------------------------------------

def test_service_episode_overlap():
    """Defined over roles, not raw zones: staff_zone covers ground no customer stands on."""
    staff = rows(1, [0.0, 5.0, 10.0, 15.0], 50, 50)
    cust_a = rows(2, [2.0, 7.0, 12.0], 250, 50)          # overlaps staff
    cust_b = rows(3, [40.0, 45.0, 50.0], 250, 50)        # no staff present
    df = pd.concat([staff, cust_a, cust_b])
    role = analyze.classify_tracks(df, ZONES, CFG)
    count, seconds = analyze.service_episodes(df, role)
    assert count == 1
    assert seconds == pytest.approx(10.0)                # 2.0 -> 12.0


# --- identity --------------------------------------------------------------------------

def test_adjacent_tracks_merge():
    """The ID-switch shape: one track ends, its successor starts 0.2 s later."""
    df = pd.concat([rows(1, [0.0, 10.0], 50, 50), rows(2, [10.2, 15.0], 50, 50)])
    m = analyze.resolve_identities(df, {1: sig(0), 2: sig(0)})
    assert m[1] == m[2]


def test_concurrent_tracks_never_merge():
    """Two tracks alive at once are two people, however alike they look."""
    df = pd.concat([rows(1, [0.0, 9.0], 50, 50), rows(2, [3.0, 12.0], 60, 50)])
    m = analyze.resolve_identities(df, {1: sig(0), 2: sig(0)})
    assert m[1] != m[2]


def test_different_appearance_never_merges():
    df = pd.concat([rows(1, [0.0, 5.0], 50, 50), rows(2, [6.0, 9.0], 50, 50)])
    m = analyze.resolve_identities(df, {1: sig(0), 2: sig(64)})
    assert m[1] != m[2]


def test_untrusted_tracks_never_merge():
    """Backlit zones produce identical signatures for different people."""
    df = pd.concat([rows(1, [0.0, 5.0], 450, 50), rows(2, [6.0, 9.0], 450, 50)])
    m = analyze.resolve_identities(df, {1: sig(0), 2: sig(0)}, mergeable=set())
    assert m[1] != m[2]


def test_ghost_track_cannot_join_a_person(tmp_path):
    """A sub-min_track_seconds ghost must be filtered before identity sees it."""
    real = rows(1, [0.0, 10.0], 50, 50)
    ghost = rows(2, [11.0, 11.4], 50, 50)
    p = tmp_path / "tracks.parquet"
    pd.concat([real, ghost]).to_parquet(p, index=False)
    df = analyze.load_tracks(p, CFG)
    m = analyze.resolve_identities(df, {1: sig(0), 2: sig(0)})
    assert 2 not in m


def test_seen_seconds_excludes_gaps():
    """A person tracked 0-10 and 100-110 was seen for 20 s, not 110."""
    df = pd.concat([rows(1, [0.0, 10.0], 50, 50), rows(2, [100.0, 110.0], 50, 50)])
    v = analyze.visits(df, {1: 1, 2: 1}, return_gap_seconds=30.0)
    assert v.seen_s.iloc[0] == pytest.approx(20.0)
    assert v.span_s.iloc[0] == pytest.approx(110.0)


def test_return_visit_needs_a_long_gap():
    df = pd.concat([rows(1, [0.0, 10.0], 50, 50), rows(2, [100.0, 110.0], 50, 50)])
    assert analyze.visits(df, {1: 1, 2: 1}, return_gap_seconds=30.0).visits.iloc[0] == 2
    assert analyze.visits(df, {1: 1, 2: 1}, return_gap_seconds=300.0).visits.iloc[0] == 1
