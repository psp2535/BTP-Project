"""Trajectory cleaning and aggregation of T-Drive GPS logs to cell-hour statistics.

The raw files are streamed taxi by taxi; nothing but small aggregate arrays is
kept in memory, so the full data set (10,357 taxis) is processed in a few minutes.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from . import config as C

EARTH_R = 6371000.0
_DAY0 = np.datetime64(C.DAYS[0] + "T00:00:00")
SPEED_BINS = np.arange(0.0, 122.0, 2.0)  # km/h histogram edges


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in metres (vectorised)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2.0) ** 2
    return 2.0 * EARTH_R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def to_cell(lat, lon):
    """Map coordinates to (row, col); returns -1 for points outside the box."""
    min_lat, min_lon, max_lat, max_lon = C.BBOX
    r = np.floor((lat - min_lat) / (max_lat - min_lat) * C.N_ROWS).astype(np.int64)
    c = np.floor((lon - min_lon) / (max_lon - min_lon) * C.N_COLS).astype(np.int64)
    bad = (r < 0) | (r >= C.N_ROWS) | (c < 0) | (c >= C.N_COLS)
    r[bad] = -1
    c[bad] = -1
    return r, c


def cell_centroids():
    """Latitude and longitude of every cell centroid, arrays of shape (rows, cols)."""
    min_lat, min_lon, max_lat, max_lon = C.BBOX
    lat = min_lat + (np.arange(C.N_ROWS) + 0.5) * (max_lat - min_lat) / C.N_ROWS
    lon = min_lon + (np.arange(C.N_COLS) + 0.5) * (max_lon - min_lon) / C.N_COLS
    return np.meshgrid(lat, lon, indexing="ij")


def empty_aggregate():
    shape = (C.N_DAYS, C.N_HOURS, C.N_ROWS, C.N_COLS)
    return dict(
        dist=np.zeros(shape), time=np.zeros(shape), nseg=np.zeros(shape),
        points=np.zeros((C.N_ROWS, C.N_COLS)),
        speed_hist=np.zeros((C.N_DAYS, C.N_HOURS, len(SPEED_BINS) - 1)),
        counts=np.zeros(6),  # raw points, in-box points, pairs, kept segments, parked, too fast
    )


def aggregate_files(paths):
    """Aggregate a list of raw taxi files into cell-hour sums.

    A *segment* is a pair of consecutive fixes of one taxi with a gap of
    MIN_DT_S..MAX_DT_S seconds.  Its displacement speed is attributed to the
    cells that contain its start point, mid point and end point (equal shares),
    in the hour that contains its mid time.  Segments slower than MIN_SPEED_KMH
    (parked or waiting taxis) or faster than MAX_SPEED_KMH (GPS jumps) are dropped.
    """
    agg = empty_aggregate()
    for path in paths:
        if os.path.getsize(path) == 0:
            continue
        df = pd.read_csv(path, header=None, names=["id", "ts", "lon", "lat"],
                         parse_dates=["ts"])
        agg["counts"][0] += len(df)
        df = df.drop_duplicates("ts").sort_values("ts")
        lat = df["lat"].to_numpy(float)
        lon = df["lon"].to_numpy(float)
        ts = df["ts"].to_numpy("datetime64[s]")
        r, c = to_cell(lat, lon)
        inside = r >= 0
        agg["counts"][1] += int(inside.sum())
        np.add.at(agg["points"], (r[inside], c[inside]), 1.0)
        if len(df) < 2:
            continue
        dt = (ts[1:] - ts[:-1]).astype(float)
        ok = inside[1:] & inside[:-1] & (dt >= C.MIN_DT_S) & (dt <= C.MAX_DT_S)
        agg["counts"][2] += int(ok.sum())
        if not ok.any():
            continue
        i = np.nonzero(ok)[0]
        d = haversine_m(lat[i], lon[i], lat[i + 1], lon[i + 1])
        dts = dt[i]
        v = d / dts * 3.6
        agg["counts"][4] += int((v < C.MIN_SPEED_KMH).sum())
        agg["counts"][5] += int((v > C.MAX_SPEED_KMH).sum())
        keep = (v >= C.MIN_SPEED_KMH) & (v <= C.MAX_SPEED_KMH)
        i, d, dts, v = i[keep], d[keep], dts[keep], v[keep]
        if len(i) == 0:
            continue
        agg["counts"][3] += len(i)
        mid_t = ts[i] + (dts / 2.0).astype("timedelta64[s]")
        sec = (mid_t - _DAY0).astype(float)
        day = np.floor(sec / 86400.0).astype(np.int64)
        hour = np.floor((sec % 86400.0) / 3600.0).astype(np.int64)
        good = (day >= 0) & (day < C.N_DAYS)
        i, d, dts, v, day, hour = i[good], d[good], dts[good], v[good], day[good], hour[good]
        mlat = 0.5 * (lat[i] + lat[i + 1])
        mlon = 0.5 * (lon[i] + lon[i + 1])
        rm, cm = to_cell(mlat, mlon)
        for rr, cc in ((r[i], c[i]), (rm, cm), (r[i + 1], c[i + 1])):
            np.add.at(agg["dist"], (day, hour, rr, cc), d / 3.0)
            np.add.at(agg["time"], (day, hour, rr, cc), dts / 3.0)
            np.add.at(agg["nseg"], (day, hour, rr, cc), 1.0 / 3.0)
        hb = np.clip(np.digitize(v, SPEED_BINS) - 1, 0, len(SPEED_BINS) - 2)
        np.add.at(agg["speed_hist"], (day, hour, hb), d)
    return agg


def merge_aggregates(parts):
    out = empty_aggregate()
    for p in parts:
        for k in out:
            out[k] += p[k]
    return out
