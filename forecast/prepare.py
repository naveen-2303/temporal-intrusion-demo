"""Build causal features at the close of each five-minute window."""

import numpy as np
import pandas as pd

STEP = pd.Timedelta(minutes=5)
TRAFFIC = ["flow_count", "unique_sources", "unique_destinations", "protocol_diversity"]
GRAPH = [
    "graph_" + n
    for n in [
        "edge_count",
        "node_count",
        "source_node_count",
        "destination_node_count",
        "total_flow_weight",
        "mean_edge_flow_count",
        "max_edge_flow_count",
        "high_out_degree_nodes",
        "high_in_degree_nodes",
        "reciprocal_edge_fraction",
        "mean_out_degree",
        "max_out_degree",
        "mean_in_degree",
        "max_in_degree",
    ]
]
CHANGE = [GRAPH[i] for i in (0, 1, 4, 5, 6, 9, 10, 11, 12, 13)]
TEMPORAL = [p + k for k in CHANGE for p in ("delta_", "relative_delta_")]
GROUPS = {
    "traffic": TRAFFIC,
    "graph": TRAFFIC + GRAPH,
    "temporal": TRAFFIC + TEMPORAL,
    "combined": TRAFFIC + GRAPH + TEMPORAL,
}
KEY = "window_start"
TARGET = "target_next_window"


def synthetic(seed):
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range("2024-01-01", periods=5):
        active = False
        for i in range(32):
            if rng.random() < 0.28:
                active = not active
            size = int(rng.integers(5, 18)) + int(active) * 6
            for j in range(size):
                attack = active and j == 0
                attempted = not attack and j == 1 and i % 7 == 0
                rows.append(
                    [
                        day + STEP * i + pd.Timedelta(seconds=j),
                        f"s{rng.integers(4)}",
                        f"d{rng.integers(14)}",
                        str(rng.integers(2)),
                        "ATTACK" if attack else "BENIGN",
                        "ATTEMPT" if attempted else ("ATTACK" if attack else "BENIGN"),
                    ]
                )
    return pd.DataFrame(
        rows,
        columns=[
            "Timestamp",
            "Src IP",
            "Dst IP",
            "Protocol",
            "Label",
            "Original Label",
        ],
    )


def snapshot(g):
    edges = g.groupby(["Src IP", "Dst IP"]).size()
    outgoing = edges.groupby(level=0).size()
    incoming = edges.groupby(level=1).size()
    pairs = {(a, b) for a, b in edges.index if a != b}
    graph = [
        len(edges),
        len(set(outgoing.index) | set(incoming.index)),
        len(outgoing),
        len(incoming),
        edges.sum(),
        edges.mean(),
        edges.max(),
        (outgoing >= 10).sum(),
        (incoming >= 10).sum(),
        sum((b, a) in pairs for a, b in pairs) / max(1, len(pairs)),
        outgoing.mean(),
        outgoing.max(),
        incoming.mean(),
        incoming.max(),
    ]
    traffic = [len(g), len(outgoing), len(incoming), g.Protocol.nunique()]
    return dict(zip(TRAFFIC + GRAPH, traffic + graph))


def changes(frame):
    prev = frame[CHANGE].shift()
    valid = frame[KEY].diff().eq(STEP) & frame[KEY].dt.date.eq(
        frame[KEY].shift().dt.date
    )
    result = {}
    for k in CHANGE:
        d = (frame[k] - prev[k]).where(valid, 0)
        result["delta_" + k] = d
        result["relative_delta_" + k] = d.div(prev[k].replace(0, np.nan)).fillna(0)
    return pd.DataFrame(result, index=frame.index)


def prepare(raw, policy):
    if policy not in ("A", "B"):
        raise ValueError("Unknown policy")
    label = {"A": "Label", "B": "Original Label"}[policy]
    cols = ["Timestamp", "Src IP", "Dst IP", "Protocol", label]
    f = raw[cols].copy()
    if f.empty or f.isna().any().any():
        raise ValueError("Incomplete flow")
    for k in cols[1:]:
        f[k] = f[k].astype(str).str.strip()
        if f[k].eq("").any():
            raise ValueError("Empty field")
    f[KEY] = pd.to_datetime(f.Timestamp, errors="raise", format="ISO8601").dt.floor(
        "5min"
    )
    if f[KEY].isna().any():
        raise ValueError("Missing timestamp")
    records = []
    for t, g in f.groupby(KEY, sort=True):
        records.append(
            {
                KEY: t,
                **snapshot(g),
                "positive": int(g[label].str.upper().ne("BENIGN").any()),
            }
        )
    w = pd.DataFrame(records)
    w = pd.concat([w, changes(w)], axis=1)
    w["next_window_start"] = w[KEY].shift(-1)
    w[TARGET] = w.positive.shift(-1)
    ok = (w.next_window_start - w[KEY]).eq(STEP) & w[KEY].dt.date.eq(
        w.next_window_start.dt.date
    )
    return w.loc[ok].drop(columns="positive").reset_index(drop=True)


def validate(w):
    w = w.copy()
    for col in (KEY, "next_window_start"):
        w[col] = pd.to_datetime(w[col], errors="raise")
    w = w.sort_values(KEY).reset_index(drop=True)
    if (
        w.empty
        or w[KEY].duplicated().any()
        or not w[KEY].eq(w[KEY].dt.floor("5min")).all()
    ):
        raise ValueError("Invalid or duplicate window")
    if not (
        (w.next_window_start - w[KEY]).eq(STEP)
        & w[KEY].dt.date.eq(w.next_window_start.dt.date)
    ).all():
        raise ValueError("Target crosses gap or midnight")
    if not w[TARGET].isin([0, 1]).all():
        raise ValueError("Nonbinary target")
    if not np.isfinite(w[GROUPS["combined"]].to_numpy(float)).all():
        raise ValueError("Invalid feature")
    return w


def split(w, cfg):
    dates = w[KEY].dt.normalize()
    a, b, c = [
        pd.Timestamp(cfg[k]) for k in ("train_end", "validation_end", "test_end")
    ]
    if not a < b < c or (dates > c).any():
        raise ValueError("Invalid cutoffs or unexpected later data")
    groups = [w[dates <= a], w[(dates > a) & (dates <= b)], w[dates > b]]
    if any(g.empty for g in groups):
        raise ValueError("Empty split")
    if any(g[TARGET].nunique() != 2 for g in groups[:2]):
        raise ValueError("Need both classes in fit and selection")
    return groups
