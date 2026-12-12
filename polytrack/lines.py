"""Assign simultaneous notes to relatively stable registers without singer embeddings."""

from itertools import combinations

import numpy as np


def order_lines(paths, n_frames, dt):
    """Infer pitch centres, then minimize range and jump costs across change points."""
    if len(paths) < 2:
        return paths
    pitches = np.zeros((n_frames, len(paths)), dtype=int)
    velocity = np.zeros_like(pitches)
    retrigger = np.zeros_like(pitches)
    for j, events in enumerate(paths):
        for p, a, b, v in events:
            left, right = round(a / dt), round(b / dt)
            pitches[left:right, j] = p
            velocity[left:right, j] = v
            retrigger[left, j] = 1
    # Very short overlaps cannot reliably identify an extra recurring line.
    counts = (pitches > 0).sum(1)
    lines = 1
    for i in range(2, len(paths) + 1):
        if (counts >= i).sum() * dt >= min(0.9, n_frames * dt * 0.045):
            lines = i
    if lines == 1:
        return paths[:1]
    count = np.minimum(counts, lines)
    ordered = np.sort(pitches[:, :lines], axis=1)[:, ::-1]
    centers = np.median(ordered[counts >= lines], axis=0)
    cut = np.r_[
        0,
        1
        + np.where(np.any(pitches[:-1] != pitches[1:], axis=1) | np.any(retrigger[1:] > 0, axis=1))[
            0
        ],
        n_frames,
    ]
    layouts = []
    for k in range(lines + 1):
        combos = list(combinations(range(lines), k))
        slots = np.zeros((len(combos), lines), int)
        for i, u in enumerate(combos):
            slots[i, list(u)] = np.arange(k) + 1
        layouts.append(slots)
    cost = np.zeros(1)
    prev = np.zeros((1, lines), int)
    history = []
    for a, b in zip(cut, cut[1:]):
        cols = np.argsort(-pitches[a, :lines])
        ix = layouts[count[a]]
        current = np.r_[0, pitches[a, cols]][ix]
        dist = abs(current[None] - prev[:, None])
        switch = np.where(
            dist == 0,
            0,
            np.where(
                (prev[:, None] == 0) | (current[None] == 0),
                0.85,
                0.22 + 0.145 * np.minimum(dist, 20),
            ),
        )
        candidates = cost[:, None] + switch.sum(-1)
        register = (((current - centers) / 4.5) ** 2 * (current > 0)).sum(1)
        cost = candidates.min(0) + register * min((b - a) * dt, 0.35) * 8
        history.append((current, candidates.argmin(0)))
        prev = current
    output = np.zeros((n_frames, lines), int)
    state = cost.argmin()
    for (a, b), (current, link) in zip(zip(cut[-2::-1], cut[:0:-1]), reversed(history)):
        output[a:b] = current[state]
        state = link[state]
    result = []
    for row in output.T:
        active = (pitches == row[:, None]) & (row[:, None] > 0)
        attack = np.any(active & (retrigger > 0), axis=1)
        edges = np.r_[0, 1 + np.where((row[1:] != row[:-1]) | attack[1:])[0], len(row)]
        events = []
        for a, b in zip(edges, edges[1:]):
            if not row[a] or b - a < 3:
                continue
            v = velocity[a, active[a]].max()
            events.append((int(row[a]), float(a * dt), float(b * dt), int(v)))
        if events:
            result.append(events)
    return result
