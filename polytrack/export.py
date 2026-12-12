"""Shared timing contract for note lists, SMF tracks and alignment."""

import csv
from pathlib import Path

import mido

PPQ = 960
# English identifiers are portable in legacy MIDI readers.
SPECS = {
    "piano_high": ("Piano High", "钢琴高声部", 0),
    "piano_low": ("Piano Low", "钢琴低声部", 0),
    "guitar": ("Guitar", "吉他", 25),
    "other": ("Other", "其他伴奏", 4),
    "bass": ("Bass", "贝斯", 38),
    "kick": ("Kick", "底鼓", 0),
    "snare": ("Snare", "军鼓", 0),
    "hats": ("Hi-hat", "踩镲", 0),
    "cymbals": ("Cymbals", "镲片", 0),
}
DRUMS = {"kick", "snare", "hats", "cymbals"}


def clean(events, duration):
    """Coalesce simultaneous duplicates and close an active key before a reattack."""
    by_note = {}
    for p, a, b, v in events:
        a = max(0.0, float(a))
        b = min(duration, float(b))
        p = int(p)
        v = int(v)
        if b - a < 0.005 or not 0 <= p <= 127 or not 1 <= v <= 127:
            continue
        same = by_note.setdefault(p, [])
        same.append((a, b, v))
    notes = []
    for p, seq in by_note.items():
        merged = []
        for a, b, v in sorted(seq):
            if merged and a - merged[-1][0] < 0.005:
                aa, bb, vv = merged.pop()
                merged.append((aa, max(bb, b), max(v, vv)))
            else:
                merged.append((a, b, v))
        for i, (a, b, v) in enumerate(merged):
            if i + 1 < len(merged):
                b = min(b, merged[i + 1][0])
            notes.append((p, a, b, v))
    return sorted(notes, key=lambda n: (n[1], n[0]))


def make_tracks(voices, parts, duration):
    tracks = []
    channels = iter(i for i in range(16) if i != 9)

    def add(key, name, label, prg, notes):
        seq = clean(notes, duration)
        if seq:
            tracks.append(
                dict(
                    id=key,
                    name=name,
                    label=label,
                    program=prg,
                    ch=9 if key in DRUMS else next(channels),
                    notes=seq,
                    audio=None,
                )
            )

    for i, notes in enumerate(voices):
        if i == 0:
            add("voice_1", "Vocal 1", "人声 1 · 旋律", 73, notes)
        else:
            add(f"voice_{i + 1}", f"Vocal {i + 1}", f"人声 {i + 1} · 和声", 52, notes)
    for key, spec in SPECS.items():
        add(key, *spec, parts.get(key, []))
    return tracks


def write_midis(folder, tracks, bpm, duration, pad):
    """Write a conductor + parts, plus Type 0 per instrument. Verify the round trip."""
    tempo = mido.bpm2tempo(bpm)

    def tick(t):
        return round(mido.second2tick(t + pad, PPQ, tempo))

    end = tick(duration)
    meta = mido.MetaMessage
    msg = mido.Message
    headers = [
        (0, -3, meta("set_tempo", tempo=tempo)),
        (0, -2, meta("time_signature", numerator=4, denominator=4)),
    ]

    def render(name, ev):
        tr = mido.MidiTrack([meta("track_name", name=name)])
        last = 0
        for t, _, m in sorted(ev, key=lambda x: x[:2]):
            tr.append(m.copy(time=t - last))
            last = t
        tr.append(meta("end_of_track", time=end - last))
        return tr

    folder = Path(folder)
    singles = folder / "parts"
    singles.mkdir(exist_ok=True, parents=True)
    song = mido.MidiFile(type=1, ticks_per_beat=PPQ)
    song.tracks.append(
        render("Tempo", headers + [(tick(0), 0, meta("marker", text="Source start"))])
    )
    with (folder / "notes.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            ["track", "midi_note", "start_sec", "end_sec", "velocity", "start_tick", "end_tick"]
        )
        for tr in tracks:
            ch = tr["ch"]
            ev = []
            if ch != 9:
                ev.append((0, -1, msg("program_change", channel=ch, program=tr["program"])))
            for p, a, b, v in tr["notes"]:
                begin, finish = tick(a), tick(b)
                assert finish > begin
                ev.append((begin, 1, msg("note_on", channel=ch, note=p, velocity=v)))
                ev.append((finish, 0, msg("note_off", channel=ch, note=p, velocity=0)))
                w.writerow([tr["id"], p, round(a, 6), round(b, 6), v, begin, finish])
            song.tracks.append(render(tr["name"], ev))
            solo = mido.MidiFile(type=0, ticks_per_beat=PPQ)
            solo.tracks.append(render(tr["name"], headers + ev))
            solo.save(str(singles / (tr["id"] + ".mid")))
    target = folder / "arrangement.mid"
    song.save(str(target))
    reread = mido.MidiFile(target)
    if len(reread.tracks) != 1 + len(tracks) or abs(reread.length - duration - pad) > 0.002:
        raise ValueError("Unexpected MIDI track count or duration")
    for row, track in zip(tracks, reread.tracks[1:]):
        q = 0
        playing = {}
        events = []
        for e in track:
            q += e.time
            if e.type == "note_on":
                if e.note in playing:
                    raise ValueError("Overlapping identical keys")
                playing[e.note] = (q, e.velocity)
            elif e.type == "note_off":
                a, v = playing.pop(e.note)
                events.append((e.note, a, q, v))
        if playing or sorted(events) != sorted(
            (p, tick(a), tick(b), v) for p, a, b, v in row["notes"]
        ):
            raise ValueError("MIDI round-trip failed: " + row["name"])
