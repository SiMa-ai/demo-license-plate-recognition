"""Turns many noisy per-frame plate reads into one unambiguous plate per tracked vehicle.

Per vehicle track, every accepted read is kept (a sliding window). The plate shown is a consensus:

1. **Length vote.** Reads are grouped by length; the length with the most read weight wins. A read's
   weight is its mean character probability, times `format_weight` if it fits the expected plate format
   (so a partial read, or one with a stray character from the crop edge, cannot outvote whole plates).
2. **Character vote.** For reads of that length, each position is a vote over characters weighted by
   the recognizer's probability for that character, so a confident 'O' outweighs two shaky '0's.
3. **Lock rule.** A plate is shown only when at least `min_reads` reads have that length (twice that if
   they are not whole plates of the expected format), they carry at
   least `min_agreement` of all read weight, and every position wins by at least `min_char_margin`.
   Until then the vehicle is shown as "reading", never with a guess.
4. **Stability.** A locked plate stays until a different consensus passes the same rule with more
   support, so one bad frame cannot change it. If later reads split a position close to evenly (margin
   under half of `min_char_margin`), the plate is ambiguous after all and goes back to "reading".
5. **One plate, one vehicle.** `PlateRegistry` stops two vehicles visible at the same time from
   showing the same plate: the one with more support keeps it, the other goes back to "reading".
6. **No fragments.** A consensus that is a known plate missing a character or two at its ends (a partial
   read, look-alikes counted as equal) is shown as that full plate, never as a plate of its own.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field



@dataclass(frozen=True)
class CharRead:
    """One recognised character and the recognizer's probability for it."""

    char: str
    prob: float


@dataclass(frozen=True)
class VoteConfig:
    min_reads: int = 3              # agreeing reads needed before a plate is shown
    min_agreement: float = 0.6      # share of all read weight behind the winning length
    min_char_margin: float = 0.34   # per position: (best - second) / total character weight; 2:1 is not enough
    min_read_conf: float = 0.6      # a read counts only if its mean character probability is this high
    min_length: int = 5             # plausible plate length, characters; shorter is usually half a plate
    max_length: int = 10
    window: int = 40                # most recent reads kept per vehicle
    format_weight: float = 3.0      # vote weight of a read that fits the expected plate format

    def validate(self) -> None:
        if self.min_reads < 1:
            raise ValueError("plates.min_reads must be >= 1")
        for name in ("min_agreement", "min_char_margin", "min_read_conf"):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"plates.{name} must be in [0, 1]")
        if not 1 <= self.min_length <= self.max_length:
            raise ValueError("plates.min_length must be >= 1 and <= plates.max_length")
        if not self.format_weight >= 1.0:
            raise ValueError("plates.format_weight must be >= 1")
        if self.window < self.min_reads:
            raise ValueError("plates.window must be >= plates.min_reads")


@dataclass(frozen=True)
class Consensus:
    text: str
    support: float          # total weight of the reads behind this text's length
    reads: int              # number of those reads
    agreement: float        # support / all read weight
    min_margin: float       # weakest per-position winning margin
    fits: bool = True       # most of those reads are whole plates of the expected format

    def passes(self, cfg: VoteConfig) -> bool:
        # A reading that is not a whole plate of the expected format (a foreign plate, or a fragment)
        # needs twice the reads, so a fragment cannot be shown before whole reads outvote it.
        needed = cfg.min_reads if self.fits else 2 * cfg.min_reads
        return (self.reads >= needed and self.agreement >= cfg.min_agreement
                and self.min_margin >= cfg.min_char_margin
                and cfg.min_length <= len(self.text) <= cfg.max_length)


@dataclass
class TrackPlate:
    """Plate evidence for one vehicle track."""

    cfg: VoteConfig
    reads: deque = field(default_factory=deque)
    locked: Consensus | None = None
    rejected: int = 0

    def add(self, chars: list[CharRead], fits_format: bool = True) -> bool:
        """Add one read (plate characters only). Returns False if the read was too weak to count."""
        if not (self.cfg.min_length <= len(chars) <= self.cfg.max_length):
            self.rejected += 1
            return False
        weight = sum(c.prob for c in chars) / len(chars)
        if weight < self.cfg.min_read_conf:
            self.rejected += 1
            return False
        if fits_format:
            weight *= self.cfg.format_weight
        self.reads.append((tuple(chars), weight, fits_format))
        while len(self.reads) > self.cfg.window:
            self.reads.popleft()
        current = self.consensus()
        if current is not None and current.passes(self.cfg):
            if self.locked is None or current.text == self.locked.text or current.support > self.locked.support:
                self.locked = current
        elif (self.locked is not None and current is not None and len(current.text) == len(self.locked.text)
              and current.min_margin < self.cfg.min_char_margin / 2):
            # The reads now split close to evenly at some position: the plate is ambiguous after all.
            self.locked = None
        return True

    def consensus(self) -> Consensus | None:
        if not self.reads:
            return None
        by_length: dict[int, list] = {}
        fitting: dict[int, int] = {}
        for chars, weight, fits in self.reads:
            by_length.setdefault(len(chars), []).append((chars, weight))
            fitting[len(chars)] = fitting.get(len(chars), 0) + int(fits)
        total = sum(w for _c, w, _f in self.reads)
        votes = {n: _vote(group) for n, group in by_length.items()}
        weight = {n: sum(w for _c, w in group) for n, group in by_length.items()}
        length = max(weight, key=lambda n: (weight[n], n))
        text, margin = votes[length]
        group = len(by_length[length])
        return Consensus(text, weight[length], group, weight[length] / total, margin, 2 * fitting[length] > group)


def _vote(group: list) -> tuple[str, float]:
    """Per-position character vote over same-length reads, weighted by read weight x character
    probability. Returns the text and the weakest position's winning margin."""
    text, margins = [], []
    for pos in range(len(group[0][0])):
        votes: dict[str, float] = {}
        for chars, w in group:
            c = chars[pos]
            votes[c.char] = votes.get(c.char, 0.0) + w * c.prob
        ranked = sorted(votes.items(), key=lambda kv: (-kv[1], kv[0]))
        pos_total = sum(votes.values())
        second = ranked[1][1] if len(ranked) > 1 else 0.0
        text.append(ranked[0][0])
        margins.append((ranked[0][1] - second) / pos_total if pos_total > 0 else 0.0)
    return "".join(text), min(margins)


_FOLD = str.maketrans({"I": "1", "L": "1", "O": "0", "D": "0", "Q": "0", "Z": "2", "S": "5", "B": "8", "G": "6"})


def is_fragment(text: str, plate: str, max_missing: int = 2) -> bool:
    """True if `text` is `plate` with up to `max_missing` characters lost at its ends, counting look-alikes
    (1/I, 0/O, ...) as equal: JI7XNP is a fragment of LJ17XNP. Partial reads of a plate seen at an angle or
    half hidden look like this."""
    return (len(plate) - max_missing <= len(text) < len(plate)
            and text.translate(_FOLD) in plate.translate(_FOLD))


class PlateRegistry:
    """Plate evidence for all tracks, plus the one-plate-one-vehicle rule."""

    def __init__(self, cfg: VoteConfig) -> None:
        cfg.validate()
        self.cfg = cfg
        self.tracks: dict[int, TrackPlate] = {}
        self.first_seen: dict[str, int] = {}   # plate text -> frame index it was first shown

    def add_read(self, track_id: int, chars: list[CharRead], fits_format: bool = True) -> bool:
        return self.tracks.setdefault(track_id, TrackPlate(self.cfg)).add(chars, fits_format)

    def forget(self, active_ids: set[int]) -> None:
        """Drop evidence of tracks that ended."""
        for tid in [t for t in self.tracks if t not in active_ids]:
            del self.tracks[tid]

    def drop(self, track_id: int) -> None:
        """Forget one track's evidence: its box jumped, so it may now be following another vehicle."""
        self.tracks.pop(track_id, None)

    def shown(self, active_ids: set[int], frame_index: int) -> dict[int, str | None]:
        """Plate to show per active track: text, or None while it is still being read.

        If two active tracks have locked the same text, only the one with more support shows it.
        """
        locked = {tid: self.tracks[tid].locked for tid in sorted(active_ids)
                  if tid in self.tracks and self.tracks[tid].locked is not None}
        known = set(self.first_seen) | {c.text for c in locked.values()}
        owner: dict[str, int] = {}
        for tid, consensus in locked.items():
            evidence = self.tracks[tid]
            # A partial read of a plate already known is that plate, not a new one.
            text = max((k for k in known if is_fragment(consensus.text, k)), key=len, default=consensus.text)
            rival = owner.get(text)
            if rival is None or evidence.locked.support > self.tracks[rival].locked.support:
                owner[text] = tid
        out: dict[int, str | None] = {tid: None for tid in active_ids}
        for text, tid in owner.items():
            out[tid] = text
            self.first_seen.setdefault(text, frame_index)
        return out

    def reads_for(self, track_id: int) -> int:
        evidence = self.tracks.get(track_id)
        return len(evidence.reads) if evidence else 0
