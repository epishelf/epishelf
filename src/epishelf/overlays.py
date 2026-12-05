"""Explicit immutable annotation joins; never infer source identity from length."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING

from .core import DataError, Episode, Reader, RecordStream, index_of

if TYPE_CHECKING:
    from ._typing import Episodes


@dataclass(frozen=True)
class OverlayJoin:
    base_episode: int
    overlay_episode: int
    base_id: str
    overlay_id: str
    anchor: str
    evidence: str


class OverlayReader(Reader):
    def __init__(
        self,
        base: Episodes,
        overlay: Episodes,
        joins: Iterable[OverlayJoin],
        *,
        streams: Iterable[str],
        revision: str,
    ) -> None:
        self.base, self.overlay = base, overlay
        self.joins, self.streams, self.revision = tuple(joins), tuple(streams), revision
        if not self.streams or len(set(self.streams)) != len(self.streams) or not revision:
            raise DataError("Overlay joins require explicit unique streams and an immutable revision")
        if len({j.base_id for j in self.joins}) != len(self.joins):
            raise DataError("Join selection repeats a base recording")
        for i in range(len(self.joins)):
            self[i]

    def __len__(self) -> int:
        return len(self.joins)

    def __getitem__(self, index: int) -> Episode:
        join = self.joins[index_of(index, len(self))]
        if not join.evidence:
            raise DataError("An overlay join requires mapping evidence, not filename guessing")
        base, overlay = self.base[join.base_episode], self.overlay[join.overlay_episode]
        if base.id != join.base_id or overlay.id != join.overlay_id:
            raise DataError("Overlay source identity changed")
        if set(self.streams) & base.streams.keys():
            raise DataError("Overlay cannot overwrite existing streams")
        anchor = base[join.anchor]
        selected = {}
        for key in self.streams:
            stream = overlay[key]
            if not isinstance(stream, RecordStream):
                raise DataError("Overlay join accepts scoped records, not replacement media")
            if stream.spec.clock != anchor.spec.clock or stream.index_kind != "ordinal":
                raise DataError("Overlay join requires an established shared ordinal clock")
            if any(r.start < 0 or r.stop > len(anchor) for r in stream.records):
                raise DataError("Overlay records exceed the declared base recording")
            selected[key] = stream
        return Episode(
            base.id,
            {**base.streams, **selected},
            {
                **base.metadata,
                "overlay": {
                    "revision": self.revision,
                    "episode_id": overlay.id,
                    "mapping_evidence": join.evidence,
                    "selected_streams": self.streams,
                    "source_metadata": overlay.metadata,
                },
            },
        )
