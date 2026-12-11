"""Multi-zone directional object counter with cooldown and ID aging."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List

from conveyor_vision.config import CounterConfig
from conveyor_vision.logging_utils import get_logger
from conveyor_vision.types import CountEvent, SpeedEstimate, Track

logger = get_logger(__name__)


@dataclass
class _TrackZoneMemory:
    """Tracks a single object's progression through entry, trigger, and exit zones."""

    seen_pre_trigger: bool = False
    first_x_m: float = 0.0
    prev_x_m: float = 0.0
    last_counted_frame: int = -10_000


class MultiZoneCounter:
    """Counts confirmed tracked parcels crossing a directional multi-zone gate.

    Uses calibrated belt-plane X coordinates rather than raw pixels so perspective
    distortion does not skew trigger placement. Tracks must first appear in the
    upstream entry/pre-trigger region and move forward across the trigger line
    (or into the exit zone) to increment the cumulative count exactly once.
    """

    def __init__(self, config: CounterConfig) -> None:
        """Initialize multi-zone counter state and aged counted-ID cache.

        Configures entry/trigger/exit metric bounds and initializes bounded
        per-track state tracking so memory remains constant on continuous runs.

        Args:
            config: CounterConfig specifying metric zone bounds and cooldowns.
        """
        logger.debug("Entering MultiZoneCounter.__init__: trigger_x=%.2f", config.trigger_x_m)
        self.config = config
        self.cumulative_count: int = 0
        self._counted_ids: OrderedDict[int, int] = OrderedDict()
        self._zone_memory: Dict[int, _TrackZoneMemory] = {}
        self.events: List[CountEvent] = []
        logger.debug("Exiting MultiZoneCounter.__init__: ready")

    def update(
        self,
        tracks: List[Track],
        object_speeds: Dict[int, SpeedEstimate],
        frame_idx: int,
        timestamp_s: float,
    ) -> List[CountEvent]:
        """Evaluate active confirmed tracks against the directional counting zones.

        Checks each active track with recent updates for forward progression
        from the pre-trigger/entry zone past ``trigger_x_m`` into the trigger or
        exit zone, enforcing track-ID deduplication and cooldown.

        Args:
            tracks: Active ``Track`` instances on the current frame.
            object_speeds: Per-track ``SpeedEstimate`` dictionary for speed logging.
            frame_idx: Current zero-based frame index.
            timestamp_s: Current frame timestamp in seconds.

        Returns:
            List of new ``CountEvent`` objects emitted on this frame.
        """
        logger.debug("Entering MultiZoneCounter.update: frame=%d tracks=%d", frame_idx, len(tracks))
        new_events: List[CountEvent] = []
        live_tracks = [t for t in tracks if t.history and t.time_since_update == 0]

        for track in tracks:
            if not track.history or track.time_since_update > 0:
                continue

            latest_pt = track.history[-1]
            curr_x, curr_y = latest_pt.world_xy_m
            tid = track.track_id

            mem = self._zone_memory.get(tid)
            if mem is None:
                mem = _TrackZoneMemory(
                    seen_pre_trigger=(curr_x <= self.config.trigger_x_m),
                    first_x_m=curr_x,
                    prev_x_m=curr_x,
                )
                self._zone_memory[tid] = mem
                continue

            if curr_x <= self.config.trigger_x_m:
                mem.seen_pre_trigger = True

            # Require confirmation, forward progression, and absence from counted cache
            if (
                track.is_confirmed
                and tid not in self._counted_ids
                and (frame_idx - mem.last_counted_frame) >= self.config.cooldown_frames
            ):
                # An ID first seen right at the line is usually a re-born track of an
                # object that was already followed upstream; don't count it again.
                approached = mem.first_x_m <= self.config.trigger_x_m - self.config.min_approach_m
                crossed_trigger = mem.prev_x_m < self.config.trigger_x_m <= curr_x
                in_exit_after_entry = (
                    mem.seen_pre_trigger
                    and self.config.exit_x_min_m <= curr_x <= self.config.exit_x_max_m
                )
                moved_forward = (curr_x - mem.first_x_m) > 0.04 and (curr_x - mem.prev_x_m) >= -0.02

                if (
                    (crossed_trigger or in_exit_after_entry)
                    and moved_forward
                    and approached
                    and not self._is_fragment(track, live_tracks)
                ):
                    self.cumulative_count += 1
                    mem.last_counted_frame = frame_idx
                    self._counted_ids[tid] = frame_idx
                    if len(self._counted_ids) > self.config.max_counted_ids:
                        self._counted_ids.popitem(last=False)

                    speed_est = object_speeds.get(tid)
                    speed_val = speed_est.speed_mps if speed_est is not None else 0.0
                    event = CountEvent(
                        track_id=tid,
                        frame_idx=frame_idx,
                        timestamp_s=timestamp_s,
                        cumulative_count=self.cumulative_count,
                        speed_mps=speed_val,
                        world_xy_m=(curr_x, curr_y),
                    )
                    new_events.append(event)
                    self.events.append(event)

            mem.prev_x_m = curr_x

        # Periodically prune stale track zone memory for tracks no longer active
        active_ids = {t.track_id for t in tracks}
        stale_ids = [tid for tid in self._zone_memory if tid not in active_ids]
        for tid in stale_ids:
            del self._zone_memory[tid]

        logger.debug(
            "Exiting MultiZoneCounter.update: new_events=%d total=%d",
            len(new_events),
            self.cumulative_count,
        )
        return new_events

    def _is_fragment(self, track: Track, live_tracks: List[Track]) -> bool:
        """Return True when ``track``'s box lies mostly inside a larger live track's box.

        The classical detector sometimes splits one parcel into a large box and a
        small piece, and both get track IDs. Counting only the larger one avoids a
        double count, while genuinely touching parcels (whose boxes overlap only at
        the seam) are unaffected.

        Args:
            track: Candidate track about to be counted.
            live_tracks: Tracks updated on the current frame.

        Returns:
            True if the candidate should be treated as a fragment and skipped.
        """
        x1, y1, x2, y2 = track.bbox
        area = max(1.0, (x2 - x1) * (y2 - y1))
        for other in live_tracks:
            if other.track_id == track.track_id:
                continue
            ox1, oy1, ox2, oy2 = other.bbox
            if (ox2 - ox1) * (oy2 - oy1) <= area:
                continue
            iw = max(0.0, min(x2, ox2) - max(x1, ox1))
            ih = max(0.0, min(y2, oy2) - max(y1, oy1))
            if (iw * ih) / area >= self.config.max_containment_ratio:
                return True
        return False
