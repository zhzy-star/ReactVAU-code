"""Within-run Slow transitions and query-time event metrics for CPU replay."""

import math

import numpy as np


def _rate(n, total):
    return n / total if total else None


def lag_rows(videos, lags, slow_threshold):
    """Count all overlapping pairs k queries apart, without crossing trigger gaps.

    A flip means different endpoint decisions. Multiple intervening transitions
    can cancel, so this is not a time-to-first-flip estimator.
    """
    if not 0 <= slow_threshold <= 1:
        raise ValueError("slow_threshold must be in [0, 1]")
    counts = {}
    for lag in lags:
        if not isinstance(lag, (int, np.integer)) or lag < 1:
            raise ValueError("lags must be positive integers")
        counts[int(lag)] = np.zeros(4, dtype=np.int64)
    for v in videos:
        mask = np.asarray(v.triggered, dtype=bool)
        gaps = np.cumsum(~mask)
        positive = np.asarray(v.slow) >= slow_threshold
        for k, transitions in counts.items():
            # Equal gap counts exclude any non-trigger in (i, i+k].
            valid = mask[:-k] & (gaps[:-k] == gaps[k:])
            codes = 2 * positive[:-k][valid] + positive[k:][valid]
            transitions += np.bincount(codes, minlength=4)

    rows = []
    for k, transitions in counts.items():
        nn, np_, pn, pp = transitions.tolist()
        negative, positive = nn + np_, pn + pp
        pairs, flips = negative + positive, np_ + pn
        rows.append(dict(lag=k, pairs=pairs, flips=flips, flip_rate=_rate(flips, pairs),
                         negative_pairs=negative, positive_pairs=positive,
                         neg_to_pos=np_, pos_to_neg=pn,
                         neg_to_pos_rate=_rate(np_, negative), pos_to_neg_rate=_rate(pn, positive)))
    return rows


def _merge_overlaps(events):
    """Count overlapping annotations once, retaining adjacent distinct events."""
    merged = []
    for start, end in sorted(events, key=lambda event: event[0]):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(end, merged[-1][1])
        else:
            merged.append([start, end])
    return merged


class EventMetrics:
    """Accumulate one policy across independent videos, using online scores.

    Each decision becomes available at the group's last sampled frame. Hits
    require an above-threshold decision during the inclusive GT interval.
    Events with no decision time count as misses. Delays are conditional on
    detection, measured on the video timeline excluding computation time.
    """

    def __init__(self, alarm_threshold, short_seconds):
        if not 0 <= alarm_threshold <= 1:
            raise ValueError("alarm_threshold must be in [0, 1]")
        if not math.isfinite(short_seconds) or short_seconds <= 0:
            raise ValueError("short_seconds must be positive and finite")
        self.alarm_threshold = alarm_threshold
        self.short_seconds = short_seconds
        self.events_without_query = self.short_events = self.long_events = 0
        self.short_hits = self.long_hits = 0
        self.delays = []
        self.negative_queries = self.false_alarms = 0
        self.new_fn = self.new_fp = self.skip_new_fn = self.skip_new_fp = 0
        self.max_wrong_reuse = 0

    def update(self, video, online, baseline_online, called, reused):
        frames = np.asarray(video.query_frames)
        scores, full = np.asarray(online), np.asarray(baseline_online)
        called, reused = np.asarray(called, dtype=bool), np.asarray(reused, dtype=bool)
        gt = np.asarray(video.gt, dtype=bool)
        triggered = np.asarray(video.triggered, dtype=bool)
        if frames.ndim != 1 or any(a.shape != frames.shape for a in
                                   (gt, scores, full, called, reused, triggered)):
            raise ValueError("expected one value per query")
        if np.any((called & reused) | ((called | reused) & ~triggered)):
            raise ValueError("call and reuse must be disjoint subsets of the original triggers")

        alarm = scores >= self.alarm_threshold
        baseline = full >= self.alarm_threshold
        self.negative_queries += int((~gt).sum())
        self.false_alarms += int((alarm & ~gt).sum())
        # A skipped call can also change later decisions via causal smoothing.
        new_fn = gt & baseline & ~alarm
        new_fp = ~gt & ~baseline & alarm
        skipped = triggered & ~called
        self.new_fn += int(new_fn.sum())
        self.new_fp += int(new_fp.sum())
        self.skip_new_fn += int((skipped & new_fn).sum())
        self.skip_new_fp += int((skipped & new_fp).sum())
        wrong = reused & (alarm != gt)
        edges = np.flatnonzero(np.diff(wrong, prepend=False, append=False))
        longest = (edges[1::2] - edges[::2]).max(initial=0)
        self.max_wrong_reuse = max(self.max_wrong_reuse, int(longest))

        for start, end in _merge_overlaps(video.events):
            short = (end - start + 1) / video.fps <= self.short_seconds
            self.short_events += int(short)
            self.long_events += int(not short)
            lo, hi = np.searchsorted(frames, [start, end + 1])
            self.events_without_query += int(lo == hi)
            hits = np.flatnonzero(alarm[lo:hi])
            if hits.size:
                self.delays.append((int(frames[lo + hits[0]]) - start) / video.fps)
                self.short_hits += int(short)
                self.long_hits += int(not short)

    def summary(self):
        events = self.short_events + self.long_events
        return dict(
            events=events, detected_events=len(self.delays),
            event_recall=_rate(len(self.delays), events), events_without_query=self.events_without_query,
            short_events=self.short_events, short_recall=_rate(self.short_hits, self.short_events),
            long_events=self.long_events, long_recall=_rate(self.long_hits, self.long_events),
            mean_delay_s=float(np.mean(self.delays)) if self.delays else None,
            median_delay_s=float(np.median(self.delays)) if self.delays else None,
            negative_queries=self.negative_queries, false_alarms=self.false_alarms,
            false_alarm_rate=_rate(self.false_alarms, self.negative_queries),
            new_fn=self.new_fn, new_fp=self.new_fp,
            skip_new_fn=self.skip_new_fn, skip_new_fp=self.skip_new_fp,
            max_wrong_reuse=self.max_wrong_reuse,
        )
