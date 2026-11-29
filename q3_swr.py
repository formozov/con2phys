"""Q3 ripple-band candidate detection using the notebook's existing method."""
import numpy as np
import pandas as pd
from scipy.signal import butter, hilbert, savgol_filter, sosfiltfilt


EVENT_COLUMNS = [
    'start_sample', 'stop_sample', 'peak_sample', 'start_s', 'stop_s',
    'peak_s', 'duration_ms', 'peak_envelope', 'peak_sd',
]


def candidates_from_envelope(envelope, fs, lower_sd=2.0):
    """Find every strict lower-threshold excursion; stops are exclusive.

    Thresholds are multiples of the smoothed envelope's sample SD, with no
    mean subtraction, preserving Q3's original convention.
    """
    envelope = np.asarray(envelope, dtype=float)
    if envelope.ndim != 1 or envelope.size < 2 or not np.isfinite(envelope).all():
        raise ValueError('Provide a finite one-dimensional envelope of at least two samples.')
    if not np.isfinite(fs) or fs <= 0 or not np.isfinite(lower_sd) or lower_sd <= 0:
        raise ValueError('fs and lower_sd must be finite and positive.')
    sd = float(envelope.std(ddof=1))
    if sd == 0:
        return pd.DataFrame(columns=EVENT_COLUMNS), sd
    transitions = np.diff(np.r_[False, envelope > lower_sd * sd, False].astype(np.int8))
    starts = np.flatnonzero(transitions == 1)
    stops = np.flatnonzero(transitions == -1)
    peaks = np.array([start + np.argmax(envelope[start:stop])
                      for start, stop in zip(starts, stops)], dtype=int)
    return pd.DataFrame(dict(
        start_sample=starts, stop_sample=stops, peak_sample=peaks,
        start_s=starts / fs, stop_s=stops / fs, peak_s=peaks / fs,
        duration_ms=1000 * (stops - starts) / fs,
        peak_envelope=envelope[peaks], peak_sd=envelope[peaks] / sd,
    ), columns=EVENT_COLUMNS), sd


def qualify_candidates(candidates, fs, *, lower_sd=2.0, upper_sd=5.0, merge_gap_ms=15.0):
    """Return passing excursions and merged events for one trace and threshold.

    Peak equality does not pass. Gaps strictly below merge_gap_ms are merged.
    Never combine candidate tables from different recordings or channels.
    """
    if (not np.isfinite([fs, lower_sd, upper_sd, merge_gap_ms]).all()
            or fs <= 0 or not 0 < lower_sd < upper_sd or merge_gap_ms < 0):
        raise ValueError('Require fs > 0, 0 < lower_sd < upper_sd, and merge_gap_ms >= 0.')
    passing = candidates.loc[candidates.peak_sd > upper_sd].copy().reset_index(drop=True)
    merged = []
    for candidate in passing.to_dict('records'):
        if merged and (candidate['start_sample'] - merged[-1]['stop_sample']) / fs < merge_gap_ms / 1000:
            row = merged[-1]
            row['stop_sample'] = candidate['stop_sample']
            row['stop_s'] = candidate['stop_s']
            row['duration_ms'] = 1000 * (row['stop_sample'] - row['start_sample']) / fs
            row['n_candidates_merged'] += 1
            if candidate['peak_envelope'] > row['peak_envelope']:
                for key in ('peak_sample', 'peak_s', 'peak_envelope', 'peak_sd'):
                    row[key] = candidate[key]
        else:
            merged.append(dict(candidate, n_candidates_merged=1))
    return passing, pd.DataFrame(merged, columns=EVENT_COLUMNS + ['n_candidates_merged'])


def detect_swr(lfp, fs, *, band, sg_window_ms, lower_sd=2.0, upper_sd=5.0,
               merge_gap_ms=15.0):
    """Preserve Q3's filtering and smoothing; expose pre-merge candidates too.

    These are ripple-band candidates, without a sharp-wave, artifact, duration,
    or anatomical confirmation rule. No additional exclusion is applied.
    """
    x = np.asarray(lfp, dtype=float)
    if x.ndim != 1 or x.size < 2 or not np.isfinite(x).all():
        raise ValueError('Provide one finite, one-dimensional LFP channel.')
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError('fs must be finite and positive.')
    if len(band) != 2 or not 0 < band[0] < band[1] < fs / 2:
        raise ValueError('Require 0 < lower frequency < upper frequency < fs/2.')
    if (not np.isfinite([sg_window_ms, lower_sd, upper_sd, merge_gap_ms]).all()
            or sg_window_ms <= 0 or not 0 < lower_sd < upper_sd or merge_gap_ms < 0):
        raise ValueError('Invalid smoothing window, thresholds, or merge gap.')
    sg_n = int(np.floor(sg_window_ms * fs / 1000 + 0.5))
    if sg_n % 2 == 0:
        sg_n += 1
    if not 5 <= sg_n <= x.size:
        raise ValueError('SG window must contain at least 5 samples and fit the LFP.')
    sos = butter(2, band, btype='bandpass', fs=fs, output='sos')
    filtered = sosfiltfilt(sos, x)
    envelope = savgol_filter(np.abs(hilbert(filtered)), sg_n, polyorder=4)
    for window_ms in (2.3, 6.7):
        n = max(1, int(np.floor(window_ms * fs / 1000 + 0.5)))
        i = np.arange(envelope.size)
        left = np.maximum(0, i - n // 2)
        right = np.minimum(envelope.size, i + (n - 1) // 2 + 1)
        cumulative = np.r_[0.0, np.cumsum(envelope)]
        envelope = (cumulative[right] - cumulative[left]) / (right - left)
    candidates, sd = candidates_from_envelope(envelope, fs, lower_sd)
    passing, events = qualify_candidates(candidates, fs, lower_sd=lower_sd,
                                         upper_sd=upper_sd, merge_gap_ms=merge_gap_ms)
    return events, dict(filtered=filtered, envelope=envelope, envelope_sd=sd,
                        lower_threshold=lower_sd * sd, upper_threshold=upper_sd * sd,
                        candidates=candidates, passing_candidates=passing)
