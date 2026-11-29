"""Independent Q(t)-threshold/peak-count detector; no legacy SD criterion."""
import numpy as np
import pandas as pd
from scipy.signal import butter, find_peaks, sosfiltfilt


CANDIDATE_COLUMNS = ['onset_sample', 'stop_sample', 'onset_s', 'stop_s', 'duration_ms',
                     'n_peaks_first_window', 'n_triggers_merged', 'quadratic_at_onset',
                     'quadratic_diff_event_sum', 'quadratic_diff_event_mean',
                     'quadratic_diff_event_max']


def filter_quadratic_curve(quadratic, fs=500.0, band=(100.0, 225.0), order=2):
    """Band-pass raw Q on the full recording; retain signed output unchanged."""
    q = np.asarray(quadratic, dtype=float)
    if q.ndim != 1 or q.size < 2 or not np.isfinite(q).all() or (q < 0).any():
        raise ValueError('Raw Q must be finite, nonnegative and one-dimensional.')
    if (not np.isfinite(fs) or fs <= 0 or len(band) != 2
            or not 0 < band[0] < band[1] < fs / 2
            or not isinstance(order, (int, np.integer)) or order < 1):
        raise ValueError('Use a valid band below Nyquist and a positive integer order.')
    sos = butter(order, band, btype='bandpass', fs=fs, output='sos')
    return sosfiltfilt(sos, q)


def detect_quadratic_candidates(quadratic, fs=500.0, threshold=1e-8,
                                min_peaks=4, window_ms=50.0, *, allow_signed=False):
    """Detect upward Q>=threshold crossings followed by sufficient Q peaks.

    Peaks are local maxima of Q, each >= threshold (SciPy find_peaks, plateau
    centers; no prominence or spacing constraint). For onset sample s, the
    verification interval is [s, s + window_samples), inclusive at s and
    exclusive at the 50-ms endpoint. Only complete windows are eligible.

    Overlapping qualified windows are combined, using the earliest qualifying
    crossing as onset. Touching windows remain separate. No 15-ms merge, SD
    threshold or old candidate list is used here. A separately band-passed
    curve is accepted with allow_signed=True; positive crossings/peaks retain
    the same inclusive height rule without rectification.
    """
    q = np.asarray(quadratic, dtype=float)
    if q.ndim != 1 or q.size < 2 or not np.isfinite(q).all() or (not allow_signed and (q < 0).any()):
        raise ValueError('Q must be finite and one-dimensional; signed input requires allow_signed=True.')
    if (not np.isfinite([fs, threshold, window_ms]).all() or fs <= 0
            or threshold <= 0 or window_ms <= 0
            or not isinstance(min_peaks, (int, np.integer)) or min_peaks < 1):
        raise ValueError('Use positive finite fs, threshold, window and a positive integer peak count.')
    exact_samples = fs * window_ms / 1000
    window_samples = int(round(exact_samples))
    if window_samples < 1 or not np.isclose(window_samples, exact_samples):
        raise ValueError('The verification interval must contain an integer number of samples.')
    peaks, _ = find_peaks(q, height=threshold)
    above = q >= threshold
    onsets = np.flatnonzero(above & ~np.r_[False, above[:-1]])
    stops = onsets + window_samples
    counts = np.searchsorted(peaks, stops, side='left') - np.searchsorted(peaks, onsets, side='left')
    complete = stops <= q.size
    qualified = complete & (counts >= min_peaks)
    triggers = pd.DataFrame(dict(
        onset_sample=onsets, window_stop_sample=stops, onset_s=onsets / fs,
        window_stop_s=stops / fs, n_peaks=counts,
        window_complete=complete, qualified=qualified,
    ))
    merged = []
    for onset, stop, count in zip(onsets[qualified], stops[qualified], counts[qualified]):
        if merged and onset < merged[-1]['stop_sample']:
            merged[-1]['stop_sample'] = max(merged[-1]['stop_sample'], int(stop))
            merged[-1]['n_triggers_merged'] += 1
        else:
            merged.append(dict(onset_sample=int(onset), stop_sample=int(stop),
                               n_peaks_first_window=int(count), n_triggers_merged=1))
    for row in merged:
        start, stop = row['onset_sample'], row['stop_sample']
        segment = q[start:stop]
        row.update(onset_s=start / fs, stop_s=stop / fs,
                   duration_ms=1000 * (stop - start) / fs,
                   quadratic_at_onset=float(q[start]),
                   quadratic_diff_event_sum=float(segment.sum()),
                   quadratic_diff_event_mean=float(segment.mean()),
                   quadratic_diff_event_max=float(segment.max()))
    return pd.DataFrame(merged, columns=CANDIDATE_COLUMNS), triggers, peaks
