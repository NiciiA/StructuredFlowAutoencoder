"""Across-training-seed uncertainty; evaluation repetitions are not new seeds."""
import math
from statistics import mean, stdev

from scipy.stats import t


def mean_interval(values):
    values = [float(x) for x in values if x is not None and math.isfinite(x)]
    n = len(values)
    sd = stdev(values) if n > 1 else None
    half = float(t.ppf(.975, n - 1) * sd / math.sqrt(n)) if n > 1 else None
    average = mean(values) if n else None
    return dict(n=n, mean=average, sd=sd, ci_half_width=half,
                ci_low=average - half if half is not None else None,
                ci_high=average + half if half is not None else None)


def seed_interval(records, field):
    latest = {}
    for record in sorted(records, key=lambda r: r.get('completed_at', '')):
        if record.get('seed') is not None:
            latest[record['seed']] = record
    return mean_interval([r.get(field, r.get('metrics', {}).get(field)) for r in latest.values()])


def interval_text(records, field):
    stats = seed_interval(records, field)
    if not stats['n']:
        return 'N/A'
    if stats['n'] == 1:
        return 'no CI (n=1; exploratory)'
    return f"[{stats['ci_low']:.4g}, {stats['ci_high']:.4g}] (n={stats['n']})"
