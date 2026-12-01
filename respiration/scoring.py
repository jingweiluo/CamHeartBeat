"""Descriptive pilot comparisons that retain rejected-window error and coverage.

These scores do not establish subject generalization, synchronization, clinical
accuracy or statistical significance. Undefined scores are Python float NaN;
the experiment JSON writer serializes them as null.
"""
import math

from .signals import metrics


def comparison_metrics(rows, invalid_penalty=30.):
    """Extend gated metrics with scores over every finite-reference window.

    Quality rejection never hides a finite prediction's error. Nonfinite
    predictions incur the fixed, predeclared penalty (breaths/minute), while
    finite predictions always contribute their actual absolute error, even if
    that exceeds the penalty. Invalid references are excluded from these added
    scores, but remain in the existing coverage denominator.
    """
    invalid_penalty = float(invalid_penalty)
    if not math.isfinite(invalid_penalty) or invalid_penalty <= 0:
        raise ValueError('invalid_penalty must be finite and positive')
    rows = list(rows)
    result = metrics(rows)
    finite_errors, penalized_errors = [], []
    for row in rows:
        reference, prediction = float(row['reference']), float(row['prediction'])
        if not math.isfinite(reference):
            continue
        if math.isfinite(prediction):
            error = abs(prediction - reference)
            finite_errors.append(error)
            penalized_errors.append(error)
        else:
            penalized_errors.append(invalid_penalty)
    n_finite, n_reference = len(finite_errors), len(penalized_errors)
    result.update(
        finite_prediction_mae=float(math.fsum(finite_errors) / n_finite) if n_finite else float('nan'),
        finite_prediction_rmse=float(math.sqrt(math.fsum(e * e for e in finite_errors) / n_finite))
            if n_finite else float('nan'),
        penalized_mae=float(math.fsum(penalized_errors) / n_reference) if n_reference else float('nan'),
        invalid_penalty=invalid_penalty,
        n_reference=n_reference,
    )
    return result


def selection_score(rows, invalid_penalty=30.):
    """The predeclared missing-prediction-penalized MAE used for selection."""
    return comparison_metrics(rows, invalid_penalty)['penalized_mae']


def _cohort(rows, route):
    keys = ('dataset', 'subject', 'session', 'start', 'stop')
    indexed = {}
    for row in rows:
        try:
            key = tuple(row[field] for field in keys)
        except KeyError as error:
            raise ValueError(f'{route} cohort row missing {error.args[0]}') from error
        if key in indexed:
            raise ValueError(f'{route} duplicate cohort window: {key!r}')
        indexed[key] = row
    return indexed


def paired_comparison(left, right):
    """Compare identical window cohorts, including the common accepted subset.

    Row order may differ; identities and finite reference labels must match.
    The common subset MAEs use each route's own corresponding reference and
    supplement the full-cohort scores, never replacing coverage or penalties.
    """
    left, right = list(left), list(right)
    left_by_key, right_by_key = _cohort(left, 'route1'), _cohort(right, 'route2')
    if left_by_key.keys() != right_by_key.keys():
        raise ValueError('Paired comparison requires an identical cohort of window keys')
    common_errors = {'route1': [], 'route2': []}
    for key, first in left_by_key.items():
        second = right_by_key[key]
        a, b = float(first['reference']), float(second['reference'])
        if not (math.isfinite(a) and math.isfinite(b)) or not math.isclose(a, b, rel_tol=0., abs_tol=1e-6):
            raise ValueError(f'Paired reference mismatch or nonfinite reference: {key!r}')
        p, q = float(first['prediction']), float(second['prediction'])
        if (math.isfinite(p) and math.isfinite(q)
                and first.get('quality', True) is not False
                and second.get('quality', True) is not False):
            common_errors['route1'].append(abs(p - a))
            common_errors['route2'].append(abs(q - b))
    n_common = len(common_errors['route1'])
    return dict(
        route1=comparison_metrics(left), route2=comparison_metrics(right),
        n_windows=len(left), n_common_accepted=n_common,
        common_accepted_mae={name: float(math.fsum(errors) / n_common) if n_common else float('nan')
                             for name, errors in common_errors.items()},
    )
