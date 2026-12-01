import math

import pytest

from respiration import scoring


def row(start, prediction, reference=12., quality=True):
    return dict(dataset='physdrive', subject='one', session='drive', start=start,
                stop=start+960, reference=reference, prediction=prediction, quality=quality)


def test_all_finite_predictions_count_even_when_gate_rejects_them():
    rows = [row(0, 13), row(150, 50, quality=False), row(300, float('nan'), quality=False),
            row(450, 10, reference=float('nan'), quality=False)]
    result = scoring.comparison_metrics(rows)
    assert result['window_mae'] == 1
    assert result['coverage'] == .25
    assert result['n_valid'] == 1
    assert result['n_reference'] == 3
    assert result['finite_prediction_mae'] == 19.5
    assert result['finite_prediction_rmse'] == pytest.approx(math.sqrt((1+38**2)/2))
    assert result['penalized_mae'] == 23
    assert result['invalid_penalty'] == 30


def test_selection_does_not_reward_only_one_accepted_window():
    mostly_missing = [row(i, 12 if i == 0 else float('nan'), quality=i == 0) for i in range(4)]
    complete = [row(i, 14) for i in range(4)]
    assert scoring.selection_score(mostly_missing) == 22.5
    assert scoring.selection_score(complete) == 2
    assert scoring.selection_score(mostly_missing, invalid_penalty=40) == 30


def test_nonfinite_prediction_penalty_and_empty_reference_set():
    rows = [row(0, float('inf'), quality=False), row(1, -float('inf'), quality=False)]
    result = scoring.comparison_metrics(rows, invalid_penalty=17)
    assert result['penalized_mae'] == 17
    assert math.isnan(result['finite_prediction_mae'])
    assert math.isnan(result['finite_prediction_rmse'])
    assert math.isnan(scoring.comparison_metrics([])['penalized_mae'])
    for penalty in (float('nan'), float('inf'), -1, 0):
        with pytest.raises(ValueError, match='penalty'):
            scoring.comparison_metrics([], penalty)


def test_paired_comparison_matches_keys_not_row_order_and_uses_common_gate():
    left = [row(0, 13), row(150, 50, quality=False), row(300, 15)]
    right = [row(300, float('nan'), quality=False), row(0, 14), row(150, 12)]
    result = scoring.paired_comparison(left, right)
    assert result['n_windows'] == 3
    assert result['n_common_accepted'] == 1
    assert result['common_accepted_mae'] == {'route1': 1., 'route2': 2.}
    assert result['route1']['finite_prediction_mae'] == 14
    assert result['route2']['penalized_mae'] == pytest.approx(32/3)


@pytest.mark.parametrize('mutation,match', [
    (lambda rows: rows.pop(), 'cohort'),
    (lambda rows: rows[0].update(session='other'), 'cohort'),
    (lambda rows: rows[0].update(reference=12.1), 'reference'),
    (lambda rows: rows[0].update(reference=float('nan')), 'reference'),
    (lambda rows: rows.append(dict(rows[0])), 'duplicate'),
])
def test_paired_comparison_rejects_unmatched_cohorts_labels_and_duplicates(mutation, match):
    left, right = [row(0, 12), row(150, 13)], [row(0, 12), row(150, 13)]
    mutation(right)
    with pytest.raises(ValueError, match=match):
        scoring.paired_comparison(left, right)


def test_paired_reference_tolerance_and_no_common_accepted_windows():
    result = scoring.paired_comparison([row(0, 12, quality=False)], [row(0, 13, reference=12+5e-7)])
    assert result['n_common_accepted'] == 0
    assert math.isnan(result['common_accepted_mae']['route1'])
    assert math.isnan(result['common_accepted_mae']['route2'])
    with pytest.raises(ValueError, match='duplicate'):
        scoring.paired_comparison([row(0, 12), row(0, 12)], [row(0, 12)])
