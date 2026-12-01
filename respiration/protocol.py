"""Explicit experiment grouping; session comparisons do not measure subject generalization."""


def split_protocol(records):
    """Return the consistent split protocol, defaulting to subject_disjoint.

    Every record must explicitly opt into session_disjoint. A missing field is
    the subject-disjoint default, so partially opted-in manifests fail closed.
    """
    values = [record.get('split_protocol', 'subject_disjoint') for record in records]
    if not values:
        return 'subject_disjoint'
    allowed = {'subject_disjoint', 'session_disjoint'}
    if any(not isinstance(value, str) or value not in allowed for value in values):
        raise ValueError('Unknown split_protocol; expected subject_disjoint or session_disjoint')
    protocols = set(values)
    if len(protocols) != 1:
        raise ValueError('Mixed split_protocol values are forbidden; session mode requires every record to opt in')
    return next(iter(protocols))


def group_key(record, protocol):
    """Return subject string, or (dataset, subject, session_group) in session mode.

    session_group denotes the physical recording session, shared by RGB/NIR or
    other views. It must be declared; no session-name or subject rewriting occurs.
    """
    if protocol == 'subject_disjoint':
        return str(record['subject'])
    if protocol != 'session_disjoint':
        raise ValueError('Unknown split protocol')
    session_group = record.get('session_group')
    if not isinstance(session_group, str) or not session_group.strip():
        raise ValueError('session_disjoint requires explicit nonempty session_group on every record')
    return (str(record['dataset']), str(record['subject']), session_group.strip())
