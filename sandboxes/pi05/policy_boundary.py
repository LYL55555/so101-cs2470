"""Reject unreachable published-policy arm targets before any action is sent."""

BODY_JOINTS = ('shoulder_pan', 'shoulder_lift', 'elbow_flex', 'wrist_flex', 'wrist_roll')


def dispatch_or_reject(send_action, bounded, limits):
    """Return (sent, rejected); gripper contact handling remains independent.

    Bounds already computed by bound_follower_action are authoritative. A pure
    encoder roundoff correction to an otherwise in-range request is allowed.
    Any unreachable body target rejects the entire six-joint action, including
    its gripper component, so a partial trajectory is never executed.
    """
    rejected = {}
    for motor_id, name in enumerate(BODY_JOINTS, 1):
        details = limits.get(name)
        if details is None:
            continue
        lower, upper = details['allowed']
        if not lower <= details['requested'] <= upper:
            rejected[name] = {**details, 'motor_id': motor_id}
    if rejected:
        return None, rejected
    return send_action(bounded), {}
