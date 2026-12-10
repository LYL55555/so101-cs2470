"""Durable multi-objective retention. Only verified, comparable dominated files are disposable."""
import json
import math
import re

MANAGED = 'so101-forge-pi05'
SCORE_KEY = 'red_ball_v2'
MILESTONES = {1500, 5000, 10000}
RECOVERY_STEPS = {2137}


def candidate_scores(report):
    groups = report['splits']['validation']['model']; overall = groups['all']
    points = overall['points'].values()
    numerator = sum(p['false_close']['numerator'] for p in points)
    denominator = sum(p['false_close']['denominator'] for p in points)
    ratio = overall['amplitude_delta_first5_absolute_gripper'][5]['std_ratio']
    # Separate objectives deliberately preserve disagreements; constant 30%
    # cannot evade selection diagnostics simply by avoiding a fixed closed cutoff.
    return dict(o=overall['normalized_rmse'], g=overall['native_mae_by_joint'][5],
        u=groups['opening_event'].get('native_mae_by_joint', [None]*6)[5],
        d=groups['closing_event'].get('native_mae_by_joint', [None]*6)[5],
        f=numerator/denominator if denominator else None,
        a=abs(math.log(max(ratio, 1e-8))) if ratio is not None else None)


def records(store):
    result, token = [], None
    while True:
        page = store.api.files().list(q=f"'{store.folder_id}' in parents and trashed=false",
            fields='nextPageToken,files(id,name,size,parents,ownedByMe,appProperties)',
            pageSize=1000, pageToken=token).execute()
        for item in page.get('files', []):
            props = item.get('appProperties', {})
            if (item.get('ownedByMe') and item.get('parents') == [store.folder_id]
                    and props.get('managed_by') == MANAGED and props.get('run_id') == store.run_id
                    and re.fullmatch(r'checkpoint_step_\d{6}\.tar', item['name'])
                    and props.get('verified_sha256')):
                result.append(item)
        token = page.get('nextPageToken')
        if not token: return result


def scores(item, cohort):
    props = item.get('appProperties', {})
    if props.get('red_ball_eval_cohort') != cohort or SCORE_KEY not in props:
        return None  # Legacy and other backend scores never enter this ranking.
    value = json.loads(props[SCORE_KEY])
    if not value or any(v is not None and (not isinstance(v, (int, float)) or not 0 <= v < float('inf')) for v in value.values()):
        raise ValueError('Invalid comparable evaluation metadata')
    return value


def dominates(left, right):
    if left.keys() != right.keys() or any((left[k] is None) != (right[k] is None) for k in left):
        return False
    keys = [k for k in left if left[k] is not None]
    return bool(keys) and all(left[k] <= right[k] for k in keys) and any(left[k] < right[k] for k in keys)


def plan(items, cohort, latest_id):
    comparable = {item['id']: scores(item, cohort) for item in items}
    keep, remove, reasons = [], [], {}
    for item in items:
        identity = item['id']; step = int(item['name'][16:22]); score = comparable[identity]
        reason = []
        if identity == latest_id: reason.append('latest_verified')
        if step in MILESTONES: reason.append('fixed_milestone')
        if step in RECOVERY_STEPS: reason.append('recovery_anchor')
        if score is None: reason.append('unscored_or_other_cohort')
        elif not any(other is not None and dominates(other, score) for key, other in comparable.items() if key != identity):
            reason.append('overall_or_id6_pareto_candidate')
        if reason:
            keep.append(identity); reasons[identity] = reason
        else:
            remove.append(identity); reasons[identity] = ['comparable_dominated']
    return dict(cohort=cohort, keep=keep, delete=remove, reasons=reasons,
                candidate_files=[dict(id=i['id'], name=i['name'], bytes=int(i.get('size', 0))) for i in items])


def cleanup(store, cohort, latest_id, *, apply=False):
    proposal = plan(records(store), cohort, latest_id)
    if apply:
        for identity in proposal['delete']:
            # Re-read before permanent deletion: do not delete a file changed since the plan.
            current = records(store)
            fresh = plan(current, cohort, latest_id)
            if identity not in fresh['delete']:
                raise RuntimeError('Retention changed during cleanup; refusing deletion')
            store.api.files().delete(fileId=identity).execute()
    proposal['applied'] = apply
    return proposal


def space_check(store, *, budget_gib=0, staging_bytes=5162000000, reserve_gib=5):
    quota = store.api.about().get(fields='storageQuota').execute()['storageQuota']
    limit, usage = int(quota.get('limit', 0)), int(quota.get('usage', 0))
    used = sum(int(item.get('size', 0)) for item in records(store))
    free = limit - usage if limit else None
    ok = (budget_gib == 0 or used + staging_bytes <= budget_gib * 1024**3) and (free is None or free >= staging_bytes + reserve_gib * 1024**3)
    return dict(ok=ok, run_archive_bytes=used, budget_bytes=int(budget_gib*1024**3) if budget_gib else None,
                staging_bytes=staging_bytes, drive_free_bytes=free, reserve_bytes=reserve_gib*1024**3)
