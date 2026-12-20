"""Independent standard-library checker; never imports the diagnostic engine."""
from __future__ import annotations

import argparse
import csv
from fractions import Fraction
import json
import math
from pathlib import Path


def read(path: Path) -> list[dict[str, str]]:
    with path.open(newline='') as handle:
        return list(csv.DictReader(handle))


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def check(output: Path) -> dict:
    root = Path(__file__).resolve().parent
    manifest = json.loads((root / 'manifest.json').read_text())
    require(manifest['schema_version'] == 1 and 'indexed_paths' not in manifest, "unexpected example schema or indexed paths")
    tables = {key: read(root / value) for key, value in manifest['tables'].items()}
    streams = {r['stream_key']: r for r in tables['streams']}
    divisors = {r['divisor_id']: r for r in tables['divisors']}
    targets = {r['stream_key']: r for r in tables['targets']}
    require(len(streams) == 36 and len(divisors) == 15 and len(targets) == 36, "wrong stream, divisor, or target counts")
    seeds = sorted({int(r['checkpoint_seed']) for r in streams.values()})
    require(seeds == [11, 31, 71], "unexpected checkpoint IDs")
    declared = {did: {r['stream_key'] for r in tables['memberships'] if r['divisor_id'] == did}
                for did in divisors}
    for did, row in divisors.items():
        members = {key for key, s in streams.items() if s['checkpoint_seed'] == row['checkpoint_seed']
                   and s['role'] == 'original_stable' and s['replicate'] != row['excluded_replicate']}
        require(declared[did] == members, "incorrect divisor members")
        require(len(members) == int(row['membership_count']) == (8 if row['excluded_replicate'] == '-1' else 6), "incorrect divisor membership count")
        mean = sum(Fraction(streams[k]['maximum']) for k in members) / len(members)
        require(float(row['divisor']) == float(mean), "incorrect arithmetic divisor")
    require({r['stream_key'] for r in tables['calibration']} == {
        key for key, s in streams.items() if s['role'] == 'original_stable'}, "calibration IDs differ from nominal IDs")
    for row in tables['calibration']:
        s, d = streams[row['stream_key']], divisors[row['divisor_id']]
        require(d['excluded_replicate'] == '-1' and d['checkpoint_seed'] == s['checkpoint_seed'], "incorrect calibration divisor assignment")
    for key, row in targets.items():
        d, s = divisors[row['divisor_id']], streams[key]
        require(d['excluded_replicate'] == s['replicate'] and d['checkpoint_seed'] == s['checkpoint_seed'], "incorrect target divisor assignment")
        require((row['tuning'] == 'True') == (s['role'] == 'original_stable'), "wrong tuning membership")
    point = tables['points'][0]
    require(len(tables['points']) == 1 and json.loads(point['caps_json']) == {'frozen': 0, 'updating': 0}, "incorrect tuning caps or point count")
    require(point['include_control'] == point['include_influence'] == 'True', "missing control or omission case")
    actual_points = read(output / 'operating_points.csv')
    actual_decisions = read(output / 'stream_decisions.csv')
    actual_summary = read(output / 'condition_summary.csv')
    require(len(actual_points) == 8 and len(actual_decisions) == 216, "wrong number of points or decisions")
    require({(p['control_type'], p['omitted_checkpoint']) for p in actual_points} == {
        (rule, omission) for rule in ('loco', 'scaling_only') for omission in ('', '11', '31', '71')}, "incorrect operating points")
    expected_summary = []
    references: dict[str, dict[str, bool]] = {}
    for p in actual_points:
        omitted = p['omitted_checkpoint']
        retained = {k: s for k, s in streams.items() if s['checkpoint_seed'] != omitted}
        stable = {k: s for k, s in retained.items() if s['role'] == 'original_stable'}
        ratios = {seed: max(float(s['maximum']) / float(divisors[f'd{seed}_exclude_-1']['divisor'])
                           for s in stable.values() if int(s['checkpoint_seed']) == seed)
                  for seed in seeds if str(seed) != omitted}
        base = {}
        for k, s in retained.items():
            d = float(divisors[targets[k]['divisor_id']]['divisor'])
            foreign = max(v for seed, v in ratios.items() if seed != int(s['checkpoint_seed']))
            base[k] = foreign * d if p['control_type'] == 'loco' else d
        multiplier = max(float(s['maximum']) / base[k] for k, s in stable.items())
        while any(float(s['maximum']) > base[k] * multiplier for k, s in stable.items()):
            multiplier = math.nextafter(multiplier, math.inf)
        require(float(p['multiplier']) == multiplier, "incorrect fitted multiplier")
        require(int(p['frozen_alarms']) == int(p['updating_alarms']) == 0, "nonzero achieved alarm count")
        observed = {r['stream_key']: r for r in actual_decisions if r['point_id'] == p['point_id']}
        require(set(observed) == set(retained), "incorrect retained stream IDs")
        fires = {}
        for k, s in retained.items():
            threshold = base[k] * multiplier
            fires[k] = float(s['maximum']) > threshold
            r = observed[k]
            require(float(r['threshold']) == threshold and (r['fired'] == 'True') == fires[k], "incorrect threshold or decision")
            require(r['stopping_time_available'] == 'False', "unexpected stopping time")
            require(r['restricted_delay'] == r['reference_delay'] == r['first_crossing'] == '', "unexpected delay")
            require(int(r['target_membership_count']) == 6, "incorrect target membership count")
        rule = p['control_type']
        if not omitted:
            references[rule] = fires
        reference = references[rule] if omitted else (references['loco'] if rule == 'scaling_only' else fires)
        for k, r in observed.items():
            require((r['reference_fired'] == 'True') == reference[k], "incorrect reference decision")
            require((r['gained'] == 'True') == (fires[k] and not reference[k]), "incorrect gain flag")
            require((r['lost'] == 'True') == (reference[k] and not fires[k]), "incorrect loss flag")
        changed = [k for k, s in retained.items() if s['role'] == 'changed']
        summary = next(r for r in actual_summary if r['point_id'] == p['point_id'] and r['condition'] == 'changed_updating')
        require(int(summary['detections']) == sum(fires[k] for k in changed), "incorrect detection total")
        require(int(summary['denominator']) == len(changed), "incorrect denominator")
        require(int(summary['delay_available_streams']) == 0 and summary['restricted_delay'] == '', "incorrect delay availability")
        expected_summary.append(dict(rule=rule, omitted_checkpoint=int(omitted) if omitted else None,
                                     detections=sum(fires[k] for k in changed), denominator=len(changed),
                                     stable_alarms=0, delay='unavailable'))
    expected = json.loads((root / 'expected_summary.json').read_text())
    require(expected_summary == expected['operating_points'], "operating point summary differs from frozen reference")
    require([r['detections'] for r in expected_summary[:2]] == [5, 7], "incorrect full-panel detections")
    report = dict(status='PASS', operating_points=len(actual_points), checked_stream_decisions=len(actual_decisions),
                  calibration_members_per_checkpoint=8, target_members_per_checkpoint=6,
                  formulas='arithmetic means independently recomputed from declared members',
                  delay='unavailable for every stream; no indexed paths supplied',
                  operating_point_summary=expected_summary)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--results', required=True, type=Path)
    parser.add_argument('--report', type=Path)
    args = parser.parse_args()
    report = check(args.results)
    text = json.dumps(report, indent=2) + '\n'
    if args.report:
        with args.report.open('x') as handle:
            handle.write(text)
    print(text)
