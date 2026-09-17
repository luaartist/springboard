"""Regression anchors for the real Modal runner: recorded stdout, statuses, metrics.

These assertions check the actual recorded artifacts of the executed runs —
launcher snapshots, result.json files, and launch logs — not mock model output.
The historical failing runs are kept as regression evidence: the original
broadcast failure must remain FAILED in its log, and the current runner source
must remain byte-identical to the snapshots that produced EXECUTED results.
"""
import json
from pathlib import Path

import pytest

ROOT = Path('/home/ai-conceptions/workspace/springboard')
LOOP = ROOT / 'runs' / 'symbiotic_loop'
RUNNER = ROOT / 'modal_symbiotic_loop.py'

EXPECTED = {
    '20260917T131515024272Z_connected': {
        'log': 'as_saved_20260917T131512Z.log',
        'delta': [0.31096053325307565, 0.45393502400343627, 0.6115198393913428],
        'site_std': 0.14921143794710892, 'messages': [0.19410535240384613,
                                                      0.23789510150641022,
                                                      0.2954913621474359]},
    '20260917T131602450208Z_disconnected': {
        'log': 'disconnected_verified.log',
        'delta': [0.0, 0.0, 0.0],
        'site_std': 0.028617869770005116, 'messages': [0.0, 0.0, 0.0]},
    '20260917T131603768647Z_perturbed': {
        'log': 'perturbed_verified.log',
        'delta': [0.31096053325307565, 0.4539505930529058, 0.6114578192649244],
        'site_std': 0.1492129231896175, 'messages': [0.19410535240384613,
                                                     0.23791027160256406,
                                                     0.29543206083333334]},
}


def test_completed_conditions_match_recorded_outputs():
    source = RUNNER.read_bytes()
    for name, expected in EXPECTED.items():
        directory = LOOP / name
        result = json.loads((directory / 'result.json').read_text())
        assert result['status'] == 'EXECUTED', name
        assert result['system_status'] == 'INCOMPLETE_SYSTEM'
        assert (directory / 'launcher.py').read_bytes() == source, name
        assert 'RESULT_STATUS=EXECUTED' in (LOOP / expected['log']).read_text()
        assert len(result['steps']) == 3
        for step, record in enumerate(result['steps']):
            assert step == record['step']
            assert record['native_widths'] == {'bridge': 15, 'tph': 1000}
            assert record['tree_calls'] == 156 * 400
            assert record['clipped_fraction'] == 0.0
            assert len(record['tph']['speech_calls']) == 2
            assert record['tph']['speech_feedback'] is False
            assert record['state_delta_rms'] == pytest.approx(expected['delta'][step],
                                                              rel=1e-9)
            assert record['mean_abs_message'] == pytest.approx(expected['messages'][step],
                                                               rel=1e-9)
        assert result['steps'][-1]['site_mean_std'] == pytest.approx(expected['site_std'],
                                                                     rel=1e-9)


def test_original_broadcast_failures_remain_recorded():
    first = (LOOP / 'launch_connected_20260917.log').read_text()
    second = (LOOP / 'launch_connected2_20260917.log').read_text()
    assert 'operands could not be broadcast together with shapes (156,16) (1,15)' in first
    assert 'RESULT_STATUS=FAILED' in first
    assert 'operands could not be broadcast together with shapes (156,15) (1,16)' in second
    assert 'RESULT_STATUS=FAILED' in second
    superseded = json.loads(
        (LOOP / '20260917T125925072404Z_connected' / 'result.json').read_text())
    assert superseded['status'] == 'FAILED'
    assert 'broadcast' in superseded['error']


def test_native_width_measurement_and_tree_bank():
    shapes = json.loads(
        (ROOT / 'runs' / 'output_shapes' / '20260917T131315831625Z' / 'result.json').read_text())
    assert shapes['bridge']['shape'] == [1, 7, 15] and shapes['bridge']['finite']
    assert shapes['tph']['shape'] == [1, 8, 1000] and shapes['tph']['finite']
    probe = json.loads(
        (ROOT / 'runs' / 'bridge_probe' / '20260917T124618218432Z' / 'result.json').read_text())
    assert probe['status'] == 'EXECUTED' and probe['tree_bank']['trees'] == 400
    assert probe['tree_bank']['finite'] is True


def test_integrated_baseline_unchanged():
    report = json.loads(
        (ROOT / 'runs' / 'integrated_brain' / '20260917T121607Z_9d8a9c7f' /
         'report.json').read_text())
    assert report['status'] == 'INCOMPLETE_SYSTEM'
    tph = report['stages']['tph_all_checkpoints_with_speech']
    assert tph['discovered'] == tph['executed'] == 1667
    assert tph['failed'] == 0 and tph['nonfinite'] == 0
