import hashlib
import json
from types import SimpleNamespace

import pytest

from labeler.export import _require_current_qc, export_final
from labeler.io_utils import write_csv
from labeler.runs import RunPaths


@pytest.fixture
def qc_gate(tmp_path):
    paths = RunPaths(tmp_path)
    paths.merged.write_text('merged\n', encoding='utf-8')
    paths.qc_report.parent.mkdir()
    cfg = SimpleNamespace(tasks={'c': {}, 's': {}, 'a': {}}, qc_min_accuracy=0.8)
    report = {'verdict': 'PASS', 'merged_sha256': hashlib.sha256(paths.merged.read_bytes()).hexdigest(),
              'threshold': 0.8, 'weighted_accuracy': {'c': 1, 's': 1, 'a': 1}}
    def save():
        paths.qc_report.write_text(json.dumps(report), encoding='utf-8')
    save()
    write_csv(paths.qc_mismatch, [], ['id', 'text', 'wrong_axes', 'auto', 'human'])
    return cfg, paths, report, save


def test_qc_gate_rejects_stale_failed_and_changed_threshold(qc_gate):
    cfg, paths, report, save = qc_gate
    _require_current_qc(cfg, paths, {})
    report['verdict'] = 'FAIL'
    save()
    with pytest.raises(RuntimeError, match='did not pass'):
        _require_current_qc(cfg, paths, {})
    report['verdict'] = 'PASS'
    report['threshold'] = 0.9
    save()
    with pytest.raises(RuntimeError, match='threshold changed'):
        _require_current_qc(cfg, paths, {})
    report['threshold'] = 0.8
    save()
    paths.merged.write_text('new merge\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='current merge'):
        _require_current_qc(cfg, paths, {})


def test_qc_mismatches_require_adjudication(qc_gate):
    cfg, paths, _, _ = qc_gate
    write_csv(paths.qc_mismatch, [{'id': '42', 'text': 'x', 'wrong_axes': 'c', 'auto': 'a', 'human': 'b'}],
              ['id', 'text', 'wrong_axes', 'auto', 'human'])
    with pytest.raises(RuntimeError, match='human adjudication'):
        _require_current_qc(cfg, paths, {})
    _require_current_qc(cfg, paths, {'42': {'labels': {}}})
    paths.qc_mismatch.write_text('wrong,header\n', encoding='utf-8')
    with pytest.raises(RuntimeError, match='missing or malformed'):
        _require_current_qc(cfg, paths, {'42': {}})


def test_strict_export_without_auto_labels_needs_no_qc(tmp_path, monkeypatch):
    paths = RunPaths(tmp_path)
    paths.merged.write_text('{"id":"1","status":"review"}\n', encoding='utf-8')
    cfg = SimpleNamespace(tasks={'c': {}})
    monkeypatch.setattr('labeler.export.load_run_rows', lambda *_: [{'id': '1', 'text': 'x'}])
    monkeypatch.setattr('labeler.export.load_human', lambda *_: {'1': {'labels': {'c': 'C0'}}})
    assert export_final(cfg, paths, strict=True).exists()
