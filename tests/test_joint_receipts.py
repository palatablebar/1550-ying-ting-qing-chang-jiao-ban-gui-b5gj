import pytest

from cinemaready.pipeline import open_fixture, preview, execute
from cinemaready.show_handoffs.service import load_samples
from cinemaready.turnover_calendar.service import build_windows
from cinemaready.hall_signature.service import fit_features, transform_windows
from cinemaready.cleanup_trend.service import fit_model
from cinemaready.turnover_calendar.contracts import WindowRule
from cinemaready.joint_receipts.intake import load_receipts, read_receipt
from cinemaready.joint_receipts.allocation import build_ledger, synthetic_training_vectors, allocate_remainder
from cinemaready.joint_receipts.contracts import JointReceipt


@pytest.fixture(scope='module')
def fixture():
    doc = open_fixture()
    intake = load_samples(doc['records'], doc['as_of'])
    windows = build_windows(intake.entries)
    stamp = fit_features(windows.train)
    prepared = transform_windows(windows, stamp)
    base_fit = fit_model(prepared.train, stamp.fingerprint)
    train_span = WindowRule.standard().train
    train_tickets = tuple(row for row in intake.entries if row.day in train_span)
    return doc, intake, windows, stamp, prepared, base_fit, train_tickets


def windows_rule_span():
    return WindowRule.standard().train


def build(fixture, receipts, as_of=96):
    _, intake, windows, stamp, _, base_fit, train_tickets = fixture
    parsed = load_receipts(receipts, as_of)
    row_map = {item.key: item.source_row for item in parsed.quarantined}
    for position, raw in enumerate(receipts, 1):
        row_map.setdefault(raw['key'], position)
    return build_ledger(parsed, intake, windows, train_tickets, stamp, base_fit, as_of, row_map)


def receipt(key, halls, *, total=30.0, day=5, received=6, result_day=9, cohort='标准厅'):
    return {'key': key, 'cohort': cohort, 'day': day, 'received': received, 'revision': 1,
            'result_day': result_day, 'total': total, 'observed': True,
            'cleaner': '王雪', 'halls': halls}


def test_preset_joint_ledger_reconciles(fixture):
    doc, *_ = fixture
    report = preview()
    stage = report['sections'][8]
    assert stage['key'] == 'joint_receipts'
    assert report['joint_summary']['receipts'] == 3
    assert report['joint_summary']['quarantined'] == 1
    assert report['joint_summary']['synthetic_labels'] == 3
    # 工作台与导出同源：合班采信可在导出结构中逐厅对账。
    codes = {item['原因'] for item in stage['errors']}
    assert codes == {'MEASURED_EXCEEDS_TOTAL'}
    keys = {row['单号'] for row in stage['records'] if '单号' in row}
    assert {'CH-1104', 'CH-1107', 'CH-1108'} <= keys


def test_measured_hall_keeps_actual_and_remainder_goes_to_unmeasured(fixture):
    ledger = build(fixture, [receipt('JR-X1', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1104', 'measured': None},
    ], total=20.0)])
    assert not ledger.quarantined
    index = ledger.hall_index()
    assert index['CH-1101'].allocated == pytest.approx(8.15274)
    assert index['CH-1101'].measured == 8.15274
    assert index['CH-1104'].measured is None
    assert index['CH-1104'].allocated == pytest.approx(20.0 - 8.15274)
    # 剩余耗时被完整分摊，不丢不重。
    assert sum(item.allocated for item in ledger.allocations) == pytest.approx(20.0)


def test_measured_exceeding_total_quarantines_whole_receipt(fixture):
    ledger = build(fixture, [receipt('JR-OVER', [
        {'key': 'CH-1103', 'measured': 18.99548},
        {'key': 'CH-1106', 'measured': 14.72937},
    ], total=20.0, cohort='巨幕厅')])
    assert ledger.accepted == ()
    assert [item.code for item in ledger.quarantined] == ['MEASURED_EXCEEDS_TOTAL']
    assert ledger.allocations == ()


def test_fully_measured_mismatch_quarantines_receipt(fixture):
    ledger = build(fixture, [receipt('JR-FULL', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1110', 'measured': 15.93781},
    ], total=99.0)])
    assert [item.code for item in ledger.quarantined] == ['FULLY_MEASURED_MISMATCH']
    assert ledger.accepted == ()


def test_unmeasured_hall_without_remainder_is_quarantined(fixture):
    # 实测厅读数与原单实绩一致，但总耗时被实测吃尽，未测厅无剩余可分。
    ledger = build(fixture, [receipt('JR-NOREM', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1104', 'measured': None},
    ], total=8.15274)])
    assert [item.code for item in ledger.quarantined] == ['NO_REMAINDER_FOR_UNMEASURED']
    assert ledger.allocations == ()


def test_calibration_and_replay_never_use_synthetic_labels(fixture):
    doc, *_ = fixture
    report = preview()
    # 校准/回放只认分厅实测：样本集合与实绩完全一致，合班只改变拟合参数（误差值会变）。
    replay_stage = report['sections'][4]
    before = [item for item in replay_stage['records'] if item.get('核验')]
    assert before and before[0]['样本'] > 0
    stripped = execute(doc['records'], joint_receipts=())
    stripped_stage = stripped['sections'][4]['records']
    assert [item['样本'] for item in stripped_stage if item.get('核验')] == \
           [item['样本'] for item in before]
    # 回放实绩来源未变：模型指纹差异仅来自拟合标签，特征指纹保持一致。
    assert stripped['feature_stamp'] == report['feature_stamp']
    assert stripped['run_id'] != report['run_id']


def test_replay_outcomes_remain_per_hall_actuals(fixture):
    # 合班合成标签不会出现在校准/回放窗口的实绩中。
    report = preview()
    ledger = report['joint_summary']
    assert ledger['synthetic_labels'] == 3
    # 回放窗口记录数与无合班时一致，证明没有合班厅被塞入回放实绩。
    doc, *_ = fixture
    stripped = execute(doc['records'], joint_receipts=())
    replay_rows = [r for r in report['sections'][4]['records'] if '难点' in r]
    stripped_rows = [r for r in stripped['sections'][4]['records'] if '难点' in r]
    assert [(r['难点'], r['实绩数']) for r in replay_rows] == \
           [(r['难点'], r['实绩数']) for r in stripped_rows]


def test_late_receipt_after_fit_window_is_quarantined(fixture):
    # 拟合关窗在第 40 日：晚到的更正不能改写当期训练。
    late = receipt('JR-LATE', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1104', 'measured': None},
    ], total=20.0, day=38, received=40, result_day=41)
    ledger = build(fixture, [late])
    assert [item.code for item in ledger.quarantined] == ['FIT_WINDOW_CLOSED']
    assert ledger.accepted == ()


def test_late_correction_does_not_change_frozen_training(fixture):
    doc, *_ = fixture
    baseline = preview()
    late = dict(doc['joint_receipts'][1])
    late['key'] = 'JR-CORRECTION'
    late['received'] = 41
    late['result_day'] = 42
    revised = execute(doc['records'], joint_receipts=[*doc['joint_receipts'], late])
    assert revised['feature_stamp'] == baseline['feature_stamp']
    # 被隔离的晚到单不改变任何估计或处置。
    assert revised['rows'] == baseline['rows']
    assert revised['run_id'] == baseline['run_id']


def test_rerun_same_batch_does_not_duplicate_work_hours(fixture):
    doc, *_ = fixture
    first = preview()
    second = preview()
    assert first['run_id'] == second['run_id']
    assert first['joint_summary'] == second['joint_summary']
    # 同一条回执在批次中重复出现：解析阶段去重，采信厅与工时不翻倍。
    receipt_row = doc['joint_receipts'][1]
    doubled = execute(doc['records'], joint_receipts=[*doc['joint_receipts'], receipt_row])
    assert doubled['joint_summary'] == first['joint_summary']
    assert doubled['run_id'] == first['run_id']
    # 不同单号但抢同一影厅：被防重复用工时拦截并隔离。
    clash = {**receipt_row, 'key': 'JR-CLASH'}
    blocked = execute(doc['records'], joint_receipts=[*doc['joint_receipts'], clash])
    assert blocked['joint_summary']['allocated_halls'] == first['joint_summary']['allocated_halls']


def test_hall_outcome_conflict_is_quarantined(fixture):
    bad = receipt('JR-CONF', [
        {'key': 'CH-1101', 'measured': 99.0},
        {'key': 'CH-1104', 'measured': None},
    ], total=120.0)
    ledger = build(fixture, [bad])
    assert [item.code for item in ledger.quarantined] == ['HALL_OUTCOME_CONFLICT']


def test_unknown_hall_is_quarantined(fixture):
    ledger = build(fixture, [receipt('JR-UNK', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'NO-SUCH-HALL', 'measured': None},
    ], total=20.0)])
    assert [item.code for item in ledger.quarantined] == ['HALL_TICKET_UNKNOWN']


def test_cross_receipt_hall_claim_quarantines_clash(fixture):
    doc, *_ = fixture
    clash = {**doc['joint_receipts'][1], 'key': 'JR-CLASH'}
    blocked = execute(doc['records'], joint_receipts=[*doc['joint_receipts'], clash])
    codes = {item['原因'] for item in blocked['sections'][8]['errors']}
    assert 'HALL_CLAIMED_TWICE' in codes
    baseline = preview()
    assert blocked['joint_summary']['allocated_halls'] == baseline['joint_summary']['allocated_halls']
    assert blocked['run_id'] == baseline['run_id']


def test_censored_joint_receipt_rejected_at_intake():
    parsed = load_receipts([{'key': 'JR-C', 'cohort': '标准厅', 'day': 5, 'received': 6,
                             'result_day': 9, 'total': 20.0, 'observed': False,
                             'halls': [{'key': 'A', 'measured': 1.0}, {'key': 'B', 'measured': 2.0}]}], 96)
    assert [item.code for item in parsed.quarantined] == ['INVALID_CENSOR_MARKER']


def test_revision_conflict_quarantines_all_versions(fixture):
    base = receipt('JR-REV', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1104', 'measured': None},
    ], total=20.0)
    parsed = load_receipts([base, {**base, 'total': 21.0}], 96)
    assert [item.code for item in parsed.quarantined] == ['CONFLICTING_REVISION', 'CONFLICTING_REVISION']


def test_synthetic_vectors_only_cover_unmeasured_halls(fixture):
    from dataclasses import replace
    from cinemaready.hall_signature.service import transform_all
    doc, intake, windows, stamp, prepared, base_fit, train_tickets = fixture
    # 模拟 CH-1102 分厅实测未齐：去掉原单实绩，由合班剩余耗时补标签。
    stripped_intake = replace(intake, entries=tuple(
        replace(row, outcome=None, result_day=None) if row.key == 'CH-1102' else row
        for row in intake.entries))
    stripped_windows = build_windows(stripped_intake.entries)
    stripped_tickets = tuple(replace(row, outcome=None, result_day=None) if row.key == 'CH-1102' else row
                             for row in train_tickets)
    parsed = load_receipts([receipt('JR-SYN', [
        {'key': 'CH-1101', 'measured': 8.15274},
        {'key': 'CH-1102', 'measured': None},
    ], total=20.0, cohort='小剧场')], 96)
    ledger = build_ledger(parsed, stripped_intake, stripped_windows, stripped_tickets,
                          stamp, base_fit, 96, {'JR-SYN': 1})
    all_train_vectors = transform_all(stripped_tickets, stamp)
    synthetic = synthetic_training_vectors(all_train_vectors, ledger)
    assert [vector.key for vector in synthetic] == ['CH-1102']
    vector = synthetic[0]
    assert vector.outcome == pytest.approx(20.0 - 8.15274)
    assert vector.observed is True


def test_allocation_conserves_remainder_across_three_halls():
    from cinemaready.joint_receipts.contracts import HallPortion
    parsed = JointReceipt('JR', '标准厅', 5, 6, 1, 9, 30.0, True,
                          tuple(HallPortion(key, None) for key in ('A', 'B', 'C')))
    portions = allocate_remainder(parsed, {'A': 1.0, 'B': 1.0, 'C': 2.0})
    assert sum(item.allocated for item in portions) == pytest.approx(30.0)
    assert [item.key for item in portions] == ['A', 'B', 'C']
    assert portions[2].weight == pytest.approx(0.5)


def test_joint_receipt_changes_model_fingerprint_and_keeps_feature_stamp(fixture):
    doc, *_ = fixture
    with_joint = preview()
    without = execute(doc['records'], joint_receipts=())
    assert with_joint['feature_stamp'] == without['feature_stamp']
    assert with_joint['sample_hash'] != without['sample_hash']
    assert with_joint['run_id'] != without['run_id']


def test_impact_evidence_links_receipt_to_estimate_delta(fixture):
    report = preview()
    for impact in report['joint_impacts']:
        # 证据按四位小数展示，差值由展示值直接相减（浮点末位容差）。
        assert impact['采信合班后估计'] - impact['未含合班估计'] == pytest.approx(impact['估计变化'], abs=1e-9)
    linked = [item for item in report['joint_impacts'] if item['合班单号'] != '—']
    assert {item['单号'] for item in linked} == {'CH-1101', 'CH-1104', 'CH-1105', 'CH-1107',
                                                  'CH-1108', 'CH-1110'}
    stage = report['sections'][8]
    allocation_keys = {row['单号'] for row in stage['records'] if '单号' in row}
    assert {item['单号'] for item in linked} <= allocation_keys
    # 合班训练确实改变了被触达厅的估计。
    assert any(item['估计变化'] != 0.0 for item in linked)


def test_joint_receipt_requires_multiple_halls():
    with pytest.raises(Exception):
        read_receipt({'key': 'JR', 'cohort': '标准厅', 'day': 5, 'received': 6,
                      'result_day': 9, 'total': 20.0,
                      'halls': [{'key': 'A', 'measured': 1.0}]})
