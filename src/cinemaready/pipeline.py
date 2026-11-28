from dataclasses import replace
import json
from pathlib import Path
from collections.abc import Mapping

from .show_handoffs import service as intake_service
from .turnover_calendar import service as cohort_service
from .hall_signature import service as feature_service
from .cleanup_trend import service as model_service
from .slot_backcheck import service as calibration_service
from .programming_mix import service as monitor_service
from .usher_windows import service as dispatch_service
from .hall_handover import service as audit_service
from .joint_receipts import intake as joint_intake
from .joint_receipts import allocation as joint_allocation
from .joint_receipts.contracts import JointImpact
from .turnover_calendar import contracts as window_contract

PRESET = Path(__file__).resolve().parents[2] / 'sample_data' / 'show_handoffs_sample.json'
MODULES = (('show_handoffs', '场次交接'),
 ('turnover_calendar', '影厅日程'),
 ('hall_signature', '清理因素'),
 ('cleanup_trend', '耗时滚动'),
 ('slot_backcheck', '窗口复算'),
 ('programming_mix', '排片分组'),
 ('usher_windows', '清场计划'),
 ('hall_handover', '开厅交接'),
 ('joint_receipts', '合班回执'))
DISPLAY = {'title': '影厅清场交班轨',
 'object_name': '影厅场次',
 'unit': '分钟',
 'role': '多厅影院保洁值班员',
 'endpoint': 'cinemaready',
 'identity': 'TURNAROUND',
 'location': '运营中心 · 影厅轮转',
 'visual': '场间清洁窗口',
 'queue': '当班场次',
 'resource': '保洁班组位',
 'action': '复排清场窗口',
 'lane': 'L10',
 'field_title': '清场倒排窗口'}


def open_fixture(path=PRESET):
    document = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(document, dict) or not isinstance(document.get('records'), list):
        raise ValueError('样例必须包含 records 数组')
    if len(document['records']) > 2500:
        raise ValueError('单次导入最多处理 2500 条单据')
    if 'joint_receipts' in document and not isinstance(document['joint_receipts'], list):
        raise ValueError('合班回执必须为数组')
    return document


def stage_at(index, details, records, issues=()):
    code, title = MODULES[index]
    return {'key': code, 'title': title, 'summary': details, 'records': list(records), 'errors': list(issues)}


def rows_for(plan, scored, vectors):
    by_key = {item.key: item for item in scored}
    factor_names = ('本场人数', '单桶污渍压力', '交班节奏', '楼梯移动压力', '污渍与人流交互')
    order = []
    for job in plan.jobs:
        point = by_key[job.key]
        if len(point.contributions) == len(factor_names):
            reasons = sorted(zip(factor_names, point.contributions, strict=True), key=lambda val: (-abs(val[1]), val[0]))
            driver = ' · '.join(f'{key} {amount:+.2f}' for key, amount in reasons[:2])
        else:
            driver = ' · '.join(f'{amount:+.2f}' for amount in point.contributions)
        interval = ('–' if job.lower is None else f'{job.lower:.2f}–{job.upper:.2f}')
        order.append({'key': job.key, 'zone': job.cohort, 'estimate': job.estimate, 'interval': interval,
                      'state': job.state, 'cost': job.cost, 'reason': job.reason, 'evidence': job.summary,
                      'drivers': driver, 'missing': len(point.missing), 'hits': list(job.rule_hits),
                      'measurements': dict(zip(('seats', 'filled', 'spill', 'minutes', 'bins', 'stairs'), point.input_values, strict=True)),
                      'unmeasured': list(point.missing), 'operations': feature_service.business_factors(vectors[job.key])})
    return order


def comparison_rows(predictions):
    return [{'单号': point.key, '分组': point.cohort, '原始估计': round(point.score, 4),
             '补值字段': len(point.missing), '偏离特征': '、'.join(point.excursions) or '—'}
            for point in predictions[:14]]


def replay_metrics(report):
    result = [{'label': '回放实绩样本', 'value': report.count}, {'label': '回放绝对误差', 'value': report.mae}]
    return result


class ShiftDossier:
    def __init__(self, request, as_of, joint_documents=()):
        self.raw_forms = request
        self.raw_joint = tuple(joint_documents)
        self.calendar = replace(window_contract.WindowRule.standard(allow_censor=False),as_of=as_of)
        self.accepted = intake_service.load_samples(request,as_of)
        self.history = cohort_service.build_windows(self.accepted.entries,self.calendar)
        cohort_service.model_inputs(self.history)
        self.feature_stamp = feature_service.fit_features(self.history.train)
        self.prepared = feature_service.transform_windows(self.history,self.feature_stamp)
        stamp = self.feature_stamp.fingerprint
        # 基模只吃分厅实测，合班分摊权重与“未含合班”对照估计都以它为准。
        self.base_forecaster = model_service.fit_model(self.prepared.train,stamp)
        self.joint_ledger = self._build_joint_ledger(as_of)
        # 缺分厅实测的厅不在成熟分窗，用入站拟合期原单重建特征，才能挂上合班分摊标签。
        train_ticket_rows = tuple(row for row in self.accepted.entries if row.day in self.calendar.train)
        self.train_vectors = feature_service.transform_all(train_ticket_rows, self.feature_stamp)
        joint_rows = joint_allocation.synthetic_training_vectors(self.train_vectors,self.joint_ledger)
        self.joint_training = tuple(self.prepared.train) + joint_rows
        self.forecaster = model_service.fit_model(self.joint_training,stamp)

    def _build_joint_ledger(self, as_of):
        parsed = joint_intake.load_receipts(self.raw_joint, as_of)
        row_map = joint_intake.source_row_map(parsed)
        # 采信单的行号在解析阶段未落入隔离表，单独补齐。
        for position, raw in enumerate(self.raw_joint, 1):
            if isinstance(raw, Mapping) and isinstance(raw.get('key'), str):
                row_map.setdefault(raw['key'], position)
        span = self.calendar.train
        train_tickets = tuple(row for row in self.accepted.entries if row.day in span)
        return joint_allocation.build_ledger(parsed, self.accepted, self.history, train_tickets,
                                             self.feature_stamp, self.base_forecaster, as_of, row_map)

    def grading(self):
        predictions = {}
        for name, points in self.prepared.segments():
            if name != 'train':
                predictions[name] = model_service.predict(self.forecaster,points,self.feature_stamp.fingerprint)
        checked = calibration_service.prepare_verification(predictions['calibration'])
        return checked, predictions

    def joint_impacts(self, vectors):
        """对照基模与合班模型，给出每个影厅的采信变化（覆盖校准/回放/当班）。"""
        hall_index = self.joint_ledger.hall_index()
        impacts = []
        for vector in vectors:
            base = model_service.predict_one(self.base_forecaster, vector).score
            joint = model_service.predict_one(self.forecaster, vector).score
            item = hall_index.get(vector.key)
            receipt = item.receipt if item is not None else None
            label = item.allocated if item is not None else None
            impacts.append(JointImpact(vector.key, receipt, vector.cohort, base, joint, label))
        return tuple(impacts)

    def verification(self, observed, calibration):
        holdout = calibration_service.validate_predictions(observed['replay'],calibration)
        assignment = calibration_service.validate_predictions(observed['live'],calibration)
        prepared = self.prepared
        baseline = monitor_service.fit_baseline(prepared.train,self.feature_stamp.fingerprint)
        detection = monitor_service.scan_current(baseline,prepared.live,self.feature_stamp.fingerprint)
        return holdout, assignment, detection

    def seal(self, plan, mode):
        return audit_service.close_batch(self.raw_forms,self.accepted,self.history,plan,
                                         self.feature_stamp.fingerprint,self.forecaster.name,mode,
                                         self.joint_ledger)


def execute(documents, capacity=12, mode='balanced', *, as_of=96, joint_receipts=()):
    if type(as_of) is not int or as_of not in range(91,3651):
        raise ValueError('截至工日超出当前排班表')
    if not isinstance(documents,(tuple,list)) or not 1<=len(documents)<=2500:
        raise ValueError('需要 1 至 2500 份可识别单据')
    if not isinstance(joint_receipts,(tuple,list)) or len(joint_receipts)>2500:
        raise ValueError('合班回执数量超出批次限制')
    dossier = ShiftDossier(documents,as_of,tuple(joint_receipts))
    fitted_calibration, estimates = dossier.grading()
    evaluated, checked_live, drift = dossier.verification(estimates,fitted_calibration)
    allocation = dispatch_service.plan_jobs(checked_live,drift.domain,capacity,mode)
    closed = dossier.seal(allocation,mode)
    intake,windows,state,features,kernel = dossier.accepted,dossier.history,dossier.feature_stamp,dossier.prepared,dossier.forecaster
    scored = estimates['live']
    performance = calibration_service.performance(evaluated)
    coverage = monitor_service.coverage_by_group(features.calibration,features.live)
    states = dict(closed.totals.states)
    overview = [
        {'label': '当班影厅场次', 'value': len(allocation.jobs)},
        {'label': '已分派', 'value': states.get('已分派', 0)},
        {'label': '候补', 'value': states.get('候补', 0)},
        {'label': '暂停及人工判读', 'value': states.get('暂停', 0) + states.get('人工判读', 0)},
        {'label': '额度结余', 'value': allocation.balance},
    ]
    vectors = {item.key: item for item in features.live}
    row_list = rows_for(allocation, scored, vectors)
    # 合班触达的缺测厅不在成熟训练向量里，用入站拟合期原单补齐特征后再做对照。
    scored_vectors = dossier.train_vectors + features.calibration + features.replay + features.live
    impacts = dossier.joint_impacts(scored_vectors)
    impact_rows = [item.evidence() for item in impacts]
    impact_by_key = {item.key: item for item in impacts}
    for row in row_list:
        impact = impact_by_key[row['key']]
        row['joint_receipt'] = impact.receipt
        row['joint_label'] = None if impact.synthetic_label is None else round(impact.synthetic_label, 4)
        row['base_estimate'] = round(impact.base_estimate, 4)
        row['estimate_delta'] = round(impact.joint_estimate - impact.base_estimate, 4)
    operating_rows = dispatch_service.operating_ledger(row_list)
    overtime = calibration_service.boundary_diagnostics(evaluated, 15)
    sector = calibration_service.sector_replay(evaluated, 15)
    operating_shift = monitor_service.shop_floor_shift(features.train, features.live)
    field_evidence = audit_service.sign_field_evidence(row_list, allocation)
    features_glance = feature_service.feature_evidence(state) + feature_service.measure_review(features)
    weight_rows = [{'量测': key, '取值': value} for key, value in kernel.evidence]
    ignored = [issue.evidence() for issue in intake.issues]
    joint_rows = joint_allocation.joint_evidence(dossier.joint_ledger)
    joint_quarantine = [issue.evidence() for issue in dossier.joint_ledger.quarantined]
    allocation_rows = [item.evidence() for item in dossier.joint_ledger.allocations]
    details = [
        stage_at(0, f'接收 {intake.source_rows} 条，采用 {len(intake.entries)} 条', intake_service.preliminary_evidence(intake), ignored),
        stage_at(1, f'拟合 {len(windows.train)} 条，校准 {len(windows.calibration)} 条，回放 {len(windows.replay)} 条', cohort_service.window_evidence(windows) + cohort_service.readiness_evidence(windows, as_of)),
        stage_at(2, '特征转换版本 ' + state.fingerprint, features_glance),
        stage_at(3, kernel.name, weight_rows + model_service.inspection_rows(kernel, features) + comparison_rows(scored)),
        stage_at(4, f'{fitted_calibration.method} · {performance.status} · {performance.count} 条回放实绩', calibration_service.calibration_evidence(performance) + [overtime] + sector),
        stage_at(5, f'{drift.status} · {len(drift.domain)} 张单据需外推判读', monitor_service.shift_evidence(drift, coverage) + operating_shift),
        stage_at(6, f'本班占用 {allocation.capacity-allocation.balance} / {allocation.capacity} 个工位单位', dispatch_service.action_evidence(allocation) + dispatch_service.operating_group(checked_live, allocation)),
        stage_at(7, f'处置凭证 {closed.stamp} · 额度守恒', audit_service.reconciliation_evidence(closed, dossier.joint_ledger) + field_evidence['执行业务单']),
        stage_at(8, f'采信合班单 {len(dossier.joint_ledger.accepted)} 张，隔离 {len(dossier.joint_ledger.quarantined)} 张，分摊厅 {len(dossier.joint_ledger.allocations)} 个',
                 joint_rows + allocation_rows + [{'核对项': '合班采信对单厅估计的影响', '明细': impact_rows}], joint_quarantine),
    ]
    details[6]['operating_rows'] = operating_rows
    details[6]['operating_title'] = '清场倒排窗口'
    points = [{'label': row['key'], 'value': row['estimate'], 'state': row['state'], 'zone': row['zone'],
               'upper': row['interval'], 'cost': row['cost']} for row in sorted(row_list, key=lambda row: row['key'])]
    def estimate(vector):
        return calibration_service.check_point(model_service.predict_one(kernel, vector), fitted_calibration).estimate

    # Compare interventions against frozen features, model and calibration;
    # scenario estimates never overwrite the base ticket or its decision.
    for row in row_list:
        current = vectors[row['key']]
        row['alternatives'] = feature_service.render_interventions(current, state, estimate)
        row['joint_experiments'] = feature_service.render_joint_experiments(current,state,estimate)
    details[7]['records'].extend(audit_service.site_checklist(row_list))
    details[7]['records'].extend(audit_service.intervention_summary(row_list))
    overview_report = {'capacity' : capacity, 'mode': mode, 'as_of': as_of, 'sample_hash': closed.batch_hash,
              'policy_hash': closed.policy_hash, 'feature_stamp': state.fingerprint,
              'model': kernel.name, 'run_id': closed.stamp, 'object_name': DISPLAY['object_name'],
              'unit': DISPLAY['unit'], 'sections': details, 'flow_counts': list(states.items()),
              'joint_summary': {'receipts': len(dossier.joint_ledger.accepted),
                                'quarantined': len(dossier.joint_ledger.quarantined),
                                'allocated_halls': len(dossier.joint_ledger.allocations),
                                'synthetic_labels': sum(1 for item in dossier.joint_ledger.allocations if item.measured is None)},
              'joint_impacts': impact_rows,
              'measures': {'seats': ('总座数', '席'),
 'filled': ('本场上座', '%'),
 'spill': ('报告污渍点', '处'),
 'minutes': ('片尾结束至下一场', 'min'),
 'bins': ('厅外垃圾桶', '个'),
 'stairs': ('清理阶梯', '级')}, 'metrics': overview, 'performance': replay_metrics(performance), 'rows': row_list, 'series': points}
    return overview_report


def preview(capacity=12, mode='balanced'):
    fixture = open_fixture()
    return execute(fixture['records'], capacity, mode, as_of=fixture['as_of'],
                   joint_receipts=fixture.get('joint_receipts', ()))
