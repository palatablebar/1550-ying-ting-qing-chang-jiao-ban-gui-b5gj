from math import fsum, isfinite

from .contracts import AllocatedHall, JointLedger, JointQuarantine
from ..hall_signature.contracts import FeatureVector
from ..turnover_calendar.contracts import WindowRule


def _quarantine(receipt, field, code, row_map):
    return JointQuarantine(row_map.get(receipt.key, -1), receipt.key, field, code)


def screen_receipts(ledger, intake, windows, as_of, row_map):
    """窗口关窗与分厅实测对账，不合格合班单整单隔离。"""
    accepted = []
    quarantined = list(ledger.quarantined)
    rule = WindowRule.standard(allow_censor=False)
    train_end = rule.train.end
    # 缺分厅实测的影厅没有实绩、不会进入成熟分窗，因此对账以入站原单为准。
    ticket_index = {record.key: record for record in intake.entries}
    window_index = {record.key: record for fold in (windows.train, windows.calibration,
                                                     windows.replay, windows.live) for record in fold}
    for receipt in ledger.accepted:
        # 拟合关窗（含到站与成熟时点）后才可用的合班单不进当期训练。
        if receipt.received >= train_end or receipt.result_day >= train_end:
            quarantined.append(_quarantine(receipt, 'received', 'FIT_WINDOW_CLOSED', row_map))
            continue
        if not (rule.train.begin <= receipt.day < train_end):
            quarantined.append(_quarantine(receipt, 'day', 'OUTSIDE_FIT_WINDOW', row_map))
            continue
        measured_sum = receipt.measured_sum
        if measured_sum > receipt.total + 1e-9:
            quarantined.append(_quarantine(receipt, 'total', 'MEASURED_EXCEEDS_TOTAL', row_map))
            continue
        missing_targets = []
        conflict = False
        for part in receipt.portions:
            ticket = ticket_index.get(part.key)
            if ticket is None:
                quarantined.append(_quarantine(receipt, 'halls', 'HALL_TICKET_UNKNOWN', row_map))
                conflict = True
                break
            if not (rule.train.begin <= ticket.day < train_end):
                quarantined.append(_quarantine(receipt, 'halls', 'HALL_OUTSIDE_FIT_WINDOW', row_map))
                conflict = True
                break
            if part.measured is not None:
                # 校准和回放只认分厅实测：合班分厅读数必须与原单实绩对得上。
                windowed = window_index.get(part.key)
                if windowed is None or windowed.outcome is None or abs(windowed.outcome - part.measured) > 1e-6:
                    quarantined.append(_quarantine(receipt, 'halls', 'HALL_OUTCOME_CONFLICT', row_map))
                    conflict = True
                    break
            else:
                # 原单已报分厅实测却在合班单留空，属于读数矛盾，整单隔离。
                windowed = window_index.get(part.key)
                if windowed is not None and windowed.outcome is not None:
                    quarantined.append(_quarantine(receipt, 'halls', 'HALL_OUTCOME_CONFLICT', row_map))
                    conflict = True
                    break
                missing_targets.append(part.key)
        if conflict:
            continue
        if not missing_targets:
            # 全测齐仍对不上总耗时即隔离。
            if abs(measured_sum - receipt.total) > 1e-6:
                quarantined.append(_quarantine(receipt, 'total', 'FULLY_MEASURED_MISMATCH', row_map))
                continue
        elif receipt.total - measured_sum <= 1e-9:
            # 还有未测厅却没有剩余耗时可分，数据自相矛盾，整单隔离。
            quarantined.append(_quarantine(receipt, 'total', 'NO_REMAINDER_FOR_UNMEASURED', row_map))
            continue
        accepted.append(receipt)
    return tuple(sorted(accepted, key=lambda item: (item.day, item.key))), \
        tuple(sorted(quarantined, key=lambda item: (item.source_row, item.key, item.code)))


def allocate_remainder(receipt, weights):
    """实测厅锁定实测值，剩余耗时按冻结基模权重分给未测厅。"""
    remainder = receipt.total - receipt.measured_sum
    unmeasured = receipt.unmeasured_keys
    if not unmeasured:
        return ()
    selected = [(key, max(weights.get(key, 0.0), 0.0)) for key in unmeasured]
    weight_sum = fsum(weight for _, weight in selected)
    if not isfinite(weight_sum) or weight_sum <= 0:
        selected = [(key, 1.0) for key, _ in selected]
        weight_sum = float(len(selected))
    allocations = []
    running = 0.0
    for position, (key, weight) in enumerate(selected):
        share = weight / weight_sum
        if position == len(selected) - 1:
            amount = remainder - running
        else:
            amount = remainder * share
            running += amount
        allocations.append(AllocatedHall(key, receipt.key, None, amount, share))
    return tuple(allocations)


def build_ledger(ledger, intake, windows, train_tickets, reference, base_fit, as_of, row_map):
    from ..cleanup_trend.trend_model import score_kernel
    from ..hall_signature.service import transform_all

    screened, screened_quarantined = screen_receipts(ledger, intake, windows, as_of, row_map)
    quarantined = list(screened_quarantined)
    # 缺实绩的厅不进成熟分窗，但特征变换不依赖实绩，用入站拟合期原单补出向量。
    train_vectors = transform_all(train_tickets, reference)
    vector_index = {vector.key: vector for vector in train_vectors}
    weights = {}
    for vector in train_vectors:
        score, _ = score_kernel(base_fit.parameters, vector)
        weights[vector.key] = max(score, 1e-6)
    allocations = []
    claimed = set()
    accepted = []
    for receipt in screened:
        hall_keys = [part.key for part in receipt.portions]
        # 同批内同一影厅只能被采信一次，抢工时的回执整单隔离，不影响其余回执。
        if any(key in claimed for key in hall_keys):
            quarantined.append(JointQuarantine(row_map.get(receipt.key, -1), receipt.key, 'halls',
                                               'HALL_CLAIMED_TWICE'))
            continue
        if any(part.measured is None and part.key not in vector_index for part in receipt.portions):
            quarantined.append(JointQuarantine(row_map.get(receipt.key, -1), receipt.key, 'halls',
                                               'HALL_TICKET_UNKNOWN'))
            continue
        for part in receipt.portions:
            if part.measured is not None:
                claimed.add(part.key)
                allocations.append(AllocatedHall(part.key, receipt.key, part.measured, part.measured, 1.0))
        for item in allocate_remainder(receipt, weights):
            claimed.add(item.key)
            allocations.append(item)
        accepted.append(receipt)
    allocations.sort(key=lambda item: item.key)
    quarantined.sort(key=lambda item: (item.source_row, item.key, item.code))
    return JointLedger(tuple(accepted), tuple(quarantined), tuple(allocations), ledger.source_rows)


def synthetic_training_vectors(base_vectors, ledger):
    """仅对缺分厅实测的影厅生成合班标签；实测厅不重复用工时。"""
    hall_index = ledger.hall_index()
    enriched = []
    for vector in base_vectors:
        item = hall_index.get(vector.key)
        if item is not None and item.measured is None:
            enriched.append(FeatureVector(vector.key, vector.cohort, vector.day, vector.values,
                                          vector.factors, vector.missing, vector.excursions,
                                          item.allocated, True, vector.input_values))
    return tuple(enriched)


def joint_evidence(ledger):
    rows = [{'合班单号': receipt.key, '作业区': receipt.cohort, '工日': receipt.day,
             '到站日': receipt.received, '版次': receipt.revision, '总耗时': receipt.total,
             '分厅实测数': len(receipt.measured_keys), '待分摊厅': len(receipt.unmeasured_keys),
             '实测小计': round(receipt.measured_sum, 4),
             '剩余耗时': round(receipt.total - receipt.measured_sum, 4)}
            for receipt in ledger.accepted]
    return rows
