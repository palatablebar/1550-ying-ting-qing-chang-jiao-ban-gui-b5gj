from collections import defaultdict
from collections.abc import Mapping
from json import dumps
from unicodedata import normalize

from .contracts import JOINT_RESULT_MAX, HallPortion, JointIssue, JointLedger, JointQuarantine, JointReceipt
from ..show_handoffs.service import number


def receipt_fingerprint(raw):
    return dumps(raw, ensure_ascii=False, sort_keys=True, separators=(',', ':'), default=str)


def text_label(form, name):
    field = form.get(name)
    if isinstance(field, str):
        result = normalize('NFKC', field).strip()
        if result and len(result) <= 64 and result.isprintable():
            return result
        raise JointIssue(name, 'TEXT_INVALID')
    raise JointIssue(name, 'TEXT_REQUIRED')


def parse_portions(raw):
    halls = raw.get('halls')
    if not isinstance(halls, list) or not halls:
        raise JointIssue('halls', 'HALLS_REQUIRED')
    portions = []
    seen = set()
    for item in halls:
        if not isinstance(item, Mapping):
            raise JointIssue('halls', 'HALL_OBJECT_REQUIRED')
        key = text_label(item, 'key')
        if key in seen:
            raise JointIssue('halls', 'DUPLICATE_HALL')
        seen.add(key)
        reading = item.get('measured')
        if reading in ('', None):
            measured = None
        else:
            measured = number(reading, 'measured', 0, JOINT_RESULT_MAX, integral=False)
        portions.append(HallPortion(key, measured))
    if len(portions) < 2:
        raise JointIssue('halls', 'JOINT_REQUIRES_MULTIPLE_HALLS')
    return tuple(portions)


def read_receipt(document):
    if not isinstance(document, Mapping):
        raise JointIssue('row', 'OBJECT_REQUIRED')
    key = text_label(document, 'key')
    cohort = text_label(document, 'cohort')
    day = number(document.get('day'), 'day', 0, 3650, integral=True)
    received = number(document.get('received'), 'received', day, 3650, integral=True)
    revision = number(document.get('revision', 1), 'revision', 1, 1000, integral=True)
    result_day = number(document.get('result_day'), 'result_day', day, 3650, integral=True)
    total = number(document.get('total'), 'total', 0, JOINT_RESULT_MAX, integral=False)
    observed = document.get('observed', True)
    if type(observed) is not bool or not observed:
        raise JointIssue('observed', 'INVALID_CENSOR_MARKER')
    cleaner = document.get('cleaner')
    if cleaner is not None:
        if not isinstance(cleaner, str):
            raise JointIssue('cleaner', 'TEXT_INVALID')
        label = normalize('NFKC', cleaner).strip()
        if not label or len(label) > 64 or not label.isprintable():
            raise JointIssue('cleaner', 'TEXT_INVALID')
    portions = parse_portions(document)
    return JointReceipt(key, cohort, day, received, revision, result_day, total, observed, portions)


def load_receipts(batch, as_of):
    if type(as_of) is not int or not 0 <= as_of <= 3650:
        raise ValueError('检查日不在排班日历内')
    rejected = []
    register = defaultdict(list)
    tally = 0
    seen_payloads = set()
    duplicates = 0
    for tally, raw in enumerate(batch, 1):
        try:
            receipt = read_receipt(raw)
            if receipt.received > as_of:
                raise JointIssue('received', 'AFTER_CUTOFF')
        except JointIssue as error:
            ref = str(raw.get('key', ''))[:64] if isinstance(raw, Mapping) else ''
            rejected.append(JointQuarantine(tally, ref, error.field, error.code))
        else:
            # 同批重跑的完全重复回执直接去重，不重复登记也不占隔离名额。
            payload = receipt_fingerprint(raw) if isinstance(raw, Mapping) else str(raw)
            if payload in seen_payloads:
                duplicates += 1
                continue
            seen_payloads.add(payload)
            register[receipt.key].append((tally, receipt))
    selected = []
    for key, rows in register.items():
        ranked = sorted(rows, key=lambda pair: (-pair[1].revision, pair[1].received, pair[0]))
        source_id, latest = ranked[0]
        if any(row.revision == latest.revision and row != latest for _, row in ranked[1:]):
            rejected.extend(JointQuarantine(number, key, 'revision', 'CONFLICTING_REVISION') for number, _ in ranked)
        else:
            selected.append(latest)
            rejected.extend(JointQuarantine(number, key, 'revision',
                                            'REPEATED_REVISION' if entry.revision == latest.revision else 'OLDER_REVISION')
                            for number, entry in ranked[1:])
    accepted = tuple(sorted(selected, key=lambda item: (item.day, item.key)))
    return JointLedger(accepted, tuple(sorted(rejected, key=lambda item: item.source_row)), (),
                       tally - duplicates)


def source_row_map(ledger):
    """合班单号到原始行号的映射（含采信与隔离单）。"""
    row_map = {item.key: item.source_row for item in ledger.quarantined}
    return row_map
