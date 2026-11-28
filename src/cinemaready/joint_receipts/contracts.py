from dataclasses import dataclass

JOINT_RESULT_MAX = 10000


class JointIssue(ValueError):
    def __init__(self, field: str, code: str):
        super().__init__(f'{field}:{code}')
        self.field = field
        self.code = code


@dataclass(frozen=True, slots=True)
class HallPortion:
    """合班单内一个影厅的分厅读数。"""
    key: str
    measured: float | None

    def evidence(self):
        return {'单号': self.key, '分厅实测': self.measured}


@dataclass(frozen=True, slots=True)
class JointReceipt:
    key: str
    cohort: str
    day: int
    received: int
    revision: int
    result_day: int
    total: float
    observed: bool
    portions: tuple[HallPortion, ...]

    @property
    def measured_keys(self):
        return tuple(part.key for part in self.portions if part.measured is not None)

    @property
    def unmeasured_keys(self):
        return tuple(part.key for part in self.portions if part.measured is None)

    @property
    def measured_sum(self):
        return sum(part.measured for part in self.portions if part.measured is not None)


@dataclass(frozen=True, slots=True)
class JointQuarantine:
    source_row: int
    key: str
    field: str
    code: str

    def evidence(self):
        return {'行号': self.source_row, '合班单号': self.key, '字段': self.field, '原因': self.code}


@dataclass(frozen=True, slots=True)
class AllocatedHall:
    """合班单分摊后单个影厅的采信结果。"""
    key: str
    receipt: str
    measured: float | None
    allocated: float
    weight: float

    def evidence(self):
        return {'单号': self.key, '合班单号': self.receipt, '分厅实测': self.measured,
                '采信耗时': round(self.allocated, 4), '分摊权重': round(self.weight, 6),
                '来源': '分厅实测' if self.measured is not None else '剩余耗时分摊'}


@dataclass(frozen=True, slots=True)
class JointLedger:
    accepted: tuple[JointReceipt, ...]
    quarantined: tuple[JointQuarantine, ...]
    allocations: tuple[AllocatedHall, ...]
    source_rows: int

    def hall_index(self):
        return {item.key: item for item in self.allocations}

    def receipt_index(self):
        index = {}
        for item in self.allocations:
            index.setdefault(item.receipt, []).append(item)
        return index


@dataclass(frozen=True, slots=True)
class JointImpact:
    """合班数据进入训练后，对单厅估计的可追溯影响。"""
    key: str
    receipt: str | None
    cohort: str
    base_estimate: float
    joint_estimate: float
    synthetic_label: float | None

    def evidence(self):
        base = round(self.base_estimate, 4)
        joint = round(self.joint_estimate, 4)
        return {'单号': self.key, '合班单号': self.receipt or '—', '作业区': self.cohort,
                '未含合班估计': base,
                '采信合班后估计': joint,
                '估计变化': round(joint - base, 4),
                '采信合班耗时': None if self.synthetic_label is None else round(self.synthetic_label, 4)}
