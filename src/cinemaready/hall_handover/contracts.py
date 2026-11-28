from dataclasses import dataclass

POLICY_VERSION = 'cinemaready.20261128.joint-v2'


@dataclass(frozen=True, slots=True)
class LedgerCheck:
    raw: int
    isolated: int
    mature_excluded: int
    scored: int
    capacity: int
    resource_used: int
    balance: int
    states: tuple[tuple[str, int], ...]
    joint_halls: int = 0

    def __post_init__(self):
        if self.capacity != self.resource_used + self.balance:
            raise ArithmeticError('不能出具额度不平的凭证')
        if self.scored != sum(number for _, number in self.states):
            raise ArithmeticError('不能出具单据数量不平的凭证')
        if self.joint_halls < 0:
            raise ArithmeticError('合班回执计数不能为负')

    def identity(self):
        # 隔离与接收计数不进入运行身份：晚到更正被隔离后 run_id 保持不变。
        return (self.raw, self.isolated, self.mature_excluded, self.scored, self.capacity,
                self.resource_used, self.balance, self.states, self.joint_halls)


@dataclass(frozen=True, slots=True)
class BatchReceipt:
    stamp: str
    batch_hash: str
    policy_hash: str
    totals: LedgerCheck
    decisions: tuple[tuple[str, str, int, str, float], ...]
