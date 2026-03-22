"""
数据模型 - 住院轨迹数据结构
定义患者住院轨迹、临床事件、标准路径和偏离的数据模型
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


class EventType(str, Enum):
    """临床事件类型"""
    ADMISSION = "入院"           # 入院
    SURGERY = "手术"            # 手术
    MEDICATION = "用药"         # 用药
    EXAMINATION = "检查"        # 检查
    LAB_TEST = "检验"           # 检验/化验
    IMAGING = "影像"            # 影像检查（X光、CT、MRI等）
    DISCHARGE = "出院"          # 出院
    TRANSFER = "转科"           # 转科
    CONSULTATION = "会诊"       # 会诊
    NURSING = "护理"            # 护理操作
    OTHER = "其他"              # 其他


class DeviationType(str, Enum):
    """偏离类型"""
    SEQUENCE_ERROR = "顺序偏离"     # 次序错误
    MISSING_STEP = "缺失步骤"      # 应做未做
    EXTRA_STEP = "额外步骤"        # 多做或提前做
    TIME_VARIANCE = "时间偏移"     # 时间偏差


class Severity(str, Enum):
    """严重程度"""
    LOW = "轻度"
    MEDIUM = "中度"
    HIGH = "重度"


@dataclass
class ClinicalEvent:
    """
    临床事件 - 表示患者住院期间的一个事件
    """
    patient_id: str                          # 患者ID
    event_type: EventType                    # 事件类型
    event_name: str                         # 事件名称（如"腹部CT"、"阿莫西林"）
    department: str                          # 科室
    timestamp: datetime                      # 事件时间
    duration_minutes: Optional[int] = None  # 持续时间（分钟）
    diagnosis: Optional[str] = None         # 关联诊断
    doctor: Optional[str] = None            # 主治医生
    notes: Optional[str] = None             # 备注
    cost: Optional[float] = None            # 费用

    def __post_init__(self) -> None:
        """数据验证"""
        if not self.patient_id:
            raise ValueError("patient_id 不能为空")
        if not self.event_name:
            raise ValueError("event_name 不能为空")
        if not self.department:
            raise ValueError("department 不能为空")
        if self.timestamp is None:
            raise ValueError("timestamp 不能为空")
        if self.duration_minutes is not None and self.duration_minutes < 0:
            raise ValueError("duration_minutes 不能为负数")
        if self.cost is not None and self.cost < 0:
            raise ValueError("cost 不能为负数")

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "patient_id": self.patient_id,
            "event_type": self.event_type.value if isinstance(self.event_type, EventType) else self.event_type,
            "event_name": self.event_name,
            "department": self.department,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "duration_minutes": self.duration_minutes,
            "diagnosis": self.diagnosis,
            "doctor": self.doctor,
            "notes": self.notes,
            "cost": self.cost,
        }


@dataclass
class PatientTrace:
    """
    患者轨迹 - 记录单个患者完整的住院轨迹
    """
    patient_id: str                                    # 患者ID
    name: Optional[str] = None                        # 患者姓名
    age: Optional[int] = None                         # 年龄
    gender: Optional[str] = None                      # 性别
    admission_date: Optional[datetime] = None         # 入院日期
    discharge_date: Optional[datetime] = None        # 出院日期
    primary_diagnosis: Optional[str] = None           # 主诊断
    secondary_diagnoses: list[str] = field(default_factory=list)  # 次诊断
    events: list[ClinicalEvent] = field(default_factory=list)    # 事件列表
    total_cost: Optional[float] = None               # 总费用
    department: Optional[str] = None                  # 住院科室

    def __post_init__(self) -> None:
        """数据验证"""
        if not self.patient_id:
            raise ValueError("patient_id 不能为空")
        # 按时间排序事件
        self.events = sorted(self.events, key=lambda e: e.timestamp)
        # 验证年龄
        if self.age is not None and (self.age < 0 or self.age > 150):
            raise ValueError("age 必须在 0-150 之间")

    @property
    def length_of_stay(self) -> Optional[int]:
        """住院天数"""
        if self.admission_date and self.discharge_date:
            return (self.discharge_date - self.admission_date).days
        return None

    @property
    def event_count(self) -> int:
        """事件总数"""
        return len(self.events)

    def add_event(self, event: ClinicalEvent) -> None:
        """添加事件"""
        if event.patient_id != self.patient_id:
            raise ValueError("事件的 patient_id 与轨迹不匹配")
        self.events.append(event)
        self.events = sorted(self.events, key=lambda e: e.timestamp)

    def get_events_by_type(self, event_type: EventType) -> list[ClinicalEvent]:
        """按类型获取事件"""
        return [e for e in self.events if e.event_type == event_type]

    def get_event_sequence(self) -> list[str]:
        """获取事件序列（用于流程发现）"""
        return [f"{e.event_type.value}:{e.event_name}" for e in self.events]

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "patient_id": self.patient_id,
            "name": self.name,
            "age": self.age,
            "gender": self.gender,
            "admission_date": self.admission_date.isoformat() if self.admission_date else None,
            "discharge_date": self.discharge_date.isoformat() if self.discharge_date else None,
            "primary_diagnosis": self.primary_diagnosis,
            "secondary_diagnoses": self.secondary_diagnoses,
            "events": [e.to_dict() for e in self.events],
            "total_cost": self.total_cost,
            "department": self.department,
            "length_of_stay": self.length_of_stay,
            "event_count": self.event_count,
        }


@dataclass
class PathwayNode:
    """
    标准路径节点
    """
    node_id: str                      # 节点ID
    name: str                         # 节点名称
    event_type: EventType            # 对应事件类型
    description: str = ""             # 描述
    expected_duration_minutes: Optional[int] = None  # 预期持续时间
    is_optional: bool = False         # 是否为可选节点
    sequence_order: int = 0           # 顺序（1, 2, 3...）
    allowed_time_window_minutes: Optional[int] = None  # 允许的时间窗口


@dataclass
class StandardPathway:
    """
    标准临床路径
    """
    pathway_id: str                           # 路径ID
    name: str                                  # 路径名称
    disease_code: Optional[str] = None       # 疾病编码（ICD-10）
    disease_name: str = ""                    # 疾病名称
    description: str = ""                     # 路径描述
    nodes: list[PathwayNode] = field(default_factory=list)  # 路径节点
    version: str = "1.0"                      # 版本号
    effective_date: Optional[datetime] = None  # 生效日期

    def __post_init__(self) -> None:
        """验证节点顺序"""
        if not self.pathway_id:
            raise ValueError("pathway_id 不能为空")
        if not self.name:
            raise ValueError("name 不能为空")
        # 按顺序排序节点
        self.nodes = sorted(self.nodes, key=lambda n: n.sequence_order)

    def get_node_sequence(self) -> list[str]:
        """获取标准节点序列"""
        return [n.name for n in self.nodes]

    def get_required_nodes(self) -> list[PathwayNode]:
        """获取必需节点（排除可选）"""
        return [n for n in self.nodes if not n.is_optional]

    def find_node_by_id(self, node_id: str) -> Optional[PathwayNode]:
        """根据ID查找节点"""
        for node in self.nodes:
            if node.node_id == node_id:
                return node
        return None

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "pathway_id": self.pathway_id,
            "name": self.name,
            "disease_code": self.disease_code,
            "disease_name": self.disease_name,
            "description": self.description,
            "nodes": [
                {
                    "node_id": n.node_id,
                    "name": n.name,
                    "event_type": n.event_type.value if isinstance(n.event_type, EventType) else n.event_type,
                    "description": n.description,
                    "expected_duration_minutes": n.expected_duration_minutes,
                    "is_optional": n.is_optional,
                    "sequence_order": n.sequence_order,
                    "allowed_time_window_minutes": n.allowed_time_window_minutes,
                }
                for n in self.nodes
            ],
            "version": self.version,
            "effective_date": self.effective_date.isoformat() if self.effective_date else None,
        }


@dataclass
class Deviation:
    """
    偏离记录
    """
    deviation_id: str                         # 偏离ID
    patient_id: str                           # 患者ID
    pathway_id: str                            # 标准路径ID
    deviation_type: DeviationType             # 偏离类型
    severity: Severity = Severity.MEDIUM      # 严重程度
    actual_node: Optional[str] = None        # 实际发生的节点
    expected_node: Optional[str] = None       # 期望的节点
    description: str = ""                     # 偏离描述
    timestamp: Optional[datetime] = None     # 偏离发生时间
    narrative: Optional[str] = None          # LLM生成的叙事

    def __post_init__(self) -> None:
        """数据验证"""
        if not self.deviation_id:
            raise ValueError("deviation_id 不能为空")
        if not self.patient_id:
            raise ValueError("patient_id 不能为空")
        if not self.pathway_id:
            raise ValueError("pathway_id 不能为空")
        if self.severity is None:
            self.severity = Severity.MEDIUM

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "deviation_id": self.deviation_id,
            "patient_id": self.patient_id,
            "pathway_id": self.pathway_id,
            "deviation_type": self.deviation_type.value if isinstance(self.deviation_type, DeviationType) else self.deviation_type,
            "severity": self.severity.value if isinstance(self.severity, Severity) else self.severity,
            "actual_node": self.actual_node,
            "expected_node": self.expected_node,
            "description": self.description,
            "timestamp": self.timestamp.isoformat() if self.timestamp else None,
            "narrative": self.narrative,
        }


@dataclass
class ConformanceResult:
    """
    合规性检查结果
    """
    patient_id: str                           # 患者ID
    pathway_id: str                            # 标准路径ID
    conformance_score: float                  # 合规性得分（0-100）
    deviations: list[Deviation] = field(default_factory=list)  # 偏离列表
    expected_sequence: list[str] = field(default_factory=list)  # 期望序列
    actual_sequence: list[str] = field(default_factory=list)   # 实际序列
    is_compliant: bool = False                # 是否合规（得分>=80）

    def __post_init__(self) -> None:
        """计算是否合规"""
        if self.conformance_score >= 80:
            self.is_compliant = True

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "patient_id": self.patient_id,
            "pathway_id": self.pathway_id,
            "conformance_score": round(self.conformance_score, 2),
            "deviations": [d.to_dict() for d in self.deviations],
            "expected_sequence": self.expected_sequence,
            "actual_sequence": self.actual_sequence,
            "is_compliant": self.is_compliant,
        }
