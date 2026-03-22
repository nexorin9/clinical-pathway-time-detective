"""
数据模型单元测试
"""

import uuid
from datetime import datetime, timedelta

import pytest

from src.models import (
    ClinicalEvent,
    ConformanceResult,
    Deviation,
    DeviationType,
    EventType,
    PatientTrace,
    PathwayNode,
    Severity,
    StandardPathway,
)


class TestEventType:
    """事件类型枚举测试"""

    def test_event_type_values(self):
        """测试事件类型枚举值"""
        assert EventType.ADMISSION.value == "入院"
        assert EventType.SURGERY.value == "手术"
        assert EventType.MEDICATION.value == "用药"
        assert EventType.EXAMINATION.value == "检查"
        assert EventType.LAB_TEST.value == "检验"
        assert EventType.IMAGING.value == "影像"
        assert EventType.DISCHARGE.value == "出院"
        assert EventType.TRANSFER.value == "转科"
        assert EventType.CONSULTATION.value == "会诊"
        assert EventType.NURSING.value == "护理"
        assert EventType.OTHER.value == "其他"


class TestDeviationType:
    """偏离类型枚举测试"""

    def test_deviation_type_values(self):
        """测试偏离类型枚举值"""
        assert DeviationType.SEQUENCE_ERROR.value == "顺序偏离"
        assert DeviationType.MISSING_STEP.value == "缺失步骤"
        assert DeviationType.EXTRA_STEP.value == "额外步骤"
        assert DeviationType.TIME_VARIANCE.value == "时间偏移"


class TestSeverity:
    """严重程度枚举测试"""

    def test_severity_values(self):
        """测试严重程度枚举值"""
        assert Severity.LOW.value == "轻度"
        assert Severity.MEDIUM.value == "中度"
        assert Severity.HIGH.value == "重度"


class TestClinicalEvent:
    """临床事件测试"""

    def test_create_valid_event(self):
        """测试创建有效事件"""
        event = ClinicalEvent(
            patient_id="P001",
            event_type=EventType.ADMISSION,
            event_name="入院登记",
            department="消化内科",
            timestamp=datetime(2024, 1, 15, 8, 0),
        )

        assert event.patient_id == "P001"
        assert event.event_type == EventType.ADMISSION
        assert event.event_name == "入院登记"
        assert event.department == "消化内科"
        assert event.timestamp == datetime(2024, 1, 15, 8, 0)
        assert event.duration_minutes is None
        assert event.cost is None

    def test_create_event_with_optional_fields(self):
        """测试创建带可选字段的事件"""
        event = ClinicalEvent(
            patient_id="P001",
            event_type=EventType.SURGERY,
            event_name="胃镜检查",
            department="消化内科",
            timestamp=datetime(2024, 1, 15, 14, 0),
            duration_minutes=30,
            diagnosis="急性胃炎",
            doctor="李医生",
            notes="无特殊情况",
            cost=500.0,
        )

        assert event.duration_minutes == 30
        assert event.diagnosis == "急性胃炎"
        assert event.doctor == "李医生"
        assert event.notes == "无特殊情况"
        assert event.cost == 500.0

    def test_event_validation_empty_patient_id(self):
        """测试事件 patient_id 不能为空"""
        with pytest.raises(ValueError, match="patient_id 不能为空"):
            ClinicalEvent(
                patient_id="",
                event_type=EventType.ADMISSION,
                event_name="入院登记",
                department="消化内科",
                timestamp=datetime(2024, 1, 15, 8, 0),
            )

    def test_event_validation_empty_event_name(self):
        """测试事件 event_name 不能为空"""
        with pytest.raises(ValueError, match="event_name 不能为空"):
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="",
                department="消化内科",
                timestamp=datetime(2024, 1, 15, 8, 0),
            )

    def test_event_validation_empty_department(self):
        """测试事件 department 不能为空"""
        with pytest.raises(ValueError, match="department 不能为空"):
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="入院登记",
                department="",
                timestamp=datetime(2024, 1, 15, 8, 0),
            )

    def test_event_validation_negative_duration(self):
        """测试事件 duration 不能为负"""
        with pytest.raises(ValueError, match="duration_minutes 不能为负数"):
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="入院登记",
                department="消化内科",
                timestamp=datetime(2024, 1, 15, 8, 0),
                duration_minutes=-10,
            )

    def test_event_validation_negative_cost(self):
        """测试事件 cost 不能为负"""
        with pytest.raises(ValueError, match="cost 不能为负数"):
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="入院登记",
                department="消化内科",
                timestamp=datetime(2024, 1, 15, 8, 0),
                cost=-100.0,
            )

    def test_event_to_dict(self):
        """测试事件序列化为字典"""
        event = ClinicalEvent(
            patient_id="P001",
            event_type=EventType.ADMISSION,
            event_name="入院登记",
            department="消化内科",
            timestamp=datetime(2024, 1, 15, 8, 0),
            duration_minutes=30,
            cost=100.0,
        )

        data = event.to_dict()

        assert data["patient_id"] == "P001"
        assert data["event_type"] == "入院"
        assert data["event_name"] == "入院登记"
        assert data["department"] == "消化内科"
        assert "2024-01-15" in data["timestamp"]
        assert data["duration_minutes"] == 30
        assert data["cost"] == 100.0


class TestPatientTrace:
    """患者轨迹测试"""

    def _create_sample_events(self) -> list[ClinicalEvent]:
        """创建示例事件列表"""
        base_time = datetime(2024, 1, 15, 8, 0)
        return [
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="入院登记",
                department="消化内科",
                timestamp=base_time,
            ),
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.LAB_TEST,
                event_name="血液检查",
                department="检验科",
                timestamp=base_time + timedelta(hours=2),
            ),
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.IMAGING,
                event_name="腹部CT",
                department="影像科",
                timestamp=base_time + timedelta(hours=4),
            ),
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.DISCHARGE,
                event_name="出院结算",
                department="消化内科",
                timestamp=base_time + timedelta(days=3),
            ),
        ]

    def test_create_valid_trace(self):
        """测试创建有效轨迹"""
        events = self._create_sample_events()
        trace = PatientTrace(
            patient_id="P001",
            name="张三",
            age=45,
            gender="男",
            admission_date=datetime(2024, 1, 15),
            discharge_date=datetime(2024, 1, 18),
            primary_diagnosis="急性胃炎",
            secondary_diagnoses=["高血压"],
            events=events,
            total_cost=5000.0,
            department="消化内科",
        )

        assert trace.patient_id == "P001"
        assert trace.name == "张三"
        assert trace.age == 45
        assert trace.gender == "男"
        assert trace.primary_diagnosis == "急性胃炎"
        assert len(trace.secondary_diagnoses) == 1
        assert len(trace.events) == 4
        assert trace.total_cost == 5000.0

    def test_trace_validation_empty_patient_id(self):
        """测试轨迹 patient_id 不能为空"""
        with pytest.raises(ValueError, match="patient_id 不能为空"):
            PatientTrace(patient_id="")

    def test_trace_validation_invalid_age(self):
        """测试轨迹年龄验证"""
        with pytest.raises(ValueError, match="age 必须在 0-150 之间"):
            PatientTrace(patient_id="P001", age=-5)

        with pytest.raises(ValueError, match="age 必须在 0-150 之间"):
            PatientTrace(patient_id="P001", age=200)

    def test_trace_events_auto_sorted(self):
        """测试事件自动按时间排序"""
        base_time = datetime(2024, 1, 15, 8, 0)
        # 创建乱序的事件
        events = [
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.DISCHARGE,
                event_name="出院",
                department="消化内科",
                timestamp=base_time + timedelta(days=3),
            ),
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.ADMISSION,
                event_name="入院",
                department="消化内科",
                timestamp=base_time,
            ),
            ClinicalEvent(
                patient_id="P001",
                event_type=EventType.LAB_TEST,
                event_name="检查",
                department="检验科",
                timestamp=base_time + timedelta(hours=2),
            ),
        ]

        trace = PatientTrace(patient_id="P001", events=events)

        # 验证事件按时间排序
        assert trace.events[0].event_type == EventType.ADMISSION
        assert trace.events[1].event_type == EventType.LAB_TEST
        assert trace.events[2].event_type == EventType.DISCHARGE

    def test_trace_length_of_stay(self):
        """测试住院天数计算"""
        trace = PatientTrace(
            patient_id="P001",
            admission_date=datetime(2024, 1, 15),
            discharge_date=datetime(2024, 1, 18),
            events=[],
        )

        assert trace.length_of_stay == 3

    def test_trace_length_of_stay_same_day(self):
        """测试当日出院"""
        trace = PatientTrace(
            patient_id="P001",
            admission_date=datetime(2024, 1, 15),
            discharge_date=datetime(2024, 1, 15),
            events=[],
        )

        assert trace.length_of_stay == 0

    def test_trace_length_of_stay_no_dates(self):
        """测试无日期时返回 None"""
        trace = PatientTrace(patient_id="P001", events=[])

        assert trace.length_of_stay is None

    def test_trace_event_count(self):
        """测试事件计数"""
        events = self._create_sample_events()
        trace = PatientTrace(patient_id="P001", events=events)

        assert trace.event_count == 4

    def test_trace_add_event(self):
        """测试添加事件"""
        events = self._create_sample_events()[:2]
        trace = PatientTrace(patient_id="P001", events=events)

        new_event = ClinicalEvent(
            patient_id="P001",
            event_type=EventType.SURGERY,
            event_name="手术",
            department="消化内科",
            timestamp=datetime(2024, 1, 15, 12, 0),
        )
        trace.add_event(new_event)

        assert trace.event_count == 3

    def test_trace_add_event_wrong_patient(self):
        """测试添加错误患者的事件"""
        events = self._create_sample_events()[:1]
        trace = PatientTrace(patient_id="P001", events=events)

        wrong_event = ClinicalEvent(
            patient_id="P002",  # 不同的患者ID
            event_type=EventType.SURGERY,
            event_name="手术",
            department="消化内科",
            timestamp=datetime(2024, 1, 15, 12, 0),
        )

        with pytest.raises(ValueError, match="patient_id 与轨迹不匹配"):
            trace.add_event(wrong_event)

    def test_trace_get_events_by_type(self):
        """测试按类型获取事件"""
        events = self._create_sample_events()
        trace = PatientTrace(patient_id="P001", events=events)

        lab_events = trace.get_events_by_type(EventType.LAB_TEST)
        assert len(lab_events) == 1
        assert lab_events[0].event_name == "血液检查"

        admission_events = trace.get_events_by_type(EventType.ADMISSION)
        assert len(admission_events) == 1

        imaging_events = trace.get_events_by_type(EventType.IMAGING)
        assert len(imaging_events) == 1

    def test_trace_get_event_sequence(self):
        """测试获取事件序列"""
        events = self._create_sample_events()
        trace = PatientTrace(patient_id="P001", events=events)

        seq = trace.get_event_sequence()

        assert len(seq) == 4
        assert "入院:入院登记" in seq[0]
        assert "检验:血液检查" in seq[1]
        assert "影像:腹部CT" in seq[2]
        assert "出院:出院结算" in seq[3]

    def test_trace_to_dict(self):
        """测试轨迹序列化为字典"""
        events = self._create_sample_events()
        trace = PatientTrace(
            patient_id="P001",
            name="张三",
            age=45,
            gender="男",
            admission_date=datetime(2024, 1, 15),
            discharge_date=datetime(2024, 1, 18),
            primary_diagnosis="急性胃炎",
            events=events,
            department="消化内科",
        )

        data = trace.to_dict()

        assert data["patient_id"] == "P001"
        assert data["name"] == "张三"
        assert data["age"] == 45
        assert data["gender"] == "男"
        assert data["primary_diagnosis"] == "急性胃炎"
        assert data["length_of_stay"] == 3
        assert data["event_count"] == 4
        assert len(data["events"]) == 4


class TestPathwayNode:
    """标准路径节点测试"""

    def test_create_node(self):
        """测试创建节点"""
        node = PathwayNode(
            node_id="N001",
            name="入院",
            event_type=EventType.ADMISSION,
            description="入院评估",
            expected_duration_minutes=120,
            is_optional=False,
            sequence_order=1,
            allowed_time_window_minutes=60,
        )

        assert node.node_id == "N001"
        assert node.name == "入院"
        assert node.event_type == EventType.ADMISSION
        assert node.description == "入院评估"
        assert node.expected_duration_minutes == 120
        assert node.is_optional is False
        assert node.sequence_order == 1
        assert node.allowed_time_window_minutes == 60

    def test_create_optional_node(self):
        """测试创建可选节点"""
        node = PathwayNode(
            node_id="N002",
            name="术后检查",
            event_type=EventType.LAB_TEST,
            is_optional=True,
            sequence_order=8,
        )

        assert node.is_optional is True


class TestStandardPathway:
    """标准临床路径测试"""

    def _create_sample_pathway(self) -> StandardPathway:
        """创建示例路径"""
        nodes = [
            PathwayNode(
                node_id="N001",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
            PathwayNode(
                node_id="N002",
                name="实验室检查",
                event_type=EventType.LAB_TEST,
                sequence_order=2,
            ),
            PathwayNode(
                node_id="N003",
                name="影像学检查",
                event_type=EventType.IMAGING,
                sequence_order=3,
            ),
            PathwayNode(
                node_id="N004",
                name="手术治疗",
                event_type=EventType.SURGERY,
                sequence_order=4,
            ),
            PathwayNode(
                node_id="N005",
                name="出院评估",
                event_type=EventType.DISCHARGE,
                sequence_order=5,
                is_optional=False,
            ),
        ]

        return StandardPathway(
            pathway_id="SP001",
            name="急性阑尾炎临床路径",
            disease_code="K35.9",
            disease_name="急性阑尾炎",
            description="标准临床路径",
            nodes=nodes,
            version="1.0",
        )

    def test_create_valid_pathway(self):
        """测试创建有效路径"""
        pathway = self._create_sample_pathway()

        assert pathway.pathway_id == "SP001"
        assert pathway.name == "急性阑尾炎临床路径"
        assert pathway.disease_code == "K35.9"
        assert pathway.disease_name == "急性阑尾炎"
        assert pathway.version == "1.0"
        assert len(pathway.nodes) == 5

    def test_pathway_validation_empty_id(self):
        """测试路径 pathway_id 不能为空"""
        nodes = [
            PathwayNode(
                node_id="N001",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
        ]

        with pytest.raises(ValueError, match="pathway_id 不能为空"):
            StandardPathway(pathway_id="", name="测试", nodes=nodes)

    def test_pathway_validation_empty_name(self):
        """测试路径 name 不能为空"""
        nodes = [
            PathwayNode(
                node_id="N001",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
        ]

        with pytest.raises(ValueError, match="name 不能为空"):
            StandardPathway(pathway_id="SP001", name="", nodes=nodes)

    def test_pathway_nodes_auto_sorted(self):
        """测试节点自动按顺序排序"""
        nodes = [
            PathwayNode(
                node_id="N003",
                name="出院",
                event_type=EventType.DISCHARGE,
                sequence_order=3,
            ),
            PathwayNode(
                node_id="N001",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
            PathwayNode(
                node_id="N002",
                name="检查",
                event_type=EventType.EXAMINATION,
                sequence_order=2,
            ),
        ]

        pathway = StandardPathway(pathway_id="SP001", name="测试", nodes=nodes)

        assert pathway.nodes[0].node_id == "N001"
        assert pathway.nodes[1].node_id == "N002"
        assert pathway.nodes[2].node_id == "N003"

    def test_pathway_get_node_sequence(self):
        """测试获取节点序列"""
        pathway = self._create_sample_pathway()
        seq = pathway.get_node_sequence()

        assert len(seq) == 5
        assert seq[0] == "入院"
        assert seq[1] == "实验室检查"
        assert seq[2] == "影像学检查"
        assert seq[3] == "手术治疗"
        assert seq[4] == "出院评估"

    def test_pathway_get_required_nodes(self):
        """测试获取必需节点"""
        pathway = self._create_sample_pathway()
        required = pathway.get_required_nodes()

        assert len(required) == 5  # 所有节点都是必需的
        assert all(not n.is_optional for n in required)

    def test_pathway_get_required_nodes_with_optional(self):
        """测试带可选节点的路径"""
        nodes = [
            PathwayNode(
                node_id="N001",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
                is_optional=False,
            ),
            PathwayNode(
                node_id="N002",
                name="可选检查",
                event_type=EventType.EXAMINATION,
                sequence_order=2,
                is_optional=True,
            ),
            PathwayNode(
                node_id="N003",
                name="手术",
                event_type=EventType.SURGERY,
                sequence_order=3,
                is_optional=False,
            ),
        ]

        pathway = StandardPathway(pathway_id="SP001", name="测试", nodes=nodes)
        required = pathway.get_required_nodes()

        assert len(required) == 2
        assert all(not n.is_optional for n in required)

    def test_pathway_find_node_by_id(self):
        """测试根据ID查找节点"""
        pathway = self._create_sample_pathway()

        node = pathway.find_node_by_id("N003")
        assert node is not None
        assert node.name == "影像学检查"
        assert node.event_type == EventType.IMAGING

        # 查找不存在的节点
        assert pathway.find_node_by_id("INVALID") is None

    def test_pathway_to_dict(self):
        """测试路径序列化为字典"""
        pathway = self._create_sample_pathway()
        data = pathway.to_dict()

        assert data["pathway_id"] == "SP001"
        assert data["name"] == "急性阑尾炎临床路径"
        assert data["disease_code"] == "K35.9"
        assert data["disease_name"] == "急性阑尾炎"
        assert len(data["nodes"]) == 5
        assert data["version"] == "1.0"


class TestDeviation:
    """偏离记录测试"""

    def test_create_deviation(self):
        """测试创建偏离记录"""
        deviation = Deviation(
            deviation_id="D001",
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.SEQUENCE_ERROR,
            severity=Severity.HIGH,
            expected_node="用药",
            actual_node="手术",
            description="顺序错误",
            timestamp=datetime(2024, 1, 15, 14, 0),
        )

        assert deviation.deviation_id == "D001"
        assert deviation.patient_id == "P001"
        assert deviation.pathway_id == "SP001"
        assert deviation.deviation_type == DeviationType.SEQUENCE_ERROR
        assert deviation.severity == Severity.HIGH
        assert deviation.expected_node == "用药"
        assert deviation.actual_node == "手术"
        assert deviation.description == "顺序错误"

    def test_deviation_validation_empty_id(self):
        """测试偏离 deviation_id 不能为空"""
        with pytest.raises(ValueError, match="deviation_id 不能为空"):
            Deviation(
                deviation_id="",
                patient_id="P001",
                pathway_id="SP001",
                deviation_type=DeviationType.SEQUENCE_ERROR,
            )

    def test_deviation_validation_empty_patient(self):
        """测试偏离 patient_id 不能为空"""
        with pytest.raises(ValueError, match="patient_id 不能为空"):
            Deviation(
                deviation_id="D001",
                patient_id="",
                pathway_id="SP001",
                deviation_type=DeviationType.SEQUENCE_ERROR,
            )

    def test_deviation_validation_empty_pathway(self):
        """测试偏离 pathway_id 不能为空"""
        with pytest.raises(ValueError, match="pathway_id 不能为空"):
            Deviation(
                deviation_id="D001",
                patient_id="P001",
                pathway_id="",
                deviation_type=DeviationType.SEQUENCE_ERROR,
            )

    def test_deviation_default_severity(self):
        """测试偏离默认严重程度"""
        deviation = Deviation(
            deviation_id="D001",
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.MISSING_STEP,
            # severity 未指定
        )

        assert deviation.severity == Severity.MEDIUM

    def test_deviation_to_dict(self):
        """测试偏离序列化为字典"""
        deviation = Deviation(
            deviation_id="D001",
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.SEQUENCE_ERROR,
            severity=Severity.HIGH,
            expected_node="用药",
            actual_node="手术",
            description="顺序错误",
            timestamp=datetime(2024, 1, 15, 14, 0),
            narrative="LLM生成的叙事",
        )

        data = deviation.to_dict()

        assert data["deviation_id"] == "D001"
        assert data["patient_id"] == "P001"
        assert data["pathway_id"] == "SP001"
        assert data["deviation_type"] == "顺序偏离"
        assert data["severity"] == "重度"
        assert data["expected_node"] == "用药"
        assert data["actual_node"] == "手术"
        assert data["description"] == "顺序错误"
        assert data["narrative"] == "LLM生成的叙事"


class TestConformanceResult:
    """合规性检查结果测试"""

    def test_create_result_compliant(self):
        """测试创建合规结果"""
        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=95.0,
            deviations=[],
            expected_sequence=["入院", "检查", "出院"],
            actual_sequence=["入院", "检查", "出院"],
        )

        assert result.patient_id == "P001"
        assert result.pathway_id == "SP001"
        assert result.conformance_score == 95.0
        assert result.is_compliant is True
        assert len(result.deviations) == 0

    def test_create_result_non_compliant(self):
        """测试创建不合规结果"""
        deviation = Deviation(
            deviation_id="D001",
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.MISSING_STEP,
            severity=Severity.MEDIUM,
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=65.0,
            deviations=[deviation],
            expected_sequence=["入院", "检查", "手术", "出院"],
            actual_sequence=["入院", "检查", "出院"],
        )

        assert result.is_compliant is False
        assert len(result.deviations) == 1

    def test_result_is_compliant_threshold(self):
        """测试合规阈值（80分）"""
        # 刚好80分应该合规
        result80 = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=80.0,
            deviations=[],
            expected_sequence=[],
            actual_sequence=[],
        )
        assert result80.is_compliant is True

        # 79.9分不应该合规
        result79 = ConformanceResult(
            patient_id="P002",
            pathway_id="SP001",
            conformance_score=79.9,
            deviations=[],
            expected_sequence=[],
            actual_sequence=[],
        )
        assert result79.is_compliant is False

    def test_result_to_dict(self):
        """测试结果序列化为字典"""
        deviation = Deviation(
            deviation_id="D001",
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.SEQUENCE_ERROR,
            severity=Severity.HIGH,
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=85.5,
            deviations=[deviation],
            expected_sequence=["入院", "检查"],
            actual_sequence=["入院", "检查"],
        )

        data = result.to_dict()

        assert data["patient_id"] == "P001"
        assert data["pathway_id"] == "SP001"
        assert data["conformance_score"] == 85.5
        assert data["is_compliant"] is True
        assert len(data["deviations"]) == 1
        assert data["expected_sequence"] == ["入院", "检查"]
        assert data["actual_sequence"] == ["入院", "检查"]


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
