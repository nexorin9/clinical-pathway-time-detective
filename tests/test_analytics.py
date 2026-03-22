"""
测试多患者统计分析模块
"""

import uuid
from datetime import datetime, timedelta

import pytest

from src.analytics import (
    PatientAnalytics,
    TopDeviatingPatient,
)
from src.models import (
    ClinicalEvent,
    ConformanceResult,
    Deviation,
    DeviationType,
    EventType,
    PatientTrace,
    Severity,
)


def make_trace(
    patient_id: str,
    department: str = "消化内科",
    diagnosis: str = "急性阑尾炎",
    admission_date: datetime = None,
) -> PatientTrace:
    """创建测试用患者轨迹"""
    if admission_date is None:
        admission_date = datetime(2024, 1, 15)

    trace = PatientTrace(
        patient_id=patient_id,
        name=f"患者{patient_id}",
        age=45,
        gender="男",
        admission_date=admission_date,
        discharge_date=admission_date + timedelta(days=7),
        primary_diagnosis=diagnosis,
        department=department,
    )

    # 添加一些事件
    events = [
        ClinicalEvent(
            patient_id=patient_id,
            event_type=EventType.ADMISSION,
            event_name="入院",
            department=department,
            timestamp=admission_date,
        ),
        ClinicalEvent(
            patient_id=patient_id,
            event_type=EventType.LAB_TEST,
            event_name="血常规",
            department=department,
            timestamp=admission_date + timedelta(hours=2),
        ),
        ClinicalEvent(
            patient_id=patient_id,
            event_type=EventType.IMAGING,
            event_name="腹部CT",
            department=department,
            timestamp=admission_date + timedelta(hours=4),
        ),
        ClinicalEvent(
            patient_id=patient_id,
            event_type=EventType.SURGERY,
            event_name="阑尾切除术",
            department=department,
            timestamp=admission_date + timedelta(days=1),
        ),
        ClinicalEvent(
            patient_id=patient_id,
            event_type=EventType.DISCHARGE,
            event_name="出院",
            department=department,
            timestamp=admission_date + timedelta(days=7),
        ),
    ]

    for event in events:
        trace.add_event(event)

    return trace


def make_result(
    patient_id: str,
    score: float,
    deviations: list[Deviation] = None,
) -> ConformanceResult:
    """创建测试用合规性结果"""
    return ConformanceResult(
        patient_id=patient_id,
        pathway_id="acute_appendicitis",
        conformance_score=score,
        deviations=deviations or [],
        expected_sequence=["入院", "检验", "影像", "手术", "出院"],
        actual_sequence=["入院", "检验", "手术", "出院"],
        is_compliant=score >= 80,
    )


def make_deviation(
    patient_id: str,
    dev_type: DeviationType,
    severity: Severity = Severity.MEDIUM,
) -> Deviation:
    """创建测试用偏离"""
    return Deviation(
        deviation_id=str(uuid.uuid4()),
        patient_id=patient_id,
        pathway_id="acute_appendicitis",
        deviation_type=dev_type,
        severity=severity,
        description=f"测试偏离 - {dev_type.value}",
        timestamp=datetime(2024, 1, 16),
    )


class TestPatientAnalytics:
    """PatientAnalytics 测试"""

    def test_init(self):
        """测试初始化"""
        traces = [make_trace("P001")]
        results = [make_result("P001", 85.0)]

        analytics = PatientAnalytics(traces, results)
        assert len(analytics.traces) == 1
        assert len(analytics.results) == 1

    def test_aggregate_by_department(self):
        """测试按科室聚合偏离频率"""
        traces = [
            make_trace("P001", department="消化内科"),
            make_trace("P002", department="消化内科"),
            make_trace("P003", department="普通外科"),
        ]

        deviations = [
            make_deviation("P001", DeviationType.MISSING_STEP),
            make_deviation("P001", DeviationType.SEQUENCE_ERROR),
            make_deviation("P003", DeviationType.EXTRA_STEP),
        ]

        results = [
            make_result("P001", 60.0, [deviations[0], deviations[1]]),
            make_result("P002", 90.0, []),
            make_result("P003", 70.0, [deviations[2]]),
        ]

        analytics = PatientAnalytics(traces, results)
        dept_stats = analytics.aggregate_by_department()

        assert len(dept_stats) == 2

        # 按偏离数降序排列
        dept_map = {d.department: d for d in dept_stats}
        assert dept_map["消化内科"].total_patients == 2
        assert dept_map["消化内科"].deviation_count == 2
        assert dept_map["普通外科"].total_patients == 1
        assert dept_map["普通外科"].deviation_count == 1

    def test_aggregate_by_diagnosis(self):
        """测试按诊断聚合偏离类型分布"""
        traces = [
            make_trace("P001", diagnosis="急性阑尾炎"),
            make_trace("P002", diagnosis="急性阑尾炎"),
            make_trace("P003", diagnosis="胆囊结石"),
        ]

        deviations = [
            make_deviation("P001", DeviationType.MISSING_STEP, Severity.HIGH),
            make_deviation("P001", DeviationType.SEQUENCE_ERROR, Severity.MEDIUM),
            make_deviation("P003", DeviationType.EXTRA_STEP, Severity.LOW),
        ]

        results = [
            make_result("P001", 60.0, [deviations[0], deviations[1]]),
            make_result("P002", 90.0, []),
            make_result("P003", 70.0, [deviations[2]]),
        ]

        analytics = PatientAnalytics(traces, results)
        diag_stats = analytics.aggregate_by_diagnosis()

        assert len(diag_stats) == 2

        diag_map = {d.diagnosis: d for d in diag_stats}

        # 急性阑尾炎
        assert diag_map["急性阑尾炎"].patient_count == 2
        assert diag_map["急性阑尾炎"].deviation_count == 2
        assert diag_map["急性阑尾炎"].deviation_type_counts.get("缺失步骤") == 1
        assert diag_map["急性阑尾炎"].severity_counts.get("重度") == 1

    def test_aggregate_by_month(self):
        """测试按月份分析偏离趋势"""
        traces = [
            make_trace("P001", admission_date=datetime(2024, 1, 15)),
            make_trace("P002", admission_date=datetime(2024, 1, 20)),
            make_trace("P003", admission_date=datetime(2024, 2, 10)),
        ]

        results = [
            make_result("P001", 60.0, [make_deviation("P001", DeviationType.MISSING_STEP)]),
            make_result("P002", 90.0, []),
            make_result("P003", 70.0, [make_deviation("P003", DeviationType.EXTRA_STEP)]),
        ]

        analytics = PatientAnalytics(traces, results)
        month_stats = analytics.aggregate_by_month()

        assert len(month_stats) == 2

        month_map = {t.period: t for t in month_stats}
        assert month_map["2024-01"].patient_count == 2
        assert month_map["2024-01"].deviation_count == 1
        assert month_map["2024-02"].patient_count == 1
        assert month_map["2024-02"].deviation_count == 1

    def test_aggregate_by_quarter(self):
        """测试按季度分析偏离趋势"""
        traces = [
            make_trace("P001", admission_date=datetime(2024, 1, 15)),
            make_trace("P002", admission_date=datetime(2024, 3, 20)),
            make_trace("P003", admission_date=datetime(2024, 5, 10)),
        ]

        results = [
            make_result("P001", 60.0, [make_deviation("P001", DeviationType.MISSING_STEP)]),
            make_result("P002", 90.0, []),
            make_result("P003", 70.0, [make_deviation("P003", DeviationType.EXTRA_STEP)]),
        ]

        analytics = PatientAnalytics(traces, results)
        quarter_stats = analytics.aggregate_by_quarter()

        assert len(quarter_stats) == 2

        quarter_map = {t.period: t for t in quarter_stats}
        assert quarter_map["2024-Q1"].patient_count == 2
        assert quarter_map["2024-Q1"].deviation_count == 1
        assert quarter_map["2024-Q2"].patient_count == 1
        assert quarter_map["2024-Q2"].deviation_count == 1

    def test_get_top_deviating_patients(self):
        """测试 top N 高偏离患者识别"""
        traces = [
            make_trace("P001"),
            make_trace("P002"),
            make_trace("P003"),
        ]

        deviations_p1 = [
            make_deviation("P001", DeviationType.MISSING_STEP),
            make_deviation("P001", DeviationType.SEQUENCE_ERROR),
            make_deviation("P001", DeviationType.EXTRA_STEP),
        ]
        deviations_p2 = [make_deviation("P002", DeviationType.MISSING_STEP)]
        deviations_p3: list[Deviation] = []

        results = [
            make_result("P001", 40.0, deviations_p1),
            make_result("P002", 70.0, deviations_p2),
            make_result("P003", 90.0, deviations_p3),
        ]

        analytics = PatientAnalytics(traces, results)
        top_patients = analytics.get_top_deviating_patients(n=2)

        assert len(top_patients) == 2
        assert top_patients[0].patient_id == "P001"
        assert top_patients[0].deviation_count == 3
        assert top_patients[1].patient_id == "P002"
        assert top_patients[1].deviation_count == 1

    def test_get_summary(self):
        """测试综合统计分析汇总"""
        traces = [
            make_trace("P001", department="消化内科"),
            make_trace("P002", department="消化内科"),
        ]

        results = [
            make_result("P001", 60.0, [make_deviation("P001", DeviationType.MISSING_STEP)]),
            make_result("P002", 90.0, []),
        ]

        analytics = PatientAnalytics(traces, results)
        summary = analytics.get_summary(top_n=5)

        assert summary.total_patients == 2
        assert summary.total_deviations == 1
        assert len(summary.by_department) == 1
        assert len(summary.top_deviating_patients) == 1
        assert summary.top_deviating_patients[0].patient_id == "P001"

    def test_export_json(self):
        """测试 JSON 格式导出"""
        traces = [make_trace("P001")]
        results = [make_result("P001", 85.0, [])]

        analytics = PatientAnalytics(traces, results)
        json_data = analytics.export_json(top_n=5)

        assert json_data["total_patients"] == 1
        assert json_data["total_deviations"] == 0
        assert "by_department" in json_data
        assert "by_diagnosis" in json_data
        assert "by_month" in json_data
        assert "by_quarter" in json_data
        assert "top_deviating_patients" in json_data

    def test_empty_results(self):
        """测试空结果处理"""
        analytics = PatientAnalytics([], [])
        summary = analytics.get_summary()

        assert summary.total_patients == 0
        assert summary.total_deviations == 0
        assert len(summary.by_department) == 0
        assert len(summary.by_diagnosis) == 0

    def test_unknown_department_diagnosis(self):
        """测试缺失科室/诊断时的处理"""
        # 创建没有 department 和 diagnosis 的轨迹（使用"未知科室"来模拟缺失情况）
        trace = PatientTrace(
            patient_id="P001",
            admission_date=datetime(2024, 1, 15),
            discharge_date=datetime(2024, 1, 20),
            primary_diagnosis=None,  # 模拟缺失诊断
            department="未知科室",    # 模拟缺失科室
        )
        trace.add_event(ClinicalEvent(
            patient_id="P001",
            event_type=EventType.ADMISSION,
            event_name="入院",
            department="未知科室",
            timestamp=datetime(2024, 1, 15),
        ))

        results = [make_result("P001", 70.0, [make_deviation("P001", DeviationType.MISSING_STEP)])]

        analytics = PatientAnalytics([trace], results)
        dept_stats = analytics.aggregate_by_department()
        diag_stats = analytics.aggregate_by_diagnosis()

        # 应该归类为"未知科室"和"未知诊断"
        assert any(d.department == "未知科室" for d in dept_stats)
        assert any(d.diagnosis == "未知诊断" for d in diag_stats)


class TestTopDeviatingPatient:
    """TopDeviatingPatient 数据类测试"""

    def test_creation(self):
        """测试创建"""
        patient = TopDeviatingPatient(
            patient_id="P001",
            conformance_score=45.0,
            deviation_count=3,
            deviation_types=["缺失步骤", "顺序偏离"],
            primary_diagnosis="急性阑尾炎",
            department="消化内科",
        )

        assert patient.patient_id == "P001"
        assert patient.conformance_score == 45.0
        assert patient.deviation_count == 3
        assert len(patient.deviation_types) == 2


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
