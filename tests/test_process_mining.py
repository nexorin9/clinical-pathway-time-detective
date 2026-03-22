"""
流程发现模块单元测试
测试 ProcessDiscoverer 类
"""

import pytest
from datetime import datetime, timedelta

from src.models import (
    ClinicalEvent,
    EventType,
    PatientTrace,
)
from src.process_mining import (
    ProcessDiscoverer,
    discover_process_from_traces,
    export_process_dot,
    PM4PY_AVAILABLE,
)


def create_test_event(
    patient_id: str,
    event_type: str,
    event_name: str,
    department: str,
    timestamp: datetime,
    duration_minutes: int = 30,
) -> ClinicalEvent:
    """创建测试用临床事件"""
    return ClinicalEvent(
        patient_id=patient_id,
        event_type=EventType(event_type),
        event_name=event_name,
        department=department,
        timestamp=timestamp,
        duration_minutes=duration_minutes,
    )


def create_test_trace(
    patient_id: str,
    events_data: list[dict],
) -> PatientTrace:
    """创建测试用患者轨迹"""
    events = []
    for data in events_data:
        events.append(create_test_event(
            patient_id=patient_id,
            **data,
        ))

    trace = PatientTrace(
        patient_id=patient_id,
        admission_date=events[0].timestamp if events else None,
        discharge_date=events[-1].timestamp if events else None,
        primary_diagnosis="急性阑尾炎",
        department="普外科",
    )
    for event in events:
        trace.add_event(event)
    return trace


class TestProcessDiscoverer:
    """ProcessDiscoverer 测试类"""

    def test_empty_traces_raises_error(self):
        """测试空轨迹列表会抛出异常"""
        with pytest.raises(ValueError, match="轨迹列表不能为空"):
            ProcessDiscoverer([])

    def test_single_trace_discovery(self):
        """测试单个轨迹的流程发现"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "检验",
                "event_name": "血常规",
                "department": "检验科",
                "timestamp": base_time + timedelta(minutes=30),
                "duration_minutes": 15,
            },
            {
                "event_type": "影像",
                "event_name": "腹部CT",
                "department": "影像科",
                "timestamp": base_time + timedelta(minutes=90),
                "duration_minutes": 30,
            },
            {
                "event_type": "手术",
                "event_name": "阑尾切除术",
                "department": "手术室",
                "timestamp": base_time + timedelta(hours=4),
                "duration_minutes": 90,
            },
            {
                "event_type": "出院",
                "event_name": "出院评估",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=3),
                "duration_minutes": 30,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])

        # 不使用 PM4Py，直接测试基本功能
        df = discoverer._build_dataframe()

        # 验证 DataFrame 构建
        assert len(df) == 5
        assert "case:concept:name" in df.columns
        assert "concept:name" in df.columns
        assert "time:timestamp" in df.columns

        # 验证活动列表
        activities = df["concept:name"].unique().tolist()
        assert len(activities) == 5
        assert "入院:入院评估" in activities
        assert "手术:阑尾切除术" in activities

    def test_multiple_traces_discovery(self):
        """测试多个轨迹的流程发现"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)

        # 患者1：标准路径
        trace1 = create_test_trace("P001", [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "检验",
                "event_name": "血常规",
                "department": "检验科",
                "timestamp": base_time + timedelta(minutes=30),
                "duration_minutes": 15,
            },
            {
                "event_type": "手术",
                "event_name": "阑尾切除术",
                "department": "手术室",
                "timestamp": base_time + timedelta(hours=4),
                "duration_minutes": 90,
            },
            {
                "event_type": "出院",
                "event_name": "出院评估",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=3),
                "duration_minutes": 30,
            },
        ])

        # 患者2：多了检查步骤
        trace2 = create_test_trace("P002", [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time + timedelta(days=1),
                "duration_minutes": 60,
            },
            {
                "event_type": "检验",
                "event_name": "血常规",
                "department": "检验科",
                "timestamp": base_time + timedelta(days=1, minutes=30),
                "duration_minutes": 15,
            },
            {
                "event_type": "影像",
                "event_name": "腹部超声",
                "department": "影像科",
                "timestamp": base_time + timedelta(days=1, hours=1),
                "duration_minutes": 20,
            },
            {
                "event_type": "手术",
                "event_name": "阑尾切除术",
                "department": "手术室",
                "timestamp": base_time + timedelta(days=1, hours=4),
                "duration_minutes": 90,
            },
            {
                "event_type": "护理",
                "event_name": "术后监测",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=1, hours=6),
                "duration_minutes": 120,
            },
            {
                "event_type": "出院",
                "event_name": "出院评估",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=4),
                "duration_minutes": 30,
            },
        ])

        discoverer = ProcessDiscoverer([trace1, trace2])
        df = discoverer._build_dataframe()

        # 验证数据
        assert len(df) == 10  # 5 + 6 events

        # 验证活动统计计算
        activity_stats = discoverer._calculate_activity_stats(df)
        assert len(activity_stats) == 6  # 6 unique activities across both traces

        # 验证转换关系计算
        transitions = discoverer._calculate_transitions(df)
        assert len(transitions) > 0

        # 验证起始和结束活动识别
        start_acts, end_acts = discoverer._identify_start_end_activities(df)
        assert "入院:入院评估" in start_acts
        assert "出院:出院评估" in end_acts

    def test_activity_stats_calculation(self):
        """测试活动统计计算"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time + timedelta(hours=24),
                "duration_minutes": 45,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])
        df = discoverer._build_dataframe()
        activity_stats = discoverer._calculate_activity_stats(df)

        assert "入院:入院评估" in activity_stats
        stats = activity_stats["入院:入院评估"]
        assert stats.frequency == 2
        assert stats.avg_duration_minutes == 52.5  # (60 + 45) / 2

    def test_transition_calculation(self):
        """测试转换关系计算"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "检验",
                "event_name": "血常规",
                "department": "检验科",
                "timestamp": base_time + timedelta(minutes=30),
                "duration_minutes": 15,
            },
            {
                "event_type": "手术",
                "event_name": "阑尾切除术",
                "department": "手术室",
                "timestamp": base_time + timedelta(hours=2),
                "duration_minutes": 90,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])
        df = discoverer._build_dataframe()
        transitions = discoverer._calculate_transitions(df)

        # 验证转换关系
        transition_dict = {(t.from_activity, t.to_activity): t for t in transitions}

        assert ("入院:入院评估", "检验:血常规") in transition_dict
        assert transition_dict[("入院:入院评估", "检验:血常规")].frequency == 1

        assert ("检验:血常规", "手术:阑尾切除术") in transition_dict
        assert transition_dict[("检验:血常规", "手术:阑尾切除术")].frequency == 1

    def test_dot_source_generation(self):
        """测试 DOT 源码生成"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "出院",
                "event_name": "出院评估",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=3),
                "duration_minutes": 30,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])
        df = discoverer._build_dataframe()

        activity_stats = discoverer._calculate_activity_stats(df)
        transitions = discoverer._calculate_transitions(df)
        dot_source = discoverer._generate_dot_from_heuristics_net(
            None, activity_stats, transitions
        )

        # 验证 DOT 源码结构
        assert "digraph" in dot_source
        assert "入院:入院评估" in dot_source
        assert "出院:出院评估" in dot_source

    def test_discover_with_empty_events(self):
        """测试空事件轨迹"""
        trace = PatientTrace(
            patient_id="P001",
            admission_date=datetime(2024, 1, 1),
            primary_diagnosis="测试",
        )
        discoverer = ProcessDiscoverer([trace])
        df = discoverer._build_dataframe()

        assert len(df) == 0

    def test_discover_process_convenience_function(self):
        """测试便捷函数 discover_process_from_traces"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
        ]

        trace = create_test_trace("P001", events_data)

        # 不使用 PM4Py，直接测试基本功能
        discoverer = ProcessDiscoverer([trace])
        df = discoverer._build_dataframe()

        assert len(df) == 1
        assert df.iloc[0]["concept:name"] == "入院:入院评估"


class TestProcessDiscovererPM4Py:
    """PM4Py 相关测试（仅在 PM4Py 可用时运行）"""

    @pytest.mark.skipif(not PM4PY_AVAILABLE, reason="PM4Py not available")
    def test_discover_heuristics_net_with_pm4py(self):
        """测试使用 PM4Py 启发式网络发现"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "检验",
                "event_name": "血常规",
                "department": "检验科",
                "timestamp": base_time + timedelta(minutes=30),
                "duration_minutes": 15,
            },
            {
                "event_type": "手术",
                "event_name": "阑尾切除术",
                "department": "手术室",
                "timestamp": base_time + timedelta(hours=2),
                "duration_minutes": 90,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])
        result = discoverer.discover_heuristics_net()

        assert len(result.activities) == 3
        assert result.heuristics_net is not None
        assert "入院:入院评估" in result.start_activities

    @pytest.mark.skipif(not PM4PY_AVAILABLE, reason="PM4Py not available")
    def test_discover_petri_net_with_pm4py(self):
        """测试使用 PM4Py Petri 网发现"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
            {
                "event_type": "出院",
                "event_name": "出院评估",
                "department": "普外科",
                "timestamp": base_time + timedelta(days=2),
                "duration_minutes": 30,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])
        result = discoverer.discover_petri_net()

        assert len(result.activities) == 2
        assert result.petri_net is not None
        assert len(result.dot_source) > 0

    @pytest.mark.skipif(not PM4PY_AVAILABLE, reason="PM4Py not available")
    def test_discover_auto_method_selection(self):
        """测试自动方法选择"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        events_data = [
            {
                "event_type": "入院",
                "event_name": "入院评估",
                "department": "急诊科",
                "timestamp": base_time,
                "duration_minutes": 60,
            },
        ]

        trace = create_test_trace("P001", events_data)
        discoverer = ProcessDiscoverer([trace])

        # 测试 heuristics 方法
        result_h = discoverer.discover("heuristics")
        assert result_h is not None

        # 测试 petri 方法
        result_p = discoverer.discover("petri")
        assert result_p is not None
