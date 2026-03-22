"""
测试数据加载器 - CSV/Excel 轨迹读取和标准路径加载
"""

import csv
import json
import os
import tempfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src.loaders import (
    CSVTrajectoryLoader,
    StandardPathwayLoader,
    _find_column,
    _parse_event_type,
    _parse_timestamp,
    load_standard_pathway,
    load_trajectories_from_csv,
    get_builtin_pathway,
)
from src.models import EventType, PatientTrace, PathwayNode, StandardPathway


class TestFindColumn:
    """测试列名查找"""

    def test_exact_match(self):
        columns = ["patient_id", "event_name", "department"]
        assert _find_column(columns, "patient_id") == "patient_id"

    def test_alias_match(self):
        columns = ["患者ID", "事件名称", "科室"]
        assert _find_column(columns, "patient_id") == "患者ID"

    def test_no_match(self):
        columns = ["a", "b", "c"]
        assert _find_column(columns, "patient_id") is None


class TestParseTimestamp:
    """测试时间戳解析"""

    def test_parse_datetime(self):
        dt = datetime(2024, 1, 15, 10, 30, 0)
        assert _parse_timestamp(dt) == dt

    def test_parse_string_standard(self):
        result = _parse_timestamp("2024-01-15 10:30:00")
        assert result == datetime(2024, 1, 15, 10, 30, 0)

    def test_parse_string_date_only(self):
        result = _parse_timestamp("2024-01-15")
        assert result == datetime(2024, 1, 15, 0, 0, 0)

    def test_parse_string_chinese(self):
        result = _parse_timestamp("2024年01月15日 10:30:00")
        assert result == datetime(2024, 1, 15, 10, 30, 0)

    def test_parse_none(self):
        assert _parse_timestamp(None) is None

    def test_parse_nan(self):
        assert _parse_timestamp(float("nan")) is None


class TestParseEventType:
    """测试事件类型解析"""

    def test_parse_chinese(self):
        assert _parse_event_type("入院") == EventType.ADMISSION
        assert _parse_event_type("手术") == EventType.SURGERY
        assert _parse_event_type("用药") == EventType.MEDICATION

    def test_parse_english(self):
        assert _parse_event_type("admission") == EventType.ADMISSION
        assert _parse_event_type("surgery") == EventType.SURGERY

    def test_parse_unknown(self):
        assert _parse_event_type("未知类型") == EventType.OTHER

    def test_parse_none(self):
        assert _parse_event_type(None) == EventType.OTHER


class TestCSVTrajectoryLoader:
    """测试 CSV 轨迹加载器"""

    def _create_temp_csv(self, content: str, suffix: str = ".csv") -> str:
        """创建临时 CSV 文件"""
        fd, path = tempfile.mkstemp(suffix=suffix, text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_load_single_patient(self):
        """测试加载单个患者"""
        csv_content = """patient_id,event_type,event_name,department,timestamp
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,检查,腹部CT,放射科,2024-01-15 10:00:00
P001,手术,胃镜检查,消化内科,2024-01-15 14:00:00
P001,用药,奥美拉唑,消化内科,2024-01-15 15:00:00
P001,出院,出院结算,消化内科,2024-01-17 10:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            traces = loader.load()

            assert len(traces) == 1
            trace = traces[0]
            assert trace.patient_id == "P001"
            assert len(trace.events) == 5
            # 验证事件按时间排序
            assert trace.events[0].event_type == EventType.ADMISSION
            assert trace.events[-1].event_type == EventType.DISCHARGE
        finally:
            os.unlink(path)

    def test_load_multiple_patients(self):
        """测试加载多个患者"""
        csv_content = """patient_id,event_type,event_name,department,timestamp
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,出院,出院结算,消化内科,2024-01-17 10:00:00
P002,入院,入院登记,心内科,2024-01-16 09:00:00
P002,检查,心电图,心内科,2024-01-16 11:00:00
P002,出院,出院结算,心内科,2024-01-18 15:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            traces = loader.load()

            assert len(traces) == 2
            patient_ids = {t.patient_id for t in traces}
            assert patient_ids == {"P001", "P002"}
        finally:
            os.unlink(path)

    def test_load_with_chinese_columns(self):
        """测试中文列名"""
        csv_content = """患者ID,事件类型,事件名称,科室,时间
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,检查,腹部CT,放射科,2024-01-15 10:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            traces = loader.load()

            assert len(traces) == 1
            assert traces[0].patient_id == "P001"
            assert len(traces[0].events) == 2
        finally:
            os.unlink(path)

    def test_load_with_missing_values(self):
        """测试缺失值处理"""
        csv_content = """patient_id,event_type,event_name,department,timestamp,cost
P001,入院,入院登记,消化内科,2024-01-15 08:00:00,
P001,,腹部CT,放射科,2024-01-15 10:00:00,150.5
P001,用药,,消化内科,2024-01-15 15:00:00,
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            traces = loader.load()

            assert len(traces) == 1
            # 有缺失值的行应该被跳过或使用默认值
            events = traces[0].events
            assert all(e.event_name for e in events)
        finally:
            os.unlink(path)

    def test_load_events_only(self):
        """测试仅加载事件"""
        csv_content = """patient_id,event_type,event_name,department,timestamp
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,检查,腹部CT,放射科,2024-01-15 10:00:00
P002,入院,入院登记,心内科,2024-01-16 09:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            events = loader.load_events()

            assert len(events) == 3
            # 验证按时间排序
            assert events[0].timestamp <= events[1].timestamp <= events[2].timestamp
        finally:
            os.unlink(path)

    def test_load_patient_info(self):
        """测试加载患者基本信息"""
        csv_content = """patient_id,name,age,gender,admission_date,discharge_date,primary_diagnosis,department
P001,张三,45,男,2024-01-15,2024-01-17,急性胃炎,消化内科
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,出院,出院结算,消化内科,2024-01-17 10:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            traces = loader.load()

            assert len(traces) == 1
            trace = traces[0]
            assert trace.name == "张三"
            assert trace.age == 45
            assert trace.gender == "男"
            assert trace.primary_diagnosis == "急性胃炎"
        finally:
            os.unlink(path)

    def test_file_not_found(self):
        """测试文件不存在"""
        with pytest.raises(FileNotFoundError):
            CSVTrajectoryLoader("nonexistent.csv")

    def test_get_column_mapping(self):
        """测试获取列名映射"""
        csv_content = """患者ID,事件类型,事件名称,科室,时间
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            loader = CSVTrajectoryLoader(path)
            mapping = loader.get_column_mapping()

            assert "patient_id" in mapping
            assert "event_type" in mapping
            assert "event_name" in mapping
            assert "department" in mapping
            assert "timestamp" in mapping
        finally:
            os.unlink(path)


class TestConvenienceFunctions:
    """测试便捷函数"""

    def _create_temp_csv(self, content: str) -> str:
        """创建临时 CSV 文件"""
        fd, path = tempfile.mkstemp(suffix=".csv", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(content)
        return path

    def test_load_trajectories_from_csv(self):
        """测试便捷加载函数"""
        csv_content = """patient_id,event_type,event_name,department,timestamp
P001,入院,入院登记,消化内科,2024-01-15 08:00:00
P001,出院,出院结算,消化内科,2024-01-17 10:00:00
"""
        path = self._create_temp_csv(csv_content)
        try:
            traces = load_trajectories_from_csv(path)
            assert len(traces) == 1
            assert traces[0].patient_id == "P001"
        finally:
            os.unlink(path)


class TestStandardPathwayLoader:
    """测试标准临床路径加载器"""

    def _create_temp_json(self, content: dict) -> str:
        """创建临时 JSON 文件"""
        fd, path = tempfile.mkstemp(suffix=".json", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(content, f, ensure_ascii=False, indent=2)
        return path

    def _create_temp_yaml(self, content: dict) -> str:
        """创建临时 YAML 文件"""
        fd, path = tempfile.mkstemp(suffix=".yaml", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.dump(content, f, allow_unicode=True, default_flow_style=False)
        return path

    def test_load_builtin_acute_appendicitis(self):
        """测试加载内置急性阑尾炎路径"""
        pathway = get_builtin_pathway("acute_appendicitis")

        assert pathway.pathway_id == "acute_appendicitis"
        assert pathway.name == "急性阑尾炎临床路径"
        assert pathway.disease_code == "K35.9"
        assert len(pathway.nodes) == 9

        # 验证节点顺序
        node_names = [n.name for n in pathway.nodes]
        assert node_names[0] == "入院"
        assert node_names[-1] == "出院评估"

        # 验证第一个节点
        node1 = pathway.nodes[0]
        assert node1.node_id == "AA001"
        assert node1.event_type == EventType.ADMISSION
        assert node1.is_optional is False
        assert node1.expected_duration_minutes == 120

    def test_load_builtin_cholecystectomy(self):
        """测试加载内置胆囊切除术路径"""
        pathway = get_builtin_pathway("cholecystectomy")

        assert pathway.pathway_id == "cholecystectomy"
        assert pathway.name == "胆囊切除术临床路径"
        assert pathway.disease_code == "K80.2"
        assert len(pathway.nodes) == 8

    def test_load_builtin_cap(self):
        """测试加载内置社区获得性肺炎路径"""
        pathway = get_builtin_pathway("cap")

        assert pathway.pathway_id == "cap"
        assert pathway.name == "社区获得性肺炎临床路径"
        assert pathway.disease_code == "J18.9"
        assert len(pathway.nodes) == 8

    def test_load_builtin_invalid_id(self):
        """测试加载无效的内置路径ID"""
        with pytest.raises(ValueError, match="未知的内置路径ID"):
            get_builtin_pathway("invalid_id")

    def test_load_from_json_file(self):
        """测试从 JSON 文件加载"""
        pathway_data = {
            "pathway_id": "test_pathway",
            "name": "测试路径",
            "disease_code": "T00.0",
            "disease_name": "测试疾病",
            "description": "这是一个测试路径",
            "version": "1.0",
            "nodes": [
                {
                    "node_id": "TP001",
                    "name": "入院",
                    "event_type": "入院",
                    "description": "入院评估",
                    "sequence_order": 1,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 30,
                    "is_optional": False,
                },
                {
                    "node_id": "TP002",
                    "name": "检查",
                    "event_type": "检查",
                    "description": "体格检查",
                    "sequence_order": 2,
                    "expected_duration_minutes": 30,
                    "is_optional": True,
                },
            ],
        }
        path = self._create_temp_json(pathway_data)
        try:
            pathway = load_standard_pathway(path)

            assert pathway.pathway_id == "test_pathway"
            assert pathway.name == "测试路径"
            assert pathway.disease_code == "T00.0"
            assert len(pathway.nodes) == 2

            # 验证第一个节点
            node1 = pathway.nodes[0]
            assert node1.node_id == "TP001"
            assert node1.name == "入院"
            assert node1.event_type == EventType.ADMISSION
            assert node1.is_optional is False

            # 验证第二个节点（可选）
            node2 = pathway.nodes[1]
            assert node2.node_id == "TP002"
            assert node2.is_optional is True
        finally:
            os.unlink(path)

    def test_load_from_yaml_file(self):
        """测试从 YAML 文件加载"""
        pathway_data = {
            "pathway_id": "yaml_pathway",
            "name": "YAML测试路径",
            "disease_code": "Y00.0",
            "nodes": [
                {
                    "node_id": "YP001",
                    "name": "入院",
                    "event_type": "入院",
                    "sequence_order": 1,
                },
            ],
        }
        path = self._create_temp_yaml(pathway_data)
        try:
            loader = StandardPathwayLoader(path)
            pathway = loader.load()

            assert pathway.pathway_id == "yaml_pathway"
            assert pathway.name == "YAML测试路径"
            assert len(pathway.nodes) == 1
        finally:
            os.unlink(path)

    def test_load_file_not_found(self):
        """测试文件不存在"""
        with pytest.raises(FileNotFoundError):
            StandardPathwayLoader("nonexistent.json")

    def test_load_unsupported_format(self):
        """测试不支持的文件格式"""
        fd, path = tempfile.mkstemp(suffix=".txt", text=True)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write("dummy content")
        try:
            loader = StandardPathwayLoader(path)
            with pytest.raises(ValueError, match="不支持的文件格式"):
                loader.load()
        finally:
            os.unlink(path)

    def test_get_available_pathways(self):
        """测试获取可用路径列表"""
        loader = StandardPathwayLoader()
        paths = loader.get_available_pathways()

        assert "acute_appendicitis" in paths
        assert "cholecystectomy" in paths
        assert "cap" in paths
        assert len(paths) == 3

    def test_get_available_pathways_info(self):
        """测试获取可用路径信息"""
        loader = StandardPathwayLoader()
        info = loader.get_available_pathways_info()

        assert len(info) == 3
        info_dict = {p["pathway_id"]: p for p in info}

        assert info_dict["acute_appendicitis"]["name"] == "急性阑尾炎临床路径"
        assert info_dict["cholecystectomy"]["disease_code"] == "K80.2"
        assert info_dict["cap"]["disease_name"] == "社区获得性肺炎"

    def test_pathway_node_sequence_order(self):
        """测试节点顺序排序"""
        pathway = get_builtin_pathway("acute_appendicitis")

        # 验证节点按 sequence_order 排序
        for i in range(len(pathway.nodes) - 1):
            assert pathway.nodes[i].sequence_order < pathway.nodes[i + 1].sequence_order

    def test_pathway_get_node_sequence(self):
        """测试获取标准节点序列"""
        pathway = get_builtin_pathway("cap")
        seq = pathway.get_node_sequence()

        assert len(seq) == len(pathway.nodes)
        assert seq[0] == "入院"
        assert "经验性抗感染" in seq

    def test_pathway_get_required_nodes(self):
        """测试获取必需节点"""
        pathway = get_builtin_pathway("cap")
        required = pathway.get_required_nodes()

        # CAP 有 1 个可选节点
        assert len(required) == len(pathway.nodes) - 1
        assert all(not n.is_optional for n in required)

    def test_pathway_find_node_by_id(self):
        """测试根据ID查找节点"""
        pathway = get_builtin_pathway("acute_appendicitis")

        node = pathway.find_node_by_id("AA005")
        assert node is not None
        assert node.name == "手术治疗"
        assert node.event_type == EventType.SURGERY

        # 查找不存在的节点
        assert pathway.find_node_by_id("INVALID") is None

    def test_convenience_get_builtin_pathway(self):
        """测试便捷函数 get_builtin_pathway"""
        pathway = get_builtin_pathway("cholecystectomy")
        assert pathway.pathway_id == "cholecystectomy"


class TestStandardPathwayLoaderNoFile:
    """测试标准路径加载器 - 无文件指定"""

    def test_no_file_raises_error(self):
        """测试未指定文件时抛出错误"""
        loader = StandardPathwayLoader()

        # load() 需要文件路径
        with pytest.raises(ValueError, match="请指定 pathway_id 或 file_path"):
            loader.load()

        # load_by_id() 可以工作
        pathway = loader.load_by_id("cap")
        assert pathway.pathway_id == "cap"
