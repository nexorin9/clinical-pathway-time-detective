"""
数据加载器 - CSV/Excel 轨迹读取和标准临床路径加载
从 HIS 导出的 CSV/Excel 文件中读取患者住院轨迹数据
从 JSON/YAML 文件中加载标准临床路径定义
"""

import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import yaml

from .models import (
    ClinicalEvent,
    EventType,
    PathwayNode,
    PatientTrace,
    StandardPathway,
)


# 常见 HIS 导出的列名映射（支持多种命名方式）
COLUMN_MAPPINGS: dict[str, list[str]] = {
    "patient_id": ["patient_id", "患者ID", "patientid", "pid", "病案号", "住院号"],
    "event_type": ["event_type", "事件类型", "eventtype", "类型"],
    "event_name": ["event_name", "event_name", "事件名称", "eventname", "项目名称", "医嘱名称"],
    "department": ["department", "科室", "dept", "department", "所在科室"],
    "timestamp": ["timestamp", "时间", "datetime", "日期时间", "发生时间", "操作时间", "时间戳"],
    "duration": ["duration", "duration_minutes", "持续时间", "时长", "持续分钟数"],
    "diagnosis": ["diagnosis", "诊断", "主诊断", "primary_diagnosis"],
    "doctor": ["doctor", "doctor_name", "医生", "主治医生", "主诊医生"],
    "notes": ["notes", "备注", "notes", "说明"],
    "cost": ["cost", "费用", "price", "金额"],
    "name": ["name", "患者姓名", "patient_name", "姓名"],
    "age": ["age", "年龄", "patient_age"],
    "gender": ["gender", "性别", "patient_gender"],
    "admission_date": ["admission_date", "入院日期", "入院时间", "admission_time"],
    "discharge_date": ["discharge_date", "出院日期", "出院时间", "discharge_time"],
    "primary_diagnosis": ["primary_diagnosis", "主诊断", "主要诊断", "primary_diagnosis"],
}


# 事件类型的中英文映射
EVENT_TYPE_MAPPINGS: dict[str, EventType] = {
    "入院": EventType.ADMISSION,
    "admission": EventType.ADMISSION,
    "手术": EventType.SURGERY,
    "surgery": EventType.SURGERY,
    "用药": EventType.MEDICATION,
    "medication": EventType.MEDICATION,
    "检查": EventType.EXAMINATION,
    "examination": EventType.EXAMINATION,
    "检验": EventType.LAB_TEST,
    "lab_test": EventType.LAB_TEST,
    "化验": EventType.LAB_TEST,
    "影像": EventType.IMAGING,
    "imaging": EventType.IMAGING,
    "出院": EventType.DISCHARGE,
    "discharge": EventType.DISCHARGE,
    "转科": EventType.TRANSFER,
    "transfer": EventType.TRANSFER,
    "会诊": EventType.CONSULTATION,
    "consultation": EventType.CONSULTATION,
    "护理": EventType.NURSING,
    "nursing": EventType.NURSING,
    "其他": EventType.OTHER,
    "other": EventType.OTHER,
}


def _find_column(df_columns: list[str], target_key: str) -> Optional[str]:
    """在 DataFrame 列中查找匹配的目标列名"""
    for col in df_columns:
        col_lower = col.lower().strip()
        # 直接匹配
        if col_lower == target_key.lower():
            return col
        # 模糊匹配映射表中的别名
        if target_key in COLUMN_MAPPINGS:
            for alias in COLUMN_MAPPINGS[target_key]:
                if col_lower == alias.lower().strip():
                    return col
    return None


def _parse_timestamp(value: Any) -> Optional[datetime]:
    """解析时间戳，支持多种格式"""
    if pd.isna(value) or value is None:
        return None

    if isinstance(value, datetime):
        return value

    if isinstance(value, pd.Timestamp):
        return value.to_pydatetime()

    # 尝试多种时间格式
    formats = [
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
        "%Y/%m/%d %H:%M:%S",
        "%Y/%m/%d %H:%M",
        "%Y/%m/%d",
        "%Y年%m月%d日 %H:%M:%S",
        "%Y年%m月%d日 %H:%M",
        "%Y年%m月%d日",
        "%d/%m/%Y %H:%M:%S",
        "%d/%m/%Y %H:%M",
        "%d/%m/%Y",
    ]

    value_str = str(value).strip()
    for fmt in formats:
        try:
            return datetime.strptime(value_str, fmt)
        except ValueError:
            continue

    # 尝试 pandas 解析
    try:
        return pd.to_datetime(value_str).to_pydatetime()
    except Exception:
        pass

    return None


def _parse_event_type(value: Any) -> EventType:
    """解析事件类型"""
    if pd.isna(value) or value is None:
        return EventType.OTHER

    value_str = str(value).strip()

    # 尝试直接映射
    if value_str in EVENT_TYPE_MAPPINGS:
        return EVENT_TYPE_MAPPINGS[value_str]

    # 尝试模糊匹配
    value_lower = value_str.lower()
    for key, et in EVENT_TYPE_MAPPINGS.items():
        if key.lower() in value_lower or value_lower in key.lower():
            return et

    return EventType.OTHER


class CSVTrajectoryLoader:
    """
    CSV 轨迹加载器
    从 HIS 导出的 CSV/Excel 文件中读取患者住院轨迹数据
    """

    def __init__(self, file_path: str):
        """
        初始化加载器

        Args:
            file_path: CSV 或 Excel 文件路径
        """
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

        self._df: Optional[pd.DataFrame] = None
        self._column_map: dict[str, str] = {}

    def _load_data(self) -> pd.DataFrame:
        """加载 CSV/Excel 数据"""
        if self._df is not None:
            return self._df

        suffix = self.file_path.suffix.lower()
        if suffix in [".xlsx", ".xls"]:
            self._df = pd.read_excel(self.file_path)
        elif suffix == ".csv":
            # 尝试不同编码
            for encoding in ["utf-8", "gbk", "gb2312", "utf-8-sig"]:
                try:
                    self._df = pd.read_csv(self.file_path, encoding=encoding)
                    break
                except UnicodeDecodeError:
                    continue
            else:
                # 最后尝试忽略错误
                self._df = pd.read_csv(self.file_path, encoding="utf-8")
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

        # 清理列名空格
        self._df.columns = [str(c).strip() for c in self._df.columns]

        # 删除全空行
        self._df = self._df.dropna(how="all")

        return self._df

    def _build_column_map(self, df: pd.DataFrame) -> dict[str, str]:
        """构建列名映射"""
        column_map = {}
        for target in COLUMN_MAPPINGS.keys():
            found = _find_column(list(df.columns), target)
            if found:
                column_map[target] = found
        return column_map

    def _row_to_event(self, row: pd.Series, column_map: dict[str, str]) -> Optional[ClinicalEvent]:
        """将一行数据转换为 ClinicalEvent"""
        try:
            patient_id_col = column_map.get("patient_id")
            event_name_col = column_map.get("event_name")
            department_col = column_map.get("department")
            timestamp_col = column_map.get("timestamp")

            if not patient_id_col or pd.isna(row.get(patient_id_col)):
                return None
            if not event_name_col:
                event_name_col = column_map.get("event_type")
            if not department_col:
                department_col = column_map.get("department", "")

            event_type_col = column_map.get("event_type")
            if event_type_col:
                event_type = _parse_event_type(row.get(event_type_col))
            else:
                event_type = EventType.OTHER

            timestamp = _parse_timestamp(row.get(timestamp_col)) if timestamp_col else None

            # 解析 duration
            duration = None
            duration_col = column_map.get("duration")
            if duration_col and not pd.isna(row.get(duration_col)):
                try:
                    duration = int(float(row.get(duration_col)))  # type: ignore[arg-type]
                except (ValueError, TypeError):
                    pass

            # 解析 cost
            cost = None
            cost_col = column_map.get("cost")
            if cost_col and not pd.isna(row.get(cost_col)):
                try:
                    cost = float(row.get(cost_col))  # type: ignore[arg-type]
                except (ValueError, TypeError):
                    pass

            event = ClinicalEvent(
                patient_id=str(row.get(patient_id_col)).strip(),
                event_type=event_type,
                event_name=str(row.get(event_name_col) or "其他").strip(),
                department=str(row.get(department_col) or "未知科室").strip(),
                timestamp=timestamp or datetime.now(),
                duration_minutes=duration,
                diagnosis=str(row.get(column_map.get("diagnosis"), "")) if column_map.get("diagnosis") else None,
                doctor=str(row.get(column_map.get("doctor"), "")) if column_map.get("doctor") else None,
                notes=str(row.get(column_map.get("notes"), "")) if column_map.get("notes") else None,
                cost=cost,
            )
            return event
        except Exception:
            return None

    def load(self) -> list[PatientTrace]:
        """
        加载所有患者轨迹

        Returns:
            患者轨迹列表
        """
        df = self._load_data()
        self._column_map = self._build_column_map(df)

        # 按患者ID分组
        patient_id_col = self._column_map.get("patient_id")
        if not patient_id_col:
            # 尝试使用第一列作为患者ID
            if len(df.columns) > 0:
                patient_id_col = df.columns[0]
                self._column_map["patient_id"] = patient_id_col
            else:
                raise ValueError("无法确定患者ID列")

        # 提取患者基本信息
        traces: dict[str, PatientTrace] = {}

        for idx, row in df.iterrows():
            patient_id = str(row.get(patient_id_col, "")).strip()
            if not patient_id or patient_id == "nan":
                continue

            # 获取或创建轨迹
            if patient_id not in traces:
                name_col = self._column_map.get("name")
                age_col = self._column_map.get("age")
                gender_col = self._column_map.get("gender")
                admission_col = self._column_map.get("admission_date")
                discharge_col = self._column_map.get("discharge_date")
                primary_diag_col = self._column_map.get("primary_diagnosis")
                dept_col = self._column_map.get("department")

                trace = PatientTrace(
                    patient_id=patient_id,
                    name=str(row.get(name_col, "")) if name_col and not pd.isna(row.get(name_col)) else None,
                    age=int(row.get(age_col)) if age_col and not pd.isna(row.get(age_col)) else None,  # type: ignore[arg-type]
                    gender=str(row.get(gender_col)) if gender_col and not pd.isna(row.get(gender_col)) else None,
                    admission_date=_parse_timestamp(row.get(admission_col)) if admission_col else None,
                    discharge_date=_parse_timestamp(row.get(discharge_col)) if discharge_col else None,
                    primary_diagnosis=str(row.get(primary_diag_col)) if primary_diag_col and not pd.isna(row.get(primary_diag_col)) else None,
                    department=str(row.get(dept_col)) if dept_col and not pd.isna(row.get(dept_col)) else None,
                )
                traces[patient_id] = trace

            # 转换为事件并添加
            event = self._row_to_event(row, self._column_map)
            if event:
                traces[patient_id].add_event(event)

        return list(traces.values())

    def load_events(self) -> list[ClinicalEvent]:
        """
        加载所有事件（不按患者聚合）

        Returns:
            事件列表
        """
        df = self._load_data()
        self._column_map = self._build_column_map(df)

        events = []
        for idx, row in df.iterrows():
            event = self._row_to_event(row, self._column_map)
            if event:
                events.append(event)

        # 按时间排序
        events.sort(key=lambda e: e.timestamp)
        return events

    def get_column_mapping(self) -> dict[str, str]:
        """获取检测到的列名映射"""
        if not self._column_map:
            df = self._load_data()
            self._column_map = self._build_column_map(df)
        return self._column_map


def load_trajectories_from_csv(file_path: str) -> list[PatientTrace]:
    """
    便捷函数：从 CSV 文件加载患者轨迹

    Args:
        file_path: CSV 文件路径

    Returns:
        患者轨迹列表
    """
    loader = CSVTrajectoryLoader(file_path)
    return loader.load()


def load_trajectories_from_excel(file_path: str) -> list[PatientTrace]:
    """
    便捷函数：从 Excel 文件加载患者轨迹

    Args:
        file_path: Excel 文件路径

    Returns:
        患者轨迹列表
    """
    loader = CSVTrajectoryLoader(file_path)
    return loader.load()


# ============ 标准临床路径加载器 ============


class StandardPathwayLoader:
    """
    标准临床路径加载器
    从 JSON/YAML 文件加载标准临床路径定义
    """

    # 内置标准临床路径
    BUILTIN_PATHWAYS: dict[str, dict] = {
        "acute_appendicitis": {
            "pathway_id": "acute_appendicitis",
            "name": "急性阑尾炎临床路径",
            "disease_code": "K35.9",
            "disease_name": "急性阑尾炎",
            "description": "急性阑尾炎标准临床路径",
            "version": "1.0",
            "nodes": [
                {
                    "node_id": "AA001",
                    "name": "入院",
                    "event_type": "入院",
                    "description": "入院评估完善检查",
                    "sequence_order": 1,
                    "expected_duration_minutes": 120,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "AA002",
                    "name": "实验室检查",
                    "event_type": "检验",
                    "description": "血常规、尿常规、生化检查",
                    "sequence_order": 2,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "AA003",
                    "name": "影像学检查",
                    "event_type": "影像",
                    "description": "腹部超声或CT",
                    "sequence_order": 3,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "AA004",
                    "name": "术前准备",
                    "event_type": "其他",
                    "description": "术前评估、备皮、禁食",
                    "sequence_order": 4,
                    "expected_duration_minutes": 180,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "AA005",
                    "name": "手术治疗",
                    "event_type": "手术",
                    "description": "腹腔镜或开腹阑尾切除术",
                    "sequence_order": 5,
                    "expected_duration_minutes": 90,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "AA006",
                    "name": "术后监测",
                    "event_type": "护理",
                    "description": "术后生命体征监测",
                    "sequence_order": 6,
                    "expected_duration_minutes": 240,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "AA007",
                    "name": "术后用药",
                    "event_type": "用药",
                    "description": "抗生素、止痛药",
                    "sequence_order": 7,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "AA008",
                    "name": "术后检查",
                    "event_type": "检验",
                    "description": "复查血常规",
                    "sequence_order": 8,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": True,
                },
                {
                    "node_id": "AA009",
                    "name": "出院评估",
                    "event_type": "出院",
                    "description": "伤口评估、医嘱交代",
                    "sequence_order": 9,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
            ],
        },
        "cholecystectomy": {
            "pathway_id": "cholecystectomy",
            "name": "胆囊切除术临床路径",
            "disease_code": "K80.2",
            "disease_name": "胆囊结石伴急性胆囊炎",
            "description": "腹腔镜胆囊切除术标准临床路径",
            "version": "1.0",
            "nodes": [
                {
                    "node_id": "CC001",
                    "name": "入院",
                    "event_type": "入院",
                    "description": "入院评估完善检查",
                    "sequence_order": 1,
                    "expected_duration_minutes": 120,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CC002",
                    "name": "实验室检查",
                    "event_type": "检验",
                    "description": "血常规、肝功能、凝血功能",
                    "sequence_order": 2,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "CC003",
                    "name": "影像学检查",
                    "event_type": "影像",
                    "description": "腹部超声、MRCP",
                    "sequence_order": 3,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 180,
                    "is_optional": False,
                },
                {
                    "node_id": "CC004",
                    "name": "术前准备",
                    "event_type": "其他",
                    "description": "术前评估、备皮、禁食",
                    "sequence_order": 4,
                    "expected_duration_minutes": 240,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "CC005",
                    "name": "手术治疗",
                    "event_type": "手术",
                    "description": "腹腔镜胆囊切除术",
                    "sequence_order": 5,
                    "expected_duration_minutes": 120,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CC006",
                    "name": "术后监测",
                    "event_type": "护理",
                    "description": "术后生命体征监测",
                    "sequence_order": 6,
                    "expected_duration_minutes": 360,
                    "allowed_time_window_minutes": 180,
                    "is_optional": False,
                },
                {
                    "node_id": "CC007",
                    "name": "术后用药",
                    "event_type": "用药",
                    "description": "抗生素、护肝药",
                    "sequence_order": 7,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CC008",
                    "name": "出院评估",
                    "event_type": "出院",
                    "description": "伤口评估、饮食指导",
                    "sequence_order": 8,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
            ],
        },
        "cap": {
            "pathway_id": "cap",
            "name": "社区获得性肺炎临床路径",
            "disease_code": "J18.9",
            "disease_name": "社区获得性肺炎",
            "description": "成人社区获得性肺炎标准临床路径",
            "version": "1.0",
            "nodes": [
                {
                    "node_id": "CAP001",
                    "name": "入院",
                    "event_type": "入院",
                    "description": "入院评估、病情分级",
                    "sequence_order": 1,
                    "expected_duration_minutes": 120,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP002",
                    "name": "实验室检查",
                    "event_type": "检验",
                    "description": "血常规、C反应蛋白、降钙素原、血培养",
                    "sequence_order": 2,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP003",
                    "name": "影像学检查",
                    "event_type": "影像",
                    "description": "胸部X线或CT",
                    "sequence_order": 3,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP004",
                    "name": "经验性抗感染",
                    "event_type": "用药",
                    "description": "根据指南选择抗生素",
                    "sequence_order": 4,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP005",
                    "name": "支持治疗",
                    "event_type": "用药",
                    "description": "补液、退热、化痰",
                    "sequence_order": 5,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP006",
                    "name": "病情评估",
                    "event_type": "检查",
                    "description": "呼吸频率、血氧饱和度",
                    "sequence_order": 6,
                    "expected_duration_minutes": 15,
                    "allowed_time_window_minutes": 30,
                    "is_optional": False,
                },
                {
                    "node_id": "CAP007",
                    "name": "复查检查",
                    "event_type": "检验",
                    "description": "复查血常规、炎症指标",
                    "sequence_order": 7,
                    "expected_duration_minutes": 30,
                    "allowed_time_window_minutes": 60,
                    "is_optional": True,
                },
                {
                    "node_id": "CAP008",
                    "name": "出院评估",
                    "event_type": "出院",
                    "description": "症状评估、医嘱交代、口服抗生素",
                    "sequence_order": 8,
                    "expected_duration_minutes": 60,
                    "allowed_time_window_minutes": 120,
                    "is_optional": False,
                },
            ],
        },
    }

    def __init__(self, file_path: Optional[str] = None):
        """
        初始化加载器

        Args:
            file_path: 标准路径文件路径（JSON 或 YAML），如果为 None 则使用内置路径
        """
        self.file_path = Path(file_path) if file_path else None
        if self.file_path and not self.file_path.exists():
            raise FileNotFoundError(f"文件不存在: {file_path}")

    def _load_from_file(self) -> dict:
        """从文件加载路径定义"""
        if not self.file_path:
            raise ValueError("未指定文件路径")

        suffix = self.file_path.suffix.lower()
        if suffix in [".yaml", ".yml"]:
            with open(self.file_path, "r", encoding="utf-8") as f:
                return yaml.safe_load(f)  # type: ignore[no-any-return]
        elif suffix == ".json":
            with open(self.file_path, "r", encoding="utf-8") as f:
                return json.load(f)  # type: ignore[no-any-return]
        else:
            raise ValueError(f"不支持的文件格式: {suffix}")

    def _parse_nodes(self, nodes_data: list[dict]) -> list[PathwayNode]:
        """解析节点数据"""
        nodes = []
        for node_data in nodes_data:
            # 解析事件类型
            event_type_str = node_data.get("event_type", "其他")
            event_type = EVENT_TYPE_MAPPINGS.get(event_type_str, EventType.OTHER)
            if isinstance(event_type_str, str):
                for key, val in EVENT_TYPE_MAPPINGS.items():
                    if key.lower() == event_type_str.lower():
                        event_type = val
                        break

            node = PathwayNode(
                node_id=node_data["node_id"],
                name=node_data["name"],
                event_type=event_type,
                description=node_data.get("description", ""),
                expected_duration_minutes=node_data.get("expected_duration_minutes"),
                is_optional=node_data.get("is_optional", False),
                sequence_order=node_data.get("sequence_order", 0),
                allowed_time_window_minutes=node_data.get("allowed_time_window_minutes"),
            )
            nodes.append(node)
        return nodes

    def _dict_to_pathway(self, data: dict) -> StandardPathway:
        """将字典转换为 StandardPathway"""
        # 解析生效日期
        effective_date = None
        if data.get("effective_date"):
            effective_date = _parse_timestamp(data["effective_date"])

        nodes = self._parse_nodes(data.get("nodes", []))

        pathway = StandardPathway(
            pathway_id=data["pathway_id"],
            name=data["name"],
            disease_code=data.get("disease_code"),
            disease_name=data.get("disease_name", ""),
            description=data.get("description", ""),
            nodes=nodes,
            version=data.get("version", "1.0"),
            effective_date=effective_date,
        )
        return pathway

    def load(self) -> StandardPathway:
        """
        加载标准临床路径

        Returns:
            StandardPathway 对象
        """
        if self.file_path:
            data = self._load_from_file()
        elif self.file_path is None:
            # 使用默认内置路径，需要外部指定
            raise ValueError("请指定 pathway_id 或 file_path")
        else:
            raise ValueError("未指定文件路径或内置路径ID")

        return self._dict_to_pathway(data)

    def load_by_id(self, pathway_id: str) -> StandardPathway:
        """
        加载内置标准临床路径

        Args:
            pathway_id: 内置路径ID (acute_appendicitis, cholecystectomy, cap)

        Returns:
            StandardPathway 对象
        """
        if pathway_id not in self.BUILTIN_PATHWAYS:
            raise ValueError(f"未知的内置路径ID: {pathway_id}")

        data = self.BUILTIN_PATHWAYS[pathway_id]
        return self._dict_to_pathway(data)

    def get_available_pathways(self) -> list[str]:
        """
        获取可用的内置路径ID列表

        Returns:
            路径ID列表
        """
        return list(self.BUILTIN_PATHWAYS.keys())

    def get_available_pathways_info(self) -> list[dict]:
        """
        获取可用的内置路径信息

        Returns:
            路径信息列表
        """
        return [
            {
                "pathway_id": pid,
                "name": data["name"],
                "disease_code": data.get("disease_code"),
                "disease_name": data.get("disease_name"),
            }
            for pid, data in self.BUILTIN_PATHWAYS.items()
        ]


def load_standard_pathway(file_path: str) -> StandardPathway:
    """
    便捷函数：从文件加载标准临床路径

    Args:
        file_path: JSON 或 YAML 文件路径

    Returns:
        StandardPathway 对象
    """
    loader = StandardPathwayLoader(file_path)
    return loader.load()


def get_builtin_pathway(pathway_id: str) -> StandardPathway:
    """
    便捷函数：获取内置标准临床路径

    Args:
        pathway_id: 路径ID (acute_appendicitis, cholecystectomy, cap)

    Returns:
        StandardPathway 对象
    """
    loader = StandardPathwayLoader()
    return loader.load_by_id(pathway_id)
