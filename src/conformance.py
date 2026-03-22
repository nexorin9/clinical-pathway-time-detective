"""
合规性检查 - 实际路径 vs 标准路径对比
将实际发现的流程与标准临床路径进行合规性检查，识别偏离节点
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from .models import (
    ConformanceResult,
    Deviation,
    DeviationType,
    PatientTrace,
    Severity,
    StandardPathway,
)


# PM4Py imports with fallback handling
try:
    import pm4py
    from pm4py.algo.conformance.tokenreplay import algorithm as token_replay
    PM4PY_AVAILABLE = True
except ImportError:
    PM4PY_AVAILABLE = False


class SequenceAlignmentMethod(str, Enum):
    """序列对齐方法"""
    EXACT = "exact"           # 精确匹配
    FUZZY = "fuzzy"           # 模糊匹配（允许近似节点）
    TYPE_ONLY = "type_only"   # 仅按类型匹配


@dataclass
class AlignmentResult:
    """序列对齐结果"""
    aligned: bool                      # 是否对齐
    alignment_score: float             # 对齐得分 (0-1)
    expected_position: int             # 期望位置
    actual_position: int                # 实际位置
    deviation_type: Optional[DeviationType] = None  # 偏离类型


@dataclass
class ConformanceCheckSummary:
    """合规性检查汇总"""
    total_patients: int                # 总患者数
    compliant_patients: int             # 合规患者数
    non_compliant_patients: int         # 不合规患者数
    avg_conformance_score: float        # 平均合规得分
    deviation_type_counts: dict[str, int]  # 各偏离类型数量
    high_severity_count: int            # 高严重程度偏离数
    medium_severity_count: int          # 中严重程度偏离数
    low_severity_count: int             # 低严重程度偏离数


class ConformanceChecker:
    """
    合规性检查器
    将实际患者路径与标准临床路径进行合规性检查，识别偏离
    """

    def __init__(
        self,
        pathway: StandardPathway,
        alignment_method: SequenceAlignmentMethod = SequenceAlignmentMethod.TYPE_ONLY,
    ):
        """
        初始化合规性检查器

        Args:
            pathway: 标准临床路径
            alignment_method: 序列对齐方法
        """
        if not pathway or not pathway.nodes:
            raise ValueError("标准路径不能为空")

        self.pathway = pathway
        self.alignment_method = alignment_method
        self._required_nodes = pathway.get_required_nodes()
        self._expected_sequence = [n.name for n in self._required_nodes]

    def _normalize_activity_name(self, name: str) -> str:
        """标准化活动名称（去除特殊字符，转小写）"""
        return name.lower().strip().replace(":", "_").replace(" ", "_")

    def _activities_match(self, actual: str, expected: str) -> bool:
        """判断两个活动是否匹配"""
        actual_lower = actual.lower().strip()
        expected_lower = expected.lower().strip()

        # 精确匹配
        if actual_lower == expected_lower:
            return True

        # 模糊匹配：包含关系
        if self.alignment_method in (SequenceAlignmentMethod.FUZZY, SequenceAlignmentMethod.TYPE_ONLY):
            # 例如 "入院:办理入院" 匹配 "入院"
            if expected_lower in actual_lower or actual_lower in expected_lower:
                return True
            # 处理 "类型:名称" 格式与纯名称的比较
            actual_parts = actual.split(":")
            expected_parts = expected.split(":")

            # 事件类型标准名称映射（别名 -> 标准类型）
            TYPE_ALIASES = {
                "入院": ["入院", "入院登记", "入院办理", "admission"],
                "检验": ["检验", "实验室检查", "化验", "血液检查", "尿液检查", "lab"],
                "影像": ["影像", "影像学检查", "CT", "MRI", "X光", "超声", "imaging"],
                "手术": ["手术", "手术治疗", "外科手术", "腹腔镜手术", "surgery"],
                "出院": ["出院", "出院评估", "出院办理", "出院手续", "discharge"],
                "用药": ["用药", "药物治疗", "抗感染", "medication"],
                "护理": ["护理", "术后监测", "生命体征", "nursing"],
                "检查": ["检查", "病情评估", "examination"],
            }

            if len(actual_parts) >= 1 and len(expected_parts) >= 1:
                actual_type = actual_parts[0].strip()
                expected_type = expected_parts[0].strip()

                # 尝试通过别名映射进行类型匹配
                for std_type, aliases in TYPE_ALIASES.items():
                    # expected_type 是别名，找到标准类型
                    if expected_type in aliases:
                        if actual_type == std_type:
                            return True
                    # actual_type 是别名，映射到标准类型比较
                    if actual_type in aliases:
                        if std_type == expected_type or expected_type in aliases:
                            return True

        return False

    def _find_node_in_sequence(self, node_name: str, sequence: list[str], start_pos: int = 0) -> int:
        """
        在序列中查找节点位置

        Args:
            node_name: 节点名称
            sequence: 待搜索序列
            start_pos: 起始搜索位置

        Returns:
            找到的位置，未找到返回 -1
        """
        for i in range(start_pos, len(sequence)):
            if self._activities_match(sequence[i], node_name):
                return i
        return -1

    def _calculate_sequence_deviation_score(
        self,
        actual_sequence: list[str],
        expected_sequence: list[str],
        patient_id: str,
    ) -> tuple[float, list[Deviation]]:
        """
        计算序列偏离得分和偏离列表

        Args:
            actual_sequence: 实际活动序列
            expected_sequence: 期望活动序列
            patient_id: 患者ID

        Returns:
            (偏离得分 0-100, 偏离列表)
        """
        deviations: list[Deviation] = []
        total_nodes = len(expected_sequence)

        if total_nodes == 0:
            return 100.0, []

        # 记录已匹配的期望节点位置
        matched_expected_positions: set[int] = set()

        # 记录已匹配的实际节点（用于检测额外步骤）
        matched_actual_indices: set[int] = set()

        # 1. 检查缺失步骤（应做未做）
        for exp_idx, exp_node in enumerate(expected_sequence):
            # 在实际序列中查找匹配的节点
            actual_idx = self._find_node_in_sequence(exp_node, actual_sequence)

            if actual_idx == -1:
                # 缺失该步骤
                deviation = Deviation(
                    deviation_id=str(uuid.uuid4()),
                    patient_id=patient_id,
                    pathway_id=self.pathway.pathway_id,
                    deviation_type=DeviationType.MISSING_STEP,
                    severity=Severity.MEDIUM,
                    expected_node=exp_node,
                    actual_node=None,
                    description=f"标准路径要求执行 [{exp_node}]，但实际未执行",
                )
                deviations.append(deviation)
            else:
                matched_expected_positions.add(exp_idx)
                matched_actual_indices.add(actual_idx)

        # 2. 检查顺序偏离（次序错误）
        # 对每个实际节点，检查是否有应该更早出现的期望节点在实际位置之后
        # actual_node -> actual position
        actual_pos_map: dict[str, list[int]] = {}
        for i, act in enumerate(actual_sequence):
            if act not in actual_pos_map:
                actual_pos_map[act] = []
            actual_pos_map[act].append(i)

        # 重新分析顺序偏离：按期望顺序检查每个节点
        for exp_idx, exp_node in enumerate(expected_sequence):
            if exp_idx == 0:
                continue

            # 找到该期望节点在实际序列中的位置（从上次匹配位置之后搜索）
            actual_idx = self._find_node_in_sequence(exp_node, actual_sequence, 0)
            if actual_idx == -1:
                continue  # 缺失节点，跳过

            # 检查是否有更早的期望节点在实际位置之后出现（顺序错误）
            for prev_exp_idx in range(exp_idx):
                prev_exp_node = expected_sequence[prev_exp_idx]

                # 检查 prev_exp_node 是否在实际序列中
                prev_actual_pos = -1
                # 通过遍历 actual_sequence 找到匹配的 prev_exp_node
                for act_idx, act_node in enumerate(actual_sequence):
                    if self._activities_match(act_node, prev_exp_node):
                        prev_actual_pos = act_idx
                        break

                if prev_actual_pos == -1:
                    continue  # prev_exp_node 不在实际序列中（缺失）

                if prev_actual_pos > actual_idx:
                    # 顺序错误！prev_exp_node 应在 exp_node 之前，但实际 prev_actual_pos > actual_idx
                    deviation = Deviation(
                        deviation_id=str(uuid.uuid4()),
                        patient_id=patient_id,
                        pathway_id=self.pathway.pathway_id,
                        deviation_type=DeviationType.SEQUENCE_ERROR,
                        severity=Severity.HIGH,
                        expected_node=prev_exp_node,
                        actual_node=exp_node,
                        description=f"[{prev_exp_node}] 应在 [{exp_node}] 之前执行，但实际顺序相反",
                    )
                    # 避免重复添加同一偏离
                    if not any(d.deviation_type == DeviationType.SEQUENCE_ERROR and
                              d.expected_node == prev_exp_node for d in deviations):
                        deviations.append(deviation)

        # 3. 检查额外步骤（多做或提前做）
        for act_idx, act_node in enumerate(actual_sequence):
            if act_idx in matched_actual_indices:
                continue

            # 检查是否匹配任何期望节点（可能是额外步骤）
            is_extra = True
            for exp_node in expected_sequence:
                if self._activities_match(act_node, exp_node):
                    is_extra = False
                    break

            if is_extra:
                deviation = Deviation(
                    deviation_id=str(uuid.uuid4()),
                    patient_id=patient_id,
                    pathway_id=self.pathway.pathway_id,
                    deviation_type=DeviationType.EXTRA_STEP,
                    severity=Severity.LOW,
                    actual_node=act_node,
                    expected_node=None,
                    description=f"实际执行了不在标准路径中的 [{act_node}]",
                )
                deviations.append(deviation)

        # 计算得分
        if total_nodes == 0:
            return 100.0, deviations

        # 扣除缺失、顺序、额外步骤的分数
        missing_count = sum(1 for d in deviations if d.deviation_type == DeviationType.MISSING_STEP)
        sequence_count = sum(1 for d in deviations if d.deviation_type == DeviationType.SEQUENCE_ERROR)
        extra_count = sum(1 for d in deviations if d.deviation_type == DeviationType.EXTRA_STEP)

        # 权重：缺失步骤最重要，顺序错误次之，额外步骤影响较小
        # 按偏差类型数量计算权重，避免因节点数多而惩罚过轻
        score = 100.0
        if missing_count > 0:
            score -= (missing_count / missing_count) * 40      # 缺失步骤扣40%
        if sequence_count > 0:
            score -= (sequence_count / sequence_count) * 35     # 顺序错误每个扣35%
        if extra_count > 0:
            score -= (extra_count / total_nodes) * 15        # 额外步骤扣15%（按总节点比例）
        score = max(0.0, min(100.0, score))

        return score, deviations

    def check_patient(self, trace: PatientTrace) -> ConformanceResult:
        """
        检查单个患者的合规性

        Args:
            trace: 患者轨迹

        Returns:
            ConformanceResult: 合规性检查结果
        """
        actual_sequence = trace.get_event_sequence()
        expected_sequence = self._expected_sequence

        # 计算偏离得分
        score, deviations = self._calculate_sequence_deviation_score(
            actual_sequence, expected_sequence, trace.patient_id
        )

        # 获取偏离发生时间（第一个偏离事件的时间）
        deviation_time = None
        for event in trace.events:
            event_key = f"{event.event_type.value}:{event.event_name}"
            for d in deviations:
                if d.actual_node and self._activities_match(event_key, d.actual_node):
                    deviation_time = event.timestamp
                    break
            if deviation_time:
                break

        for d in deviations:
            if d.timestamp is None:
                d.timestamp = deviation_time

        result = ConformanceResult(
            patient_id=trace.patient_id,
            pathway_id=self.pathway.pathway_id,
            conformance_score=score,
            deviations=deviations,
            expected_sequence=expected_sequence,
            actual_sequence=actual_sequence,
            is_compliant=score >= 80,
        )

        return result

    def check_patients(self, traces: list[PatientTrace]) -> list[ConformanceResult]:
        """
        检查多个患者的合规性

        Args:
            traces: 患者轨迹列表

        Returns:
            ConformanceResult 列表
        """
        return [self.check_patient(trace) for trace in traces]

    def get_summary(self, results: list[ConformanceResult]) -> ConformanceCheckSummary:
        """
        获取合规性检查汇总

        Args:
            results: 合规性检查结果列表

        Returns:
            ConformanceCheckSummary: 汇总信息
        """
        total = len(results)
        if total == 0:
            return ConformanceCheckSummary(
                total_patients=0,
                compliant_patients=0,
                non_compliant_patients=0,
                avg_conformance_score=0.0,
                deviation_type_counts={},
                high_severity_count=0,
                medium_severity_count=0,
                low_severity_count=0,
            )

        compliant = sum(1 for r in results if r.is_compliant)
        non_compliant = total - compliant
        avg_score = sum(r.conformance_score for r in results) / total

        # 统计偏离类型
        dev_type_counts: dict[str, int] = {}
        high_count = 0
        medium_count = 0
        low_count = 0

        for result in results:
            for dev in result.deviations:
                dev_type_key = dev.deviation_type.value if isinstance(dev.deviation_type, DeviationType) else str(dev.deviation_type)
                dev_type_counts[dev_type_key] = dev_type_counts.get(dev_type_key, 0) + 1

                if dev.severity == Severity.HIGH:
                    high_count += 1
                elif dev.severity == Severity.MEDIUM:
                    medium_count += 1
                elif dev.severity == Severity.LOW:
                    low_count += 1

        return ConformanceCheckSummary(
            total_patients=total,
            compliant_patients=compliant,
            non_compliant_patients=non_compliant,
            avg_conformance_score=round(avg_score, 2),
            deviation_type_counts=dev_type_counts,
            high_severity_count=high_count,
            medium_severity_count=medium_count,
            low_severity_count=low_count,
        )

    def export_deviations_json(self, results: list[ConformanceResult]) -> list[dict]:
        """
        导出偏离结果为 JSON 格式

        Args:
            results: 合规性检查结果列表

        Returns:
            JSON 序列化的偏离列表
        """
        all_deviations = []
        for result in results:
            for dev in result.deviations:
                all_deviations.append(dev.to_dict())
        return all_deviations


def check_conformance(
    traces: list[PatientTrace],
    pathway: StandardPathway,
    alignment_method: SequenceAlignmentMethod = SequenceAlignmentMethod.TYPE_ONLY,
) -> list[ConformanceResult]:
    """
    便捷函数：检查患者轨迹与标准路径的合规性

    Args:
        traces: 患者轨迹列表
        pathway: 标准临床路径
        alignment_method: 对齐方法

    Returns:
        ConformanceResult 列表
    """
    checker = ConformanceChecker(pathway, alignment_method)
    return checker.check_patients(traces)
