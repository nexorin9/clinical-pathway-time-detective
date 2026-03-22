"""
多患者统计分析模块
按科室、诊断、时间段等维度聚合偏离统计
"""

from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

from .models import (
    ConformanceResult,
    Deviation,
    DeviationType,
    PatientTrace,
    Severity,
)


@dataclass
class DeviationFrequencyByDepartment:
    """按科室统计的偏离频率"""
    department: str
    total_patients: int
    deviation_count: int
    deviation_rate: float  # 偏离率 = deviation_count / total_patients
    avg_conformance_score: float
    deviation_type_counts: dict[str, int]  # 各偏离类型数量


@dataclass
class DeviationDistributionByDiagnosis:
    """按诊断统计的偏离类型分布"""
    diagnosis: str
    patient_count: int
    deviation_count: int
    deviation_rate: float
    deviation_type_counts: dict[str, int]  # 各偏离类型数量
    severity_counts: dict[str, int]  # 各严重程度数量


@dataclass
class DeviationTrendByPeriod:
    """按时间段统计的偏离趋势"""
    period: str               # 月份 "YYYY-MM" 或季度 "YYYY-QN"
    period_type: str         # "month" 或 "quarter"
    patient_count: int
    deviation_count: int
    deviation_rate: float
    avg_conformance_score: float
    deviation_type_counts: dict[str, int]


@dataclass
class TopDeviatingPatient:
    """高偏离患者"""
    patient_id: str
    conformance_score: float
    deviation_count: int
    deviation_types: list[str]
    primary_diagnosis: Optional[str]
    department: Optional[str]


@dataclass
class AnalyticsSummary:
    """统计分析汇总"""
    total_patients: int
    total_deviations: int
    overall_deviation_rate: float
    avg_conformance_score: float
    by_department: list[DeviationFrequencyByDepartment]
    by_diagnosis: list[DeviationDistributionByDiagnosis]
    by_month: list[DeviationTrendByPeriod]
    by_quarter: list[DeviationTrendByPeriod]
    top_deviating_patients: list[TopDeviatingPatient]

    def to_dict(self) -> dict:
        """转换为字典"""
        return {
            "total_patients": self.total_patients,
            "total_deviations": self.total_deviations,
            "overall_deviation_rate": round(self.overall_deviation_rate, 4),
            "avg_conformance_score": round(self.avg_conformance_score, 2),
            "by_department": [
                {
                    "department": d.department,
                    "total_patients": d.total_patients,
                    "deviation_count": d.deviation_count,
                    "deviation_rate": round(d.deviation_rate, 4),
                    "avg_conformance_score": round(d.avg_conformance_score, 2),
                    "deviation_type_counts": d.deviation_type_counts,
                }
                for d in self.by_department
            ],
            "by_diagnosis": [
                {
                    "diagnosis": d.diagnosis,
                    "patient_count": d.patient_count,
                    "deviation_count": d.deviation_count,
                    "deviation_rate": round(d.deviation_rate, 4),
                    "deviation_type_counts": d.deviation_type_counts,
                    "severity_counts": d.severity_counts,
                }
                for d in self.by_diagnosis
            ],
            "by_month": [
                {
                    "period": t.period,
                    "period_type": t.period_type,
                    "patient_count": t.patient_count,
                    "deviation_count": t.deviation_count,
                    "deviation_rate": round(t.deviation_rate, 4),
                    "avg_conformance_score": round(t.avg_conformance_score, 2),
                    "deviation_type_counts": t.deviation_type_counts,
                }
                for t in self.by_month
            ],
            "by_quarter": [
                {
                    "period": t.period,
                    "period_type": t.period_type,
                    "patient_count": t.patient_count,
                    "deviation_count": t.deviation_count,
                    "deviation_rate": round(t.deviation_rate, 4),
                    "avg_conformance_score": round(t.avg_conformance_score, 2),
                    "deviation_type_counts": t.deviation_type_counts,
                }
                for t in self.by_quarter
            ],
            "top_deviating_patients": [
                {
                    "patient_id": p.patient_id,
                    "conformance_score": round(p.conformance_score, 2),
                    "deviation_count": p.deviation_count,
                    "deviation_types": p.deviation_types,
                    "primary_diagnosis": p.primary_diagnosis,
                    "department": p.department,
                }
                for p in self.top_deviating_patients
            ],
        }


class PatientAnalytics:
    """
    多患者统计分析器
    按科室、诊断、时间段等维度聚合偏离统计
    """

    def __init__(self, traces: list[PatientTrace], results: list[ConformanceResult]):
        """
        初始化分析器

        Args:
            traces: 患者轨迹列表
            results: 合规性检查结果列表
        """
        self.traces = traces
        self.results = results
        self._trace_map = {t.patient_id: t for t in traces}

    def _get_patient_trace(self, patient_id: str) -> Optional[PatientTrace]:
        """根据患者ID获取轨迹"""
        return self._trace_map.get(patient_id)

    def _get_period_month(self, dt: datetime) -> str:
        """获取月份字符串 YYYY-MM"""
        return dt.strftime("%Y-%m")

    def _get_period_quarter(self, dt: datetime) -> str:
        """获取季度字符串 YYYY-QN"""
        quarter = (dt.month - 1) // 3 + 1
        return f"{dt.year}-Q{quarter}"

    def _deviation_type_key(self, dev: Deviation) -> str:
        """获取偏离类型键"""
        if isinstance(dev.deviation_type, DeviationType):
            return dev.deviation_type.value
        return str(dev.deviation_type)

    def _severity_key(self, dev: Deviation) -> str:
        """获取严重程度键"""
        if isinstance(dev.severity, Severity):
            return dev.severity.value
        return str(dev.severity)

    # ---- 按科室聚合偏离频率 ----

    def aggregate_by_department(self) -> list[DeviationFrequencyByDepartment]:
        """
        按科室聚合偏离频率

        Returns:
            DeviationFrequencyByDepartment 列表
        """
        # 收集每个科室的患者和偏离
        dept_data: dict[str, dict] = defaultdict(lambda: {
            "patients": set(),
            "deviations": [],
            "scores": [],
        })

        for result in self.results:
            trace = self._get_patient_trace(result.patient_id)
            dept = trace.department if trace and trace.department else "未知科室"

            dept_data[dept]["patients"].add(result.patient_id)
            dept_data[dept]["deviations"].extend(result.deviations)
            dept_data[dept]["scores"].append(result.conformance_score)

        # 构建统计结果
        stats = []
        for dept, data in sorted(dept_data.items(), key=lambda x: len(x[1]["deviations"]), reverse=True):
            patient_ids = data["patients"]
            deviations = data["deviations"]
            scores = data["scores"]

            # 统计偏离类型
            dev_type_counts: dict[str, int] = defaultdict(int)
            for d in deviations:
                dev_type_counts[self._deviation_type_key(d)] += 1

            stats.append(DeviationFrequencyByDepartment(
                department=dept,
                total_patients=len(patient_ids),
                deviation_count=len(deviations),
                deviation_rate=len(deviations) / len(patient_ids) if patient_ids else 0.0,
                avg_conformance_score=sum(scores) / len(scores) if scores else 100.0,
                deviation_type_counts=dict(dev_type_counts),
            ))

        return stats

    # ---- 按诊断聚合偏离类型分布 ----

    def aggregate_by_diagnosis(self) -> list[DeviationDistributionByDiagnosis]:
        """
        按诊断聚合偏离类型分布

        Returns:
            DeviationDistributionByDiagnosis 列表
        """
        # 收集每个诊断的患者和偏离
        diag_data: dict[str, dict] = defaultdict(lambda: {
            "patients": set(),
            "deviations": [],
        })

        for result in self.results:
            trace = self._get_patient_trace(result.patient_id)
            diag = trace.primary_diagnosis if trace and trace.primary_diagnosis else "未知诊断"

            diag_data[diag]["patients"].add(result.patient_id)
            diag_data[diag]["deviations"].extend(result.deviations)

        # 构建统计结果
        stats = []
        for diag, data in sorted(diag_data.items(), key=lambda x: len(x[1]["deviations"]), reverse=True):
            patient_ids = data["patients"]
            deviations = data["deviations"]

            # 统计偏离类型
            dev_type_counts: dict[str, int] = defaultdict(int)
            # 统计严重程度
            severity_counts: dict[str, int] = defaultdict(int)

            for d in deviations:
                dev_type_counts[self._deviation_type_key(d)] += 1
                severity_counts[self._severity_key(d)] += 1

            stats.append(DeviationDistributionByDiagnosis(
                diagnosis=diag,
                patient_count=len(patient_ids),
                deviation_count=len(deviations),
                deviation_rate=len(deviations) / len(patient_ids) if patient_ids else 0.0,
                deviation_type_counts=dict(dev_type_counts),
                severity_counts=dict(severity_counts),
            ))

        return stats

    # ---- 按时间段分析偏离趋势 ----

    def _collect_period_data(
        self,
        period_func: Callable[[datetime], str],
    ) -> dict[str, dict]:
        """收集时间段数据"""
        period_data: dict[str, dict] = defaultdict(lambda: {
            "patients": set(),
            "deviations": [],
            "scores": [],
        })

        for result in self.results:
            trace = self._get_patient_trace(result.patient_id)
            if not trace or not trace.admission_date:
                continue

            period = period_func(trace.admission_date)
            period_data[period]["patients"].add(result.patient_id)
            period_data[period]["deviations"].extend(result.deviations)
            period_data[period]["scores"].append(result.conformance_score)

        return period_data

    def aggregate_by_month(self) -> list[DeviationTrendByPeriod]:
        """
        按月份分析偏离趋势

        Returns:
            DeviationTrendByPeriod 列表（按时间排序）
        """
        period_data = self._collect_period_data(self._get_period_month)

        stats = []
        for period, data in sorted(period_data.items()):
            patients = data["patients"]
            deviations = data["deviations"]
            scores = data["scores"]

            dev_type_counts: dict[str, int] = defaultdict(int)
            for d in deviations:
                dev_type_counts[self._deviation_type_key(d)] += 1

            stats.append(DeviationTrendByPeriod(
                period=period,
                period_type="month",
                patient_count=len(patients),
                deviation_count=len(deviations),
                deviation_rate=len(deviations) / len(patients) if patients else 0.0,
                avg_conformance_score=sum(scores) / len(scores) if scores else 100.0,
                deviation_type_counts=dict(dev_type_counts),
            ))

        return stats

    def aggregate_by_quarter(self) -> list[DeviationTrendByPeriod]:
        """
        按季度分析偏离趋势

        Returns:
            DeviationTrendByPeriod 列表（按时间排序）
        """
        period_data = self._collect_period_data(self._get_period_quarter)

        stats = []
        for period, data in sorted(period_data.items()):
            patients = data["patients"]
            deviations = data["deviations"]
            scores = data["scores"]

            dev_type_counts: dict[str, int] = defaultdict(int)
            for d in deviations:
                dev_type_counts[self._deviation_type_key(d)] += 1

            stats.append(DeviationTrendByPeriod(
                period=period,
                period_type="quarter",
                patient_count=len(patients),
                deviation_count=len(deviations),
                deviation_rate=len(deviations) / len(patients) if patients else 0.0,
                avg_conformance_score=sum(scores) / len(scores) if scores else 100.0,
                deviation_type_counts=dict(dev_type_counts),
            ))

        return stats

    # ---- Top N 高偏离患者识别 ----

    def get_top_deviating_patients(self, n: int = 10) -> list[TopDeviatingPatient]:
        """
        识别 top N 高偏离患者

        Args:
            n: 返回前 n 个高偏离患者

        Returns:
            TopDeviatingPatient 列表（按偏离数降序）
        """
        patient_deviations: dict[str, list[Deviation]] = defaultdict(list)
        patient_scores: dict[str, float] = {}

        for result in self.results:
            patient_deviations[result.patient_id] = result.deviations
            patient_scores[result.patient_id] = result.conformance_score

        # 只保留有偏离的患者
        patients_with_deviations = [
            pid for pid in patient_scores.keys()
            if patient_deviations[pid]
        ]

        # 按偏离数排序
        sorted_patients = sorted(
            patients_with_deviations,
            key=lambda pid: (
                len(patient_deviations[pid]),
                -patient_scores[pid],
            ),
            reverse=True,
        )[:n]

        top_patients = []
        for patient_id in sorted_patients:
            trace = self._get_patient_trace(patient_id)
            deviations = patient_deviations[patient_id]
            dev_types = list(set(self._deviation_type_key(d) for d in deviations))

            top_patients.append(TopDeviatingPatient(
                patient_id=patient_id,
                conformance_score=patient_scores[patient_id],
                deviation_count=len(deviations),
                deviation_types=dev_types,
                primary_diagnosis=trace.primary_diagnosis if trace else None,
                department=trace.department if trace else None,
            ))

        return top_patients

    # ---- 综合统计分析汇总 ----

    def get_summary(self, top_n: int = 10) -> AnalyticsSummary:
        """
        获取综合统计分析汇总

        Args:
            top_n: 高偏离患者返回前 n 个

        Returns:
            AnalyticsSummary 对象
        """
        total_patients = len(self.results)
        total_deviations = sum(len(r.deviations) for r in self.results)
        avg_score = sum(r.conformance_score for r in self.results) / total_patients if total_patients else 100.0
        patients_with_deviations = sum(1 for r in self.results if r.deviations)

        return AnalyticsSummary(
            total_patients=total_patients,
            total_deviations=total_deviations,
            overall_deviation_rate=patients_with_deviations / total_patients if total_patients else 0.0,
            avg_conformance_score=avg_score,
            by_department=self.aggregate_by_department(),
            by_diagnosis=self.aggregate_by_diagnosis(),
            by_month=self.aggregate_by_month(),
            by_quarter=self.aggregate_by_quarter(),
            top_deviating_patients=self.get_top_deviating_patients(n=top_n),
        )

    def export_json(self, top_n: int = 10) -> dict:
        """
        导出 JSON 格式统计结果

        Args:
            top_n: 高偏离患者返回前 n 个

        Returns:
            JSON 序列化的统计结果
        """
        return self.get_summary(top_n=top_n).to_dict()


def analyze_patients(
    traces: list[PatientTrace],
    results: list[ConformanceResult],
    top_n: int = 10,
) -> dict:
    """
    便捷函数：分析患者统计数据

    Args:
        traces: 患者轨迹列表
        results: 合规性检查结果列表
        top_n: 高偏离患者返回前 n 个

    Returns:
        JSON 格式的统计结果
    """
    analytics = PatientAnalytics(traces, results)
    return analytics.export_json(top_n=top_n)
