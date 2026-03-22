"""
异常轨迹检测 - 使用统计方法检测与主流路径显著不同的边缘轨迹
使用 PM4Py Outrider 算法检测异常轨迹
"""

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Optional

import pandas as pd

from .models import PatientTrace


# PM4Py imports with fallback handling
try:
    import pm4py
    from pm4py.objects.conversion.log import converter as log_converter
    PM4PY_AVAILABLE = True
    # Try to import Outrider algorithm (available in PM4Py 2.7+)
    try:
        from pm4py.algo.anomaly_detection import algorithm as anomaly_detection
        OUTRIDER_AVAILABLE = True
    except ImportError:
        OUTRIDER_AVAILABLE = False
except ImportError:
    PM4PY_AVAILABLE = False
    OUTRIDER_AVAILABLE = False
    anomaly_detection = None


class AnomalyType(str, Enum):
    """异常类型"""
    SEQUENCE_ANOMALY = "序列异常"       # 序列与主流显著不同
    TIME_ANOMALY = "时间异常"           # 时间分布异常
    FREQUENCY_ANOMALY = "频率异常"       # 活动频率异常
    STRUCTURAL_ANOMALY = "结构异常"      # 结构异常（罕见路径）


@dataclass
class AnomalyScore:
    """异常得分"""
    patient_id: str                           # 患者ID
    anomaly_score: float                       # 综合异常得分 (0-1, 越高越异常)
    is_anomaly: bool                          # 是否判定为异常
    anomaly_types: list[AnomalyType]           # 异常类型列表
    reasons: list[str]                         # 异常原因描述
    deviation_from_mainstream: float           # 与主流路径的偏离程度
    percentile_rank: float                    # 百分位排名 (0-100)
    details: dict = field(default_factory=dict)  # 详细异常信息


@dataclass
class AnomalySummary:
    """异常检测汇总"""
    total_patients: int                       # 总患者数
    anomaly_count: int                         # 异常轨迹数
    anomaly_rate: float                        # 异常率 (0-1)
    avg_anomaly_score: float                  # 平均异常得分
    anomaly_type_counts: dict[str, int]        # 各异常类型数量
    high_risk_anomalies: int                   # 高风险异常数（得分>0.8）


class AnomalyDetector:
    """
    异常轨迹检测器
    使用统计方法检测与主流路径显著不同的边缘轨迹
    """

    def __init__(
        self,
        traces: list[PatientTrace],
        threshold: float = 0.5,
        method: str = "outrider",
    ):
        """
        初始化异常检测器

        Args:
            traces: 患者轨迹列表
            threshold: 异常判定阈值 (0-1)，高于此值判定为异常
            method: 检测方法，"outrider" 或 "statistical"
        """
        if not traces:
            raise ValueError("轨迹列表不能为空")

        self.traces = traces
        self.threshold = threshold
        self.method = method
        self._df: Optional[pd.DataFrame] = None

    def _build_dataframe(self) -> pd.DataFrame:
        """将患者轨迹转换为 DataFrame 格式"""
        if self._df is not None:
            return self._df

        rows = []
        for trace in self.traces:
            for event in trace.events:
                rows.append({
                    "case:concept:name": trace.patient_id,
                    "concept:name": f"{event.event_type.value}:{event.event_name}",
                    "time:timestamp": event.timestamp,
                    "duration:minutes": event.duration_minutes or 0,
                    "department": event.department,
                    "event_type": event.event_type.value,
                    "event_name": event.event_name,
                })

        self._df = pd.DataFrame(rows)
        return self._df

    def _build_pm4py_log(self) -> Any:
        """构建 PM4Py 事件日志"""
        if not PM4PY_AVAILABLE:
            raise ImportError("PM4Py 未安装，请运行: pip install pm4py")

        df = self._build_dataframe()
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"])
        df = df.sort_values(["case:concept:name", "time:timestamp"])

        log = pm4py.convert_to_event_log(df)
        return log

    def _detect_outrider_anomalies(self) -> list[AnomalyScore]:
        """
        使用 Outrider 算法检测异常轨迹

        Returns:
            list[AnomalyScore]: 每个患者的异常得分列表
        """
        if not OUTRIDER_AVAILABLE:
            # Fallback to statistical method if Outrider not available
            return self._detect_statistical_anomalies()

        df = self._build_dataframe()

        try:
            # 使用 PM4Py Outrider 算法
            # Outrider 算法需要 event log 和 case ID
            log = self._build_pm4py_log()

            # 调用 Outrider 算法
            anomalies = anomaly_detection.apply_outrider(
                log,
                case_id_key="case:concept:name",
                activity_key="concept:name",
                timestamp_key="time:timestamp",
            )

            # 解析 Outrider 结果
            return self._parse_outrider_results(anomalies)

        except Exception as e:
            # 如果 Outrider 算法失败，回退到统计方法
            return self._detect_statistical_anomalies()

    def _parse_outrider_results(self, anomalies: dict) -> list[AnomalyScore]:
        """
        解析 Outrider 算法结果

        Args:
            anomalies: Outrider 算法返回的异常结果

        Returns:
            list[AnomalyScore]: 异常得分列表
        """
        results = []

        # 获取所有患者ID
        patient_ids = set(t.patient_id for t in self.traces)

        for patient_id in patient_ids:
            # 尝试从 anomalies 中获取该患者的异常信息
            anomaly_info = anomalies.get(patient_id, {})
            score = anomaly_info.get("score", 0.0)
            is_anomaly = score > self.threshold

            results.append(AnomalyScore(
                patient_id=patient_id,
                anomaly_score=score,
                is_anomaly=is_anomaly,
                anomaly_types=[AnomalyType.STRUCTURAL_ANOMALY] if is_anomaly else [],
                reasons=[f"Outrider 异常得分: {score:.4f}"] if is_anomaly else [],
                deviation_from_mainstream=score,
                percentile_rank=score * 100,
                details=anomaly_info,
            ))

        return results

    def _detect_statistical_anomalies(self) -> list[AnomalyScore]:
        """
        使用统计方法检测异常轨迹
        通过分析轨迹与主流路径的偏离程度来判断异常

        Returns:
            list[AnomalyScore]: 每个患者的异常得分列表
        """
        df = self._build_dataframe()
        patient_ids = df["case:concept:name"].unique()

        # 计算每个患者与主流轨迹的偏离
        results = []

        # 1. 计算主流序列（最常见的活动序列）
        sequence_stats = self._calculate_sequence_statistics(df)

        # 2. 计算每个患者的异常得分
        all_scores = []
        for patient_id in patient_ids:
            patient_df = df[df["case:concept:name"] == patient_id]
            score_info = self._calculate_patient_anomaly_score(
                patient_id, patient_df, sequence_stats
            )
            all_scores.append(score_info)

        # 3. 计算百分位排名
        if all_scores:
            sorted_scores = sorted([s["score"] for s in all_scores])
            for score_info in all_scores:
                score = score_info["score"]
                percentile = self._calculate_percentile(sorted_scores, score)
                score_info["percentile_rank"] = percentile

        # 4. 判断是否异常
        for score_info in all_scores:
            is_anomaly = score_info["score"] > self.threshold
            results.append(AnomalyScore(
                patient_id=score_info["patient_id"],
                anomaly_score=score_info["score"],
                is_anomaly=is_anomaly,
                anomaly_types=score_info["anomaly_types"],
                reasons=score_info["reasons"],
                deviation_from_mainstream=score_info["score"],
                percentile_rank=score_info["percentile_rank"],
                details=score_info.get("details", {}),
            ))

        return results

    def _calculate_sequence_statistics(self, df: pd.DataFrame) -> dict:
        """
        计算序列统计数据

        Returns:
            dict: 包含主流活动频率、转换概率等统计信息
        """
        # 1. 活动频率统计
        activity_counts = df["concept:name"].value_counts().to_dict()

        # 2. 转换概率统计
        df_sorted = df.sort_values(["case:concept:name", "time:timestamp"])
        transition_counts: dict[tuple[str, str], int] = {}
        sequence_counts: dict[tuple, int] = {}

        for case_id, case_df in df_sorted.groupby("case:concept:name"):
            activities = case_df["concept:name"].tolist()
            case_sequence = tuple(activities)

            # 记录序列出现次数
            sequence_counts[case_sequence] = sequence_counts.get(case_sequence, 0) + 1

            # 记录转换次数
            for i in range(len(activities) - 1):
                key = (activities[i], activities[i + 1])
                transition_counts[key] = transition_counts.get(key, 0) + 1

        # 3. 计算每个活动的条件概率（给定前一个活动，下一个活动的概率）
        conditional_probs: dict[str, dict[str, float]] = {}
        for (from_act, to_act), count in transition_counts.items():
            if from_act not in conditional_probs:
                conditional_probs[from_act] = {}

            # 计算 given from_act 的所有转换总数
            total_from = sum(
                c for (f, t), c in transition_counts.items() if f == from_act
            )
            conditional_probs[from_act][to_act] = count / total_from if total_from > 0 else 0

        return {
            "activity_counts": activity_counts,
            "transition_counts": transition_counts,
            "conditional_probs": conditional_probs,
            "sequence_counts": sequence_counts,
            "total_cases": df["case:concept:name"].nunique(),
        }

    def _calculate_patient_anomaly_score(
        self,
        patient_id: str,
        patient_df: pd.DataFrame,
        stats: dict,
    ) -> dict:
        """
        计算单个患者的异常得分

        Returns:
            dict: 包含得分、异常类型、原因等信息
        """
        activities = patient_df.sort_values("time:timestamp")["concept:name"].tolist()
        sequence = tuple(activities)

        anomaly_types: list[AnomalyType] = []
        reasons: list[str] = []
        details: dict = {}
        scores: list[float] = []

        # 1. 序列罕见性得分
        sequence_count = stats["sequence_counts"].get(sequence, 0)
        total_cases = stats["total_cases"]
        sequence_freq = sequence_count / total_cases if total_cases > 0 else 0

        # 罕见序列得分（越罕见得分越高）
        rarity_score = 1.0 - min(sequence_freq * 10, 1.0)  # 假设常见序列频率约10%
        if rarity_score > 0.5:
            anomaly_types.append(AnomalyType.SEQUENCE_ANOMALY)
            reasons.append(f"罕见序列: 该活动序列仅出现 {sequence_count} 次 (稀有度: {rarity_score:.2f})")
            scores.append(rarity_score)

        # 2. 转换异常得分
        transition_anomaly_score = 0.0
        transition_count = 0

        df_sorted = patient_df.sort_values("time:timestamp")
        for i in range(len(activities) - 1):
            from_act = activities[i]
            to_act = activities[i + 1]
            key = (from_act, to_act)

            # 检查该转换是否常见
            transition_count_total = stats["transition_counts"].get(key, 0)
            expected_prob = stats["conditional_probs"].get(from_act, {}).get(to_act, 0)

            if transition_count_total == 0:
                # 罕见转换
                transition_anomaly_score += 0.3
                transition_count += 1

        if transition_count > 0:
            avg_transition_anomaly = transition_anomaly_score / max(transition_count, 1)
            if avg_transition_anomaly > 0.2:
                anomaly_types.append(AnomalyType.STRUCTURAL_ANOMALY)
                reasons.append(f"罕见转换: 发现 {transition_count} 个不常见活动转换")
                scores.append(avg_transition_anomaly)

        # 3. 时间异常得分（如果有时间数据）
        time_anomaly_score = self._calculate_time_anomaly_score(patient_df, stats)
        if time_anomaly_score > 0.3:
            anomaly_types.append(AnomalyType.TIME_ANOMALY)
            reasons.append(f"时间异常: 活动间隔时间偏离正常范围 (得分: {time_anomaly_score:.2f})")
            scores.append(time_anomaly_score)

        # 4. 活动频率异常
        freq_anomaly_score = self._calculate_frequency_anomaly_score(patient_df, stats)
        if freq_anomaly_score > 0.3:
            anomaly_types.append(AnomalyType.FREQUENCY_ANOMALY)
            reasons.append(f"频率异常: 某些活动出现次数异常 (得分: {freq_anomaly_score:.2f})")
            scores.append(freq_anomaly_score)

        # 综合得分（加权平均）
        if scores:
            final_score = min(sum(scores) / len(scores) + max(scores) * 0.2, 1.0)
        else:
            final_score = 0.0

        return {
            "patient_id": patient_id,
            "score": final_score,
            "anomaly_types": anomaly_types,
            "reasons": reasons,
            "percentile_rank": 0.0,
            "details": details,
        }

    def _calculate_time_anomaly_score(self, patient_df: pd.DataFrame, stats: dict) -> float:
        """计算时间异常得分"""
        df_sorted = patient_df.sort_values("time:timestamp")
        timestamps = pd.to_datetime(df_sorted["time:timestamp"]).tolist()

        if len(timestamps) < 2:
            return 0.0

        # 计算活动间隔时间
        intervals = []
        for i in range(len(timestamps) - 1):
            delta = (timestamps[i + 1] - timestamps[i]).total_seconds() / 60  # 分钟
            intervals.append(delta)

        if not intervals:
            return 0.0

        patient_avg_interval = sum(intervals) / len(intervals)

        # 假设正常间隔在 30-480 分钟之间
        # 如果间隔异常大或异常小，判定为时间异常
        if patient_avg_interval < 30 or patient_avg_interval > 480:
            return min(abs(patient_avg_interval - 120) / 300, 1.0)

        return 0.0

    def _calculate_frequency_anomaly_score(self, patient_df: pd.DataFrame, stats: dict) -> float:
        """计算活动频率异常得分"""
        activity_counts = patient_df["concept:name"].value_counts().to_dict()
        global_counts = stats["activity_counts"]
        total_cases = stats["total_cases"]

        anomaly_scores = []
        for activity, count in activity_counts.items():
            global_avg = global_counts.get(activity, 0) / total_cases if total_cases > 0 else 0

            # 如果患者该活动出现次数是全局平均的3倍以上或1/3以下，认为异常
            if global_avg > 0:
                ratio = count / global_avg
                if ratio > 3 or ratio < 0.33:
                    anomaly_scores.append(min(abs(ratio - 1) / 3, 1.0))

        return max(anomaly_scores) if anomaly_scores else 0.0

    def _calculate_percentile(self, sorted_scores: list[float], score: float) -> float:
        """计算得分在排序列表中的百分位"""
        if not sorted_scores:
            return 0.0

        n = len(sorted_scores)
        # 二分查找
        low, high = 0, n - 1
        while low < high:
            mid = (low + high) // 2
            if sorted_scores[mid] < score:
                low = mid + 1
            else:
                high = mid

        return (low / n) * 100

    def detect_anomalies(self) -> list[AnomalyScore]:
        """
        检测所有患者轨迹中的异常

        Returns:
            list[AnomalyScore]: 异常得分列表
        """
        if self.method == "outrider" and OUTRIDER_AVAILABLE:
            return self._detect_outrider_anomalies()
        else:
            return self._detect_statistical_anomalies()

    def get_anomalies(self) -> list[AnomalyScore]:
        """
        获取被判定为异常的患者轨迹

        Returns:
            list[AnomalyScore]: 异常轨迹列表
        """
        all_scores = self.detect_anomalies()
        return [s for s in all_scores if s.is_anomaly]

    def get_anomaly_summary(self, scores: Optional[list[AnomalyScore]] = None) -> AnomalySummary:
        """
        获取异常检测汇总

        Args:
            scores: 异常得分列表，如果为 None 则重新检测

        Returns:
            AnomalySummary: 汇总信息
        """
        if scores is None:
            scores = self.detect_anomalies()

        total = len(scores)
        if total == 0:
            return AnomalySummary(
                total_patients=0,
                anomaly_count=0,
                anomaly_rate=0.0,
                avg_anomaly_score=0.0,
                anomaly_type_counts={},
                high_risk_anomalies=0,
            )

        anomalies = [s for s in scores if s.is_anomaly]
        anomaly_count = len(anomalies)
        anomaly_rate = anomaly_count / total
        avg_score = sum(s.anomaly_score for s in scores) / total

        # 统计异常类型
        type_counts: dict[str, int] = {}
        high_risk = 0

        for score in scores:
            if score.is_anomaly:
                for at in score.anomaly_types:
                    key = at.value if isinstance(at, AnomalyType) else str(at)
                    type_counts[key] = type_counts.get(key, 0) + 1

            if score.anomaly_score > 0.8:
                high_risk += 1

        return AnomalySummary(
            total_patients=total,
            anomaly_count=anomaly_count,
            anomaly_rate=round(anomaly_rate, 4),
            avg_anomaly_score=round(avg_score, 4),
            anomaly_type_counts=type_counts,
            high_risk_anomalies=high_risk,
        )

    def export_anomalies_json(self, scores: Optional[list[AnomalyScore]] = None) -> list[dict]:
        """
        导出异常结果为 JSON 格式

        Args:
            scores: 异常得分列表，如果为 None 则重新检测

        Returns:
            list[dict]: JSON 序列化的异常列表
        """
        if scores is None:
            scores = self.detect_anomalies()

        return [
            {
                "patient_id": s.patient_id,
                "anomaly_score": round(s.anomaly_score, 4),
                "is_anomaly": s.is_anomaly,
                "anomaly_types": [at.value if isinstance(at, AnomalyType) else str(at) for at in s.anomaly_types],
                "reasons": s.reasons,
                "deviation_from_mainstream": round(s.deviation_from_mainstream, 4),
                "percentile_rank": round(s.percentile_rank, 2),
            }
            for s in scores
        ]

    def get_high_risk_patients(self, top_n: int = 10) -> list[AnomalyScore]:
        """
        获取最高风险的患者（异常得分最高）

        Args:
            top_n: 返回前 N 个高风险患者

        Returns:
            list[AnomalyScore]: 按异常得分降序排列的高风险患者列表
        """
        scores = self.detect_anomalies()
        sorted_scores = sorted(scores, key=lambda s: s.anomaly_score, reverse=True)
        return sorted_scores[:top_n]


def detect_anomalies(
    traces: list[PatientTrace],
    threshold: float = 0.5,
    method: str = "outrider",
) -> list[AnomalyScore]:
    """
    便捷函数：检测患者轨迹中的异常

    Args:
        traces: 患者轨迹列表
        threshold: 异常判定阈值
        method: 检测方法

    Returns:
        list[AnomalyScore]: 异常得分列表
    """
    detector = AnomalyDetector(traces, threshold, method)
    return detector.detect_anomalies()


def get_anomaly_patients(
    traces: list[PatientTrace],
    threshold: float = 0.5,
) -> list[AnomalyScore]:
    """
    便捷函数：获取异常患者轨迹

    Args:
        traces: 患者轨迹列表
        threshold: 异常判定阈值

    Returns:
        list[AnomalyScore]: 异常轨迹列表
    """
    detector = AnomalyDetector(traces, threshold)
    return detector.get_anomalies()
