"""
流程发现模块 - 使用 PM4Py 从患者轨迹发现流程图
从患者住院轨迹数据中发现实际流程图，提取活动和转换关系
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Optional

import pandas as pd

from .models import ClinicalEvent, PatientTrace


# PM4Py imports with fallback handling
try:
    import pm4py
    from pm4py.objects.conversion.log import converter as log_converter
    from pm4py.algo.discovery.heuristics import algorithm as heuristics_discovery
    PM4PY_AVAILABLE = True
    # Try additional imports (may fail in some versions)
    try:
        from pm4py.objects.log.util import get_log_repetition
    except ImportError:
        pass
    try:
        from pm4py.algo.discovery.petri_net import algorithm as petri_discovery
    except ImportError:
        petri_discovery = None
    try:
        from pm4py.visualization.heuristics_net import visualizer as hn_visualizer
    except ImportError:
        hn_visualizer = None
    try:
        from pm4py.visualization.petri_net import visualizer as pn_visualizer
    except ImportError:
        pn_visualizer = None
    try:
        from pm4py.export.petri_net import export_petri_tree_as_dot
    except ImportError:
        export_petri_tree_as_dot = None
except ImportError:
    PM4PY_AVAILABLE = False
    petri_discovery = None
    hn_visualizer = None
    pn_visualizer = None
    export_petri_tree_as_dot = None


@dataclass
class ActivityStats:
    """活动统计数据"""
    activity: str                          # 活动名称
    frequency: int                         # 出现频率
    avg_duration_minutes: float            # 平均持续时间
    first_occurrence: Optional[datetime] = None  # 首次发生时间
    last_occurrence: Optional[datetime] = None   # 最后发生时间


@dataclass
class TransitionRelation:
    """转换关系"""
    from_activity: str     # 起始活动
    to_activity: str      # 目标活动
    frequency: int        # 出现频率
    avg_time_between_minutes: Optional[float] = None  # 平均间隔时间


@dataclass
class ProcessDiscoveryResult:
    """流程发现结果"""
    activities: list[str]                           # 活动列表
    activity_stats: dict[str, ActivityStats]         # 活动统计数据
    transitions: list[TransitionRelation]            # 转换关系
    start_activities: list[str]                     # 起始活动
    end_activities: list[str]                        # 结束活动
    dot_source: str                                  # Graphviz DOT 源码
    petri_net: Optional[tuple] = None               # PM4Py Petri Net (if discovered)
    heuristics_net: Optional[object] = None         # PM4Py Heuristics Net


class ProcessDiscoverer:
    """
    流程发现器
    使用 PM4Py 从患者轨迹数据中发现实际流程图
    """

    def __init__(self, traces: list[PatientTrace]):
        """
        初始化流程发现器

        Args:
            traces: 患者轨迹列表
        """
        if not traces:
            raise ValueError("轨迹列表不能为空")

        self.traces = traces
        self._df: Optional[pd.DataFrame] = None
        self._log: Optional[object] = None

    def _build_dataframe(self) -> pd.DataFrame:
        """将患者轨迹转换为 DataFrame 格式（PM4Py 日志格式）"""
        if self._df is not None:
            return self._df

        rows = []
        for trace in self.traces:
            for event in trace.events:
                rows.append({
                    "case:concept:name": trace.patient_id,          # 案例ID
                    "concept:name": f"{event.event_type.value}:{event.event_name}",  # 活动名称
                    "time:timestamp": event.timestamp,               # 时间戳
                    "duration:minutes": event.duration_minutes or 0,  # 持续时间
                    "department": event.department,                  # 科室
                    "event_type": event.event_type.value,            # 事件类型
                    "event_name": event.event_name,                  # 事件名称
                })

        self._df = pd.DataFrame(rows)
        return self._df

    def _build_pm4py_log(self) -> object:
        """构建 PM4Py 事件日志"""
        if self._log is not None:
            return self._log

        if not PM4PY_AVAILABLE:
            raise ImportError("PM4Py 未安装，请运行: pip install pm4py")

        df = self._build_dataframe()

        # 转换时间戳列为 datetime 类型
        df["time:timestamp"] = pd.to_datetime(df["time:timestamp"])

        # 按案例和时间排序
        df = df.sort_values(["case:concept:name", "time:timestamp"])

        # 转换为 PM4Py 事件日志格式
        self._log = pm4py.convert_to_event_log(df)
        return self._log

    def discover_heuristics_net(self) -> ProcessDiscoveryResult:
        """
        使用启发式网络发现流程

        Returns:
            ProcessDiscoveryResult: 流程发现结果
        """
        if not PM4PY_AVAILABLE:
            raise ImportError("PM4Py 未安装，请运行: pip install pm4py")

        log = self._build_pm4py_log()
        df = self._build_dataframe()

        # 使用 PM4Py 启发式网络发现
        hn = heuristics_discovery.apply_heu(
            log,
            parameters={
                "activity_key": "concept:name",
                "case_id_key": "case:concept:name",
                "timestamp_key": "time:timestamp",
            }
        )

        # 提取活动和统计数据
        activities = df["concept:name"].unique().tolist()
        activity_stats = self._calculate_activity_stats(df)

        # 提取转换关系
        transitions = self._calculate_transitions(df)

        # 识别起始和结束活动
        start_activities, end_activities = self._identify_start_end_activities(df)

        # 生成 DOT 源码
        dot_source = self._generate_dot_from_heuristics_net(hn, activity_stats, transitions)

        result = ProcessDiscoveryResult(
            activities=activities,
            activity_stats=activity_stats,
            transitions=transitions,
            start_activities=start_activities,
            end_activities=end_activities,
            dot_source=dot_source,
            heuristics_net=hn,
        )

        return result

    def discover_petri_net(self) -> ProcessDiscoveryResult:
        """
        使用 Petri 网发现流程

        Returns:
            ProcessDiscoveryResult: 流程发现结果
        """
        if not PM4PY_AVAILABLE:
            raise ImportError("PM4Py 未安装，请运行: pip install pm4py")
        if petri_discovery is None:
            raise ImportError("PM4Py 版本不支持 Petri 网发现")

        log = self._build_pm4py_log()
        df = self._build_dataframe()

        # 使用 PM4Py Petri 网发现
        net, initial_marking, final_marking = petri_discovery.apply(log)

        # 提取活动和统计数据
        activities = df["concept:name"].unique().tolist()
        activity_stats = self._calculate_activity_stats(df)

        # 提取转换关系
        transitions = self._calculate_transitions(df)

        # 识别起始和结束活动
        start_activities, end_activities = self._identify_start_end_activities(df)

        # 生成 DOT 源码
        dot_source = self._generate_dot_from_petri_net(net, activity_stats, transitions)

        result = ProcessDiscoveryResult(
            activities=activities,
            activity_stats=activity_stats,
            transitions=transitions,
            start_activities=start_activities,
            end_activities=end_activities,
            dot_source=dot_source,
            petri_net=(net, initial_marking, final_marking),
        )

        return result

    def discover(self, method: str = "heuristics") -> ProcessDiscoveryResult:
        """
        发现流程（自动选择方法）

        Args:
            method: 发现方法，"heuristics" 或 "petri"

        Returns:
            ProcessDiscoveryResult: 流程发现结果
        """
        if method == "petri":
            return self.discover_petri_net()
        else:
            return self.discover_heuristics_net()

    def _calculate_activity_stats(self, df: pd.DataFrame) -> dict[str, ActivityStats]:
        """计算活动统计数据"""
        stats = {}

        for activity in df["concept:name"].unique():
            activity_df = df[df["concept:name"] == activity]

            # 计算频率
            frequency = len(activity_df)

            # 计算平均持续时间
            durations = activity_df["duration:minutes"]
            avg_duration = durations.mean() if len(durations) > 0 else 0.0

            # 计算首次和最后发生时间
            timestamps = pd.to_datetime(activity_df["time:timestamp"])
            first_occurrence = timestamps.min()
            last_occurrence = timestamps.max()

            stats[activity] = ActivityStats(
                activity=activity,
                frequency=frequency,
                avg_duration_minutes=float(avg_duration),
                first_occurrence=first_occurrence.to_pydatetime() if pd.notna(first_occurrence) else None,
                last_occurrence=last_occurrence.to_pydatetime() if pd.notna(last_occurrence) else None,
            )

        return stats

    def _calculate_transitions(self, df: pd.DataFrame) -> list[TransitionRelation]:
        """计算转换关系"""
        # 按案例和时间排序
        df = df.sort_values(["case:concept:name", "time:timestamp"])

        transitions: dict[tuple[str, str], dict[str, Any]] = {}

        # 遍历每个案例，计算相邻活动之间的转换
        for case_id, case_df in df.groupby("case:concept:name"):
            activities = case_df["concept:name"].tolist()
            timestamps = pd.to_datetime(case_df["time:timestamp"]).tolist()

            for i in range(len(activities) - 1):
                from_act = activities[i]
                to_act = activities[i + 1]
                key = (from_act, to_act)

                if key not in transitions:
                    transitions[key] = {
                        "frequency": 0,
                        "time_deltas": [],
                    }

                transitions[key]["frequency"] += 1

                # 计算时间间隔
                if i < len(timestamps) - 1:
                    delta = (timestamps[i + 1] - timestamps[i]).total_seconds() / 60
                    transitions[key]["time_deltas"].append(delta)

        # 转换为 TransitionRelation 对象
        result = []
        for (from_act, to_act), data in transitions.items():
            avg_time = sum(data["time_deltas"]) / len(data["time_deltas"]) if data["time_deltas"] else None
            result.append(TransitionRelation(
                from_activity=from_act,
                to_activity=to_act,
                frequency=data["frequency"],
                avg_time_between_minutes=avg_time,
            ))

        # 按频率排序
        result.sort(key=lambda x: x.frequency, reverse=True)

        return result

    def _identify_start_end_activities(self, df: pd.DataFrame) -> tuple[list[str], list[str]]:
        """识别起始和结束活动"""
        df = df.sort_values(["case:concept:name", "time:timestamp"])

        start_activities = []
        end_activities = []

        for case_id, case_df in df.groupby("case:concept:name"):
            case_df = case_df.sort_values("time:timestamp")
            activities = case_df["concept:name"].tolist()

            if activities:
                start_activities.append(activities[0])
                if len(activities) > 1:
                    end_activities.append(activities[-1])
                else:
                    end_activities.append(activities[0])

        # 去重
        start_activities = list(set(start_activities))
        end_activities = list(set(end_activities))

        return start_activities, end_activities

    def _generate_dot_from_heuristics_net(
        self,
        hn: object,
        activity_stats: dict[str, ActivityStats],
        transitions: list[TransitionRelation],
    ) -> str:
        """从启发式网络生成 DOT 源码"""
        # 活动统计字典，用于快速查找
        stats_map = {s.activity: s for s in activity_stats.values()}

        lines = [
            "digraph process_map {",
            '  rankdir=LR;',
            '  node [shape=box, style="rounded,filled", fontname="Arial"];',
            '  edge [fontname="Arial"];',
            '  label="患者流程图\\n(流程发现)";',
            "  labelloc=t;",
            "  fontsize=16;",
            "",
        ]

        # 添加节点
        for activity, stats in stats_map.items():
            # 根据活动类型设置颜色
            if activity.startswith("入院"):
                color = "#90EE90"  # 浅绿色 - 入院
            elif activity.startswith("手术"):
                color = "#FFB6C1"  # 浅红色 - 手术
            elif activity.startswith("出院"):
                color = "#87CEEB"  # 天蓝色 - 出院
            elif activity.startswith("检验") or activity.startswith("影像"):
                color = "#DDA0DD"  # 浅紫色 - 检查
            elif activity.startswith("用药"):
                color = "#FFD700"  # 金色 - 用药
            elif activity.startswith("护理"):
                color = "#E6E6FA"  # 淡紫色 - 护理
            else:
                color = "#D3D3D3"  # 浅灰色 - 其他

            label = f"{activity}\\n(频率:{stats.frequency})"
            lines.append(f'  "{activity}" [label="{label}", fillcolor="{color}"];')

        lines.append("")

        # 添加转换边
        for t in transitions:
            if t.avg_time_between_minutes is not None:
                label = f"{t.frequency}\\n({t.avg_time_between_minutes:.0f}min)"
            else:
                label = str(t.frequency)
            lines.append(f'  "{t.from_activity}" -> "{t.to_activity}" [label="{label}"];')

        lines.append("}")

        return "\n".join(lines)

    def _generate_dot_from_petri_net(
        self,
        net: object,
        activity_stats: dict[str, ActivityStats],
        transitions: list[TransitionRelation],
    ) -> str:
        """从 Petri 网生成 DOT 源码"""
        # PM4Py 的 Petri Net 可视化
        if PM4PY_AVAILABLE:
            try:
                dot_bytes = pn_visualizer.apply(net)
                return dot_bytes.decode("utf-8") if isinstance(dot_bytes, bytes) else str(dot_bytes)
            except Exception:
                pass

        # 如果 PM4Py 可视化失败，使用自定义 DOT 生成
        stats_map = {s.activity: s for s in activity_stats.values()}

        lines = [
            "digraph process_map {",
            '  rankdir=LR;',
            '  node [shape=box, style="rounded,filled", fontname="Arial"];',
            '  edge [fontname="Arial"];',
            '  label="患者流程图\\n(Petri Net)";',
            "  labelloc=t;",
            "  fontsize=16;",
            "",
        ]

        # 添加节点
        for activity, stats in stats_map.items():
            if activity.startswith("入院"):
                color = "#90EE90"
            elif activity.startswith("手术"):
                color = "#FFB6C1"
            elif activity.startswith("出院"):
                color = "#87CEEB"
            elif activity.startswith("检验") or activity.startswith("影像"):
                color = "#DDA0DD"
            elif activity.startswith("用药"):
                color = "#FFD700"
            else:
                color = "#D3D3D3"

            label = f"{activity}\\n(频率:{stats.frequency})"
            lines.append(f'  "{activity}" [label="{label}", fillcolor="{color}"];')

        lines.append("")

        # 添加转换边
        for t in transitions:
            if t.avg_time_between_minutes is not None:
                label = f"{t.frequency}\\n({t.avg_time_between_minutes:.0f}min)"
            else:
                label = str(t.frequency)
            lines.append(f'  "{t.from_activity}" -> "{t.to_activity}" [label="{label}"];')

        lines.append("}")

        return "\n".join(lines)

    def export_dot(self, output_path: str, method: str = "heuristics") -> None:
        """
        导出 DOT 文件

        Args:
            output_path: 输出文件路径
            method: 发现方法
        """
        result = self.discover(method)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(result.dot_source)


def discover_process_from_traces(traces: list[PatientTrace], method: str = "heuristics") -> ProcessDiscoveryResult:
    """
    便捷函数：从患者轨迹发现流程

    Args:
        traces: 患者轨迹列表
        method: 发现方法 ("heuristics" 或 "petri")

    Returns:
        ProcessDiscoveryResult: 流程发现结果
    """
    discoverer = ProcessDiscoverer(traces)
    return discoverer.discover(method)


def export_process_dot(traces: list[PatientTrace], output_path: str, method: str = "heuristics") -> None:
    """
    便捷函数：导出流程 DOT 文件

    Args:
        traces: 患者轨迹列表
        output_path: 输出文件路径
        method: 发现方法
    """
    discoverer = ProcessDiscoverer(traces)
    discoverer.export_dot(output_path, method)
