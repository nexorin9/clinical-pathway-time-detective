"""
流程图高亮模块 - 偏离节点可视化
在流程图上高亮标注偏离节点，支持颜色编码和交互式展示
"""

import json
from dataclasses import dataclass, field
from typing import Optional

from .models import (
    ConformanceResult,
    Deviation,
    DeviationType,
    PatientTrace,
    Severity,
)
from .process_mining import ProcessDiscoveryResult, ProcessDiscoverer


# 偏离类型颜色映射
DEVIATION_COLORS = {
    DeviationType.SEQUENCE_ERROR: "#ef4444",  # 红色 - 顺序偏离
    DeviationType.MISSING_STEP: "#f97316",     # 橙色 - 缺失步骤
    DeviationType.EXTRA_STEP: "#3b82f6",       # 蓝色 - 额外步骤
}

# 事件类型颜色映射（用于无偏离的节点）
EVENT_TYPE_COLORS = {
    "入院": "#90EE90",      # 浅绿色
    "手术": "#FFB6C1",     # 浅红色
    "出院": "#87CEEB",     # 天蓝色
    "检验": "#DDA0DD",     # 浅紫色
    "影像": "#DDA0DD",     # 浅紫色
    "用药": "#FFD700",     # 金色
    "护理": "#E6E6FA",     # 淡紫色
    "检查": "#DDA0DD",     # 浅紫色
    "转科": "#F0E68C",     # 卡其色
    "会诊": "#D8BFD8",     # 蓼蓝色
    "其他": "#D3D3D3",     # 浅灰色
}


@dataclass
class NodeHighlight:
    """节点高亮信息"""
    node_name: str
    deviation_type: Optional[DeviationType] = None
    severity: Optional[Severity] = None
    description: str = ""
    patient_ids: list[str] = field(default_factory=list)


class PathwayVisualizer:
    """
    流程图可视化器
    在流程图上高亮标注偏离节点，支持 SVG 和 D3.js 交互式展示
    """

    def __init__(
        self,
        process_result: ProcessDiscoveryResult,
        conformance_results: Optional[list[ConformanceResult]] = None,
    ):
        """
        初始化可视化器

        Args:
            process_result: 流程发现结果
            conformance_results: 合规性检查结果列表
        """
        self.process_result = process_result
        self.conformance_results = conformance_results or []
        self._highlight_map: dict[str, NodeHighlight] = {}
        self._build_highlight_map()

    def _build_highlight_map(self) -> None:
        """根据合规性检查结果构建节点高亮映射"""
        self._highlight_map.clear()

        # 初始化所有活动节点（无偏离）
        for activity in self.process_result.activities:
            self._highlight_map[activity] = NodeHighlight(node_name=activity)

        # 根据偏离信息更新高亮
        for result in self.conformance_results:
            for deviation in result.deviations:
                actual_node = deviation.actual_node
                expected_node = deviation.expected_node

                if actual_node:
                    self._update_node_highlight(
                        actual_node,
                        deviation.deviation_type,
                        deviation.severity,
                        deviation.description,
                        result.patient_id,
                    )

                if expected_node and deviation.deviation_type == DeviationType.SEQUENCE_ERROR:
                    # 顺序偏离时，期望节点也需要高亮
                    self._update_node_highlight(
                        expected_node,
                        deviation.deviation_type,
                        deviation.severity,
                        f"顺序错误：应与 {actual_node} 交换位置",
                        result.patient_id,
                    )

    def _update_node_highlight(
        self,
        node_name: str,
        deviation_type: DeviationType,
        severity: Severity,
        description: str,
        patient_id: str,
    ) -> None:
        """更新节点的高亮信息"""
        if node_name not in self._highlight_map:
            self._highlight_map[node_name] = NodeHighlight(node_name=node_name)

        highlight = self._highlight_map[node_name]

        # 如果节点已有更高严重程度的偏离，不覆盖
        if highlight.deviation_type is None:
            # 节点无偏离，直接设置
            highlight.deviation_type = deviation_type
            highlight.severity = severity
            highlight.description = description
        else:
            # 节点已有偏离，检查严重程度
            severity_order = {Severity.HIGH: 3, Severity.MEDIUM: 2, Severity.LOW: 1}
            current_severity_level = severity_order.get(highlight.severity, 0) if highlight.severity else 0
            if severity_order.get(severity, 0) > current_severity_level:
                highlight.deviation_type = deviation_type
                highlight.severity = severity
                highlight.description = description

        if patient_id not in highlight.patient_ids:
            highlight.patient_ids.append(patient_id)

    def _get_node_color(self, highlight: NodeHighlight) -> str:
        """获取节点颜色"""
        if highlight.deviation_type and highlight.deviation_type in DEVIATION_COLORS:
            return DEVIATION_COLORS[highlight.deviation_type]

        # 根据事件类型获取默认颜色
        for event_key, color in EVENT_TYPE_COLORS.items():
            if event_key in highlight.node_name:
                return color

        return "#D3D3D3"  # 默认浅灰色

    def _get_node_shape(self, highlight: NodeHighlight) -> str:
        """获取节点形状（偏离节点使用菱形）"""
        if highlight.deviation_type:
            return "diamond"
        return "box"

    def generate_highlighted_dot(self) -> str:
        """
        生成带高亮标注的 DOT 源码

        Returns:
            Graphviz DOT 格式字符串
        """
        lines = [
            "digraph clinical_pathway {",
            '  rankdir=LR;',
            '  node [shape=box, style="rounded,filled", fontname="Arial"];',
            '  edge [fontname="Arial"];',
            '  label="患者流程图（偏离高亮）\\n红色=顺序偏离 橙色=缺失步骤 蓝色=额外步骤";',
            "  labelloc=t;",
            "  fontsize=16;",
            "",
        ]

        # 添加节点
        for activity, highlight in self._highlight_map.items():
            color = self._get_node_color(highlight)
            shape = self._get_node_shape(highlight)
            stats = self.process_result.activity_stats.get(activity)

            # 构建标签
            freq = stats.frequency if stats else 0
            if highlight.deviation_type:
                dev_type = highlight.deviation_type.value
                patient_count = len(highlight.patient_ids)
                label = f"{activity}\\n(频率:{freq})\\n[{dev_type} ×{patient_count}]"
            else:
                label = f"{activity}\\n(频率:{freq})"

            # 偏离节点用粗边框
            if highlight.deviation_type:
                lines.append(f'  "{activity}" [label="{label}", fillcolor="{color}", color="{color}", penwidth=3.0, shape={shape}];')
            else:
                lines.append(f'  "{activity}" [label="{label}", fillcolor="{color}", shape={shape}];')

        lines.append("")

        # 添加转换边（根据偏离着色）
        highlighted_from = {h.node_name for h in self._highlight_map.values() if h.deviation_type}

        for t in self.process_result.transitions:
            from_highlight = self._highlight_map.get(t.from_activity)
            to_highlight = self._highlight_map.get(t.to_activity)

            # 确定边的颜色
            if from_highlight and from_highlight.deviation_type:
                edge_color = self._get_node_color(from_highlight)
            elif to_highlight and to_highlight.deviation_type:
                edge_color = self._get_node_color(to_highlight)
            else:
                edge_color = "#666666"

            if t.avg_time_between_minutes is not None:
                label = f"{t.frequency}\\n({t.avg_time_between_minutes:.0f}min)"
            else:
                label = str(t.frequency)

            lines.append(f'  "{t.from_activity}" -> "{t.to_activity}" [label="{label}", color="{edge_color}", fontcolor="{edge_color}"];')

        lines.append("}")

        return "\n".join(lines)

    def generate_legend_svg(self) -> str:
        """
        生成图例 SVG

        Returns:
            SVG 格式图例字符串
        """
        legend_items = [
            ("#ef4444", "顺序偏离", "执行顺序与标准路径相反"),
            ("#f97316", "缺失步骤", "标准路径要求但未执行"),
            ("#3b82f6", "额外步骤", "执行了不在标准路径中的步骤"),
            ("#90EE90", "入院节点", ""),
            ("#FFB6C1", "手术节点", ""),
            ("#87CEEB", "出院节点", ""),
            ("#DDA0DD", "检查节点", ""),
            ("#FFD700", "用药节点", ""),
        ]

        lines = [
            '<svg width="400" height="200" xmlns="http://www.w3.org/2000/svg">',
            '  <style>',
            '    .legend-title { font-size: 14px; font-weight: bold; }',
            '    .legend-item { font-size: 12px; }',
            '  </style>',
            '  <text x="10" y="20" class="legend-title">图例说明</text>',
        ]

        y_pos = 45
        for i, (color, label, desc) in enumerate(legend_items):
            if i == 4:
                y_pos += 15  # 分组间距
            lines.append(f'  <rect x="10" y="{y_pos}" width="20" height="14" fill="{color}" stroke="#333" stroke-width="1"/>')
            lines.append(f'  <text x="38" y="{y_pos + 11}" class="legend-item">{label}</text>')
            if desc:
                lines.append(f'  <text x="140" y="{y_pos + 11}" class="legend-item" fill="#666">{desc}</text>')
            y_pos += 22

        lines.append("</svg>")

        return "\n".join(lines)

    def generate_d3_json(self) -> dict:
        """
        生成 D3.js 交互式图表所需的 JSON 数据

        Returns:
            包含节点和边的字典
        """
        nodes = []
        for activity, highlight in self._highlight_map.items():
            stats = self.process_result.activity_stats.get(activity)
            nodes.append({
                "id": activity,
                "name": activity,
                "frequency": stats.frequency if stats else 0,
                "avg_duration": stats.avg_duration_minutes if stats else 0,
                "color": self._get_node_color(highlight),
                "shape": self._get_node_shape(highlight),
                "is_deviation": highlight.deviation_type is not None,
                "deviation_type": highlight.deviation_type.value if highlight.deviation_type else None,
                "deviation_severity": highlight.severity.value if highlight.severity else None,
                "deviation_description": highlight.description,
                "patient_ids": highlight.patient_ids,
                "patient_count": len(highlight.patient_ids),
            })

        links = []
        for t in self.process_result.transitions:
            from_highlight = self._highlight_map.get(t.from_activity)
            to_highlight = self._highlight_map.get(t.to_activity)

            # 确定边的颜色
            if from_highlight and from_highlight.deviation_type:
                edge_color = self._get_node_color(from_highlight)
            elif to_highlight and to_highlight.deviation_type:
                edge_color = self._get_node_color(to_highlight)
            else:
                edge_color = "#666666"

            links.append({
                "source": t.from_activity,
                "target": t.to_activity,
                "frequency": t.frequency,
                "avg_time": t.avg_time_between_minutes,
                "color": edge_color,
            })

        return {
            "nodes": nodes,
            "links": links,
            "metadata": {
                "total_patients": len(self.conformance_results),
                "deviation_count": sum(len(r.deviations) for r in self.conformance_results),
                "start_activities": self.process_result.start_activities,
                "end_activities": self.process_result.end_activities,
            }
        }

    def generate_html_snippet(self) -> str:
        """
        生成可嵌入 HTML 的 D3.js 交互式流程图代码片段

        Returns:
            包含 D3.js 交互式图表的 HTML 代码
        """
        d3_data = self.generate_d3_json()
        json_data = json.dumps(d3_data, ensure_ascii=False)

        return f"""
        <div id="pathway-chart" style="width: 100%; height: 600px; border: 1px solid #e2e8f0; border-radius: 8px; margin: 16px 0;"></div>
        <div id="node-tooltip" style="position: absolute; background: white; border: 1px solid #ccc; padding: 8px; border-radius: 4px; font-size: 12px; display: none; z-index: 1000; max-width: 300px;"></div>

        <script src="https://d3js.org/d3.v7.min.js"></script>
        <script>
        (function() {{
            const data = {json_data};

            // 创建 SVG
            const container = document.getElementById('pathway-chart');
            const width = container.clientWidth;
            const height = container.clientHeight;

            const svg = d3.select('#pathway-chart')
                .append('svg')
                .attr('width', width)
                .attr('height', height);

            // 创建缩放行为
            const zoom = d3.zoom()
                .scaleExtent([0.3, 3])
                .on('zoom', (event) => {{
                    g.attr('transform', event.transform);
                }});

            svg.call(zoom);

            const g = svg.append('g');

            // 创建力导向图布局
            const simulation = d3.forceSimulation(data.nodes)
                .force('link', d3.forceLink(data.links).id(d => d.id).distance(120))
                .force('charge', d3.forceManyBody().strength(-400))
                .force('center', d3.forceCenter(width / 2, height / 2))
                .force('collision', d3.forceCollide().radius(50));

            // 绘制边
            const link = g.append('g')
                .selectAll('line')
                .data(data.links)
                .join('line')
                .attr('stroke', d => d.color)
                .attr('stroke-width', 2)
                .attr('stroke-opacity', 0.7);

            // 绘制边标签
            const linkLabel = g.append('g')
                .selectAll('text')
                .data(data.links)
                .join('text')
                .text(d => `${{d.frequency}}`)
                .attr('font-size', '10px')
                .attr('fill', '#666')
                .attr('text-anchor', 'middle');

            // 绘制节点
            const node = g.append('g')
                .selectAll('g')
                .data(data.nodes)
                .join('g')
                .call(d3.drag()
                    .on('start', dragstarted)
                    .on('drag', dragged)
                    .on('end', dragended));

            // 根据形状绘制节点
            node.each(function(d) {{
                const el = d3.select(this);
                const size = d.is_deviation ? 20 : 15;

                if (d.shape === 'diamond') {{
                    // 菱形（偏离节点）
                    el.append('polygon')
                        .attr('points', `0,-${{size}} ${{size}},0 0,${{size}} -${{size}},0`)
                        .attr('fill', d.color)
                        .attr('stroke', d.color)
                        .attr('stroke-width', 3);
                }} else {{
                    // 圆角矩形（正常节点）
                    el.append('rect')
                        .attr('x', -size * 2)
                        .attr('y', -size)
                        .attr('width', size * 4)
                        .attr('height', size * 2)
                        .attr('rx', 6)
                        .attr('fill', d.color)
                        .attr('stroke', '#333')
                        .attr('stroke-width', 1);
                }}

                // 节点标签
                el.append('text')
                    .text(d.name.length > 12 ? d.name.substring(0, 12) + '...' : d.name)
                    .attr('text-anchor', 'middle')
                    .attr('dy', size + 14)
                    .attr('font-size', '11px')
                    .attr('fill', '#333');

                // 频率标签
                el.append('text')
                    .text(`(${{d.frequency}})`)
                    .attr('text-anchor', 'middle')
                    .attr('dy', size + 26)
                    .attr('font-size', '9px')
                    .attr('fill', '#666');
            }});

            // 节点悬停提示
            node.on('mouseover', function(event, d) {{
                const tooltip = document.getElementById('node-tooltip');
                let content = `<strong>${{d.name}}</strong><br/>`;
                content += `频率: ${{d.frequency}}<br/>`;
                content += `平均时长: ${{d.avg_duration.toFixed(0)}} 分钟<br/>`;
                if (d.is_deviation) {{
                    content += `<br/><span style="color:${{d.color}};font-weight:bold;">${{d.deviation_type}}</span><br/>`;
                    content += `严重程度: ${{d.deviation_severity}}<br/>`;
                    content += `涉及患者: ${{d.patient_count}} 人<br/>`;
                    if (d.deviation_description) {{
                        content += `<small>${{d.deviation_description}}</small>`;
                    }}
                }}
                tooltip.innerHTML = content;
                tooltip.style.display = 'block';
                tooltip.style.left = (event.pageX + 10) + 'px';
                tooltip.style.top = (event.pageY + 10) + 'px';
            }})
            .on('mouseout', function() {{
                document.getElementById('node-tooltip').style.display = 'none';
            }});

            // 更新位置
            simulation.on('tick', () => {{
                link
                    .attr('x1', d => d.source.x)
                    .attr('y1', d => d.source.y)
                    .attr('x2', d => d.target.x)
                    .attr('y2', d => d.target.y);

                linkLabel
                    .attr('x', d => (d.source.x + d.target.x) / 2)
                    .attr('y', d => (d.source.y + d.target.y) / 2 - 5);

                node.attr('transform', d => `translate(${{d.x}},${{d.y}})`);
            }});

            // 拖拽函数
            function dragstarted(event, d) {{
                if (!event.active) simulation.alphaTarget(0.3).restart();
                d.fx = d.x;
                d.fy = d.y;
            }}

            function dragged(event, d) {{
                d.fx = event.x;
                d.fy = event.y;
            }}

            function dragended(event, d) {{
                if (!event.active) simulation.alphaTarget(0);
                d.fx = null;
                d.fy = null;
            }}
        }})();
        </script>
        """


def visualize_pathway_with_deviations(
    process_result: ProcessDiscoveryResult,
    conformance_results: list[ConformanceResult],
) -> PathwayVisualizer:
    """
    便捷函数：创建带偏离高亮的流程图可视化器

    Args:
        process_result: 流程发现结果
        conformance_results: 合规性检查结果列表

    Returns:
        PathwayVisualizer 实例
    """
    return PathwayVisualizer(process_result, conformance_results)
