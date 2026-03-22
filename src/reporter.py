"""
可视化报告生成器 - HTML 报告
生成带图表的 HTML 报告，包含流程图、偏离统计、LLM 叙事
"""

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm

from .models import (
    ConformanceResult,
    Deviation,
    DeviationType,
    PatientTrace,
    Severity,
    StandardPathway,
)
from .process_mining import ProcessDiscoveryResult
from .narrator import NarrativeResult
from .conformance import ConformanceCheckSummary

# 尝试导入 Jinja2
try:
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    JINJA2_AVAILABLE = True
except ImportError:
    JINJA2_AVAILABLE = False


@dataclass
class ReportData:
    """报告数据容器"""
    title: str = "临床路径偏离分析报告"
    generated_at: Optional[datetime] = None
    pathway: Optional[StandardPathway] = None
    conformance_results: list[ConformanceResult] = field(default_factory=list)
    conformance_summary: Optional[ConformanceCheckSummary] = None
    process_discovery: Optional[ProcessDiscoveryResult] = None
    narratives: list[NarrativeResult] = field(default_factory=list)
    svg_flowchart: str = ""
    deviation_stats_svg: str = ""
    deviation_pie_svg: str = ""
    filter_info: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "title": self.title,
            "generated_at": self.generated_at.isoformat() if self.generated_at else None,
            "pathway_name": self.pathway.name if self.pathway else "",
            "pathway_disease": self.pathway.disease_name if self.pathway else "",
            "total_patients": len(self.conformance_results),
            "conformance_summary": self.conformance_summary.__dict__ if self.conformance_summary else {},
            "narratives": [n.to_dict() for n in self.narratives],
            "filter_info": self.filter_info,
        }


class HTMLReporter:
    """
    HTML 报告生成器
    使用 Jinja2 模板引擎生成带图表的 HTML 报告
    """

    def __init__(
        self,
        template_dir: Optional[str] = None,
        output_dir: Optional[str] = None,
    ):
        """
        初始化 HTML 报告生成器

        Args:
            template_dir: 模板目录路径
            output_dir: 输出目录路径
        """
        self.template_dir = template_dir
        self.output_dir = output_dir or "output"

        # 设置 Jinja2 环境
        self._env: Optional[Environment] = None
        if JINJA2_AVAILABLE and template_dir and os.path.isdir(template_dir):
            self._env = Environment(
                loader=FileSystemLoader(template_dir),
                autoescape=select_autoescape(["html", "xml"]),
            )
        else:
            self._env = None

    def _ensure_output_dir(self, output_dir: Optional[str] = None) -> Path:
        """确保输出目录存在"""
        dir_path = Path(output_dir or self.output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    def _build_default_template(self) -> str:
        """构建默认的内联模板"""
        return """<!DOCTYPE html>
<html lang="zh-CN">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>{{ title }}</title>
    <style>
        :root {
            --primary: #2563eb;
            --secondary: #64748b;
            --success: #22c55e;
            --warning: #f59e0b;
            --danger: #ef4444;
            --info: #3b82f6;
            --bg: #f8fafc;
            --card-bg: #ffffff;
            --text: #1e293b;
            --text-light: #64748b;
            --border: #e2e8f0;
        }
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
            background: var(--bg);
            color: var(--text);
            line-height: 1.6;
        }
        .container { max-width: 1200px; margin: 0 auto; padding: 20px; }
        .header {
            background: linear-gradient(135deg, var(--primary), var(--info));
            color: white;
            padding: 40px 20px;
            border-radius: 12px;
            margin-bottom: 30px;
        }
        .header h1 { font-size: 2rem; margin-bottom: 10px; }
        .header .meta { opacity: 0.9; font-size: 0.9rem; }
        .card {
            background: var(--card-bg);
            border-radius: 12px;
            padding: 24px;
            margin-bottom: 20px;
            box-shadow: 0 1px 3px rgba(0,0,0,0.1);
        }
        .card-title {
            font-size: 1.1rem;
            font-weight: 600;
            margin-bottom: 16px;
            color: var(--text);
            border-bottom: 2px solid var(--primary);
            padding-bottom: 8px;
        }
        .stats-grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
            gap: 16px;
            margin-bottom: 24px;
        }
        .stat-card {
            background: var(--bg);
            border-radius: 8px;
            padding: 16px;
            text-align: center;
        }
        .stat-value {
            font-size: 2rem;
            font-weight: 700;
            color: var(--primary);
        }
        .stat-label {
            font-size: 0.85rem;
            color: var(--text-light);
            margin-top: 4px;
        }
        .chart-container {
            text-align: center;
            margin: 20px 0;
        }
        .chart-container svg { max-width: 100%; height: auto; }
        .patient-list {
            max-height: 400px;
            overflow-y: auto;
        }
        .patient-item {
            border: 1px solid var(--border);
            border-radius: 8px;
            margin-bottom: 12px;
            overflow: hidden;
        }
        .patient-header {
            background: var(--bg);
            padding: 12px 16px;
            display: flex;
            justify-content: space-between;
            align-items: center;
            cursor: pointer;
        }
        .patient-header:hover { background: #f1f5f9; }
        .patient-info { font-weight: 600; }
        .patient-score {
            padding: 4px 12px;
            border-radius: 20px;
            font-size: 0.85rem;
            font-weight: 600;
        }
        .score-high { background: #dcfce7; color: #166534; }
        .score-medium { background: #fef3c7; color: #92400e; }
        .score-low { background: #fee2e2; color: #991b1b; }
        .patient-details {
            padding: 16px;
            display: none;
        }
        .patient-details.active { display: block; }
        .deviation-tag {
            display: inline-block;
            padding: 2px 8px;
            border-radius: 4px;
            font-size: 0.75rem;
            margin-right: 8px;
            margin-bottom: 4px;
        }
        .tag-sequence { background: #fee2e2; color: #991b1b; }
        .tag-missing { background: #fef3c7; color: #92400e; }
        .tag-extra { background: #dbeafe; color: #1e40af; }
        .narrative {
            background: #f0f9ff;
            border-left: 4px solid var(--primary);
            padding: 12px 16px;
            margin-top: 12px;
            border-radius: 0 8px 8px 0;
            font-size: 0.9rem;
        }
        .narrative.fallback {
            background: #fef9c3;
            border-left-color: var(--warning);
        }
        .sequence-view {
            display: flex;
            flex-wrap: wrap;
            gap: 4px;
            margin-top: 8px;
            align-items: center;
        }
        .seq-node {
            padding: 4px 10px;
            border-radius: 4px;
            font-size: 0.75rem;
            background: var(--bg);
            border: 1px solid var(--border);
        }
        .seq-node.deviation { background: #fee2e2; border-color: #fca5a5; }
        .seq-arrow { color: var(--text-light); font-size: 0.7rem; }
        .filter-bar {
            background: var(--card-bg);
            padding: 16px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: flex;
            flex-wrap: wrap;
            gap: 12px;
            align-items: center;
        }
        .filter-bar label { font-weight: 600; font-size: 0.9rem; }
        .filter-bar select, .filter-bar input {
            padding: 6px 12px;
            border: 1px solid var(--border);
            border-radius: 6px;
            font-size: 0.9rem;
        }
        .tabs {
            display: flex;
            gap: 4px;
            margin-bottom: 16px;
            border-bottom: 2px solid var(--border);
        }
        .tab {
            padding: 8px 16px;
            cursor: pointer;
            border-bottom: 2px solid transparent;
            margin-bottom: -2px;
            font-weight: 500;
            color: var(--text-light);
        }
        .tab.active {
            color: var(--primary);
            border-bottom-color: var(--primary);
        }
        .tab-content { display: none; }
        .tab-content.active { display: block; }
        .footer {
            text-align: center;
            padding: 20px;
            color: var(--text-light);
            font-size: 0.85rem;
            border-top: 1px solid var(--border);
            margin-top: 40px;
        }
        .legend {
            display: flex;
            gap: 16px;
            flex-wrap: wrap;
            margin: 12px 0;
            font-size: 0.85rem;
        }
        .legend-item { display: flex; align-items: center; gap: 6px; }
        .legend-dot {
            width: 12px;
            height: 12px;
            border-radius: 50%;
        }
        @media (max-width: 768px) {
            .stats-grid { grid-template-columns: repeat(2, 1fr); }
            .container { padding: 12px; }
            .header { padding: 24px 16px; }
            .header h1 { font-size: 1.5rem; }
        }
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>{{ title }}</h1>
            <div class="meta">
                {% if pathway_name %}路径: {{ pathway_name }} | {% endif %}
                {% if pathway_disease %}疾病: {{ pathway_disease }} | {% endif %}
                生成时间: {{ generated_at }}
            </div>
        </div>

        {% if filter_info %}
        <div class="filter-bar card">
            <label>筛选条件:</label>
            {% if filter_info.department %}
            <span>科室: {{ filter_info.department }}</span>
            {% endif %}
            {% if filter_info.diagnosis %}
            <span>诊断: {{ filter_info.diagnosis }}</span>
            {% endif %}
            {% if filter_info.date_range %}
            <span>日期: {{ filter_info.date_range }}</span>
            {% endif %}
            <span>共 {{ total_patients }} 位患者</span>
        </div>
        {% endif %}

        {% if conformance_summary %}
        <div class="stats-grid">
            <div class="stat-card">
                <div class="stat-value">{{ conformance_summary.total_patients }}</div>
                <div class="stat-label">总患者数</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="color: var(--success)">{{ conformance_summary.compliant_patients }}</div>
                <div class="stat-label">合规患者</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="color: var(--danger)">{{ conformance_summary.non_compliant_patients }}</div>
                <div class="stat-label">偏离患者</div>
            </div>
            <div class="stat-card">
                <div class="stat-value">{{ conformance_summary.avg_conformance_score }}%</div>
                <div class="stat-label">平均合规得分</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="color: #ef4444">{{ conformance_summary.high_severity_count }}</div>
                <div class="stat-label">重度偏离</div>
            </div>
            <div class="stat-card">
                <div class="stat-value" style="color: #f59e0b">{{ conformance_summary.medium_severity_count }}</div>
                <div class="stat-label">中度偏离</div>
            </div>
        </div>
        {% endif %}

        <div class="tabs">
            <div class="tab active" onclick="showTab('overview')">总览</div>
            <div class="tab" onclick="showTab('patients')">患者详情</div>
            {% if narratives %}<div class="tab" onclick="showTab('narratives')">LLM 叙事</div>{% endif %}
        </div>

        <div id="tab-overview" class="tab-content active">
            {% if svg_flowchart %}
            <div class="card">
                <div class="card-title">患者流程图</div>
                <div class="chart-container">
                    {{ svg_flowchart }}
                </div>
                <div class="legend">
                    <div class="legend-item"><div class="legend-dot" style="background:#90EE90"></div>入院</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#FFB6C1"></div>手术</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#DDA0DD"></div>检查</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#FFD700"></div>用药</div>
                    <div class="legend-item"><div class="legend-dot" style="background:#87CEEB"></div>出院</div>
                </div>
            </div>
            {% endif %}

            <div class="card">
                <div class="card-title">偏离类型分布</div>
                <div class="chart-container">
                    {{ deviation_stats_svg }}
                </div>
            </div>

            {% if deviation_pie_svg %}
            <div class="card">
                <div class="card-title">偏离严重程度分布</div>
                <div class="chart-container">
                    {{ deviation_pie_svg }}
                </div>
            </div>
            {% endif %}
        </div>

        <div id="tab-patients" class="tab-content">
            <div class="card">
                <div class="card-title">患者偏离详情</div>
                <div class="patient-list">
                    {% for result in conformance_results %}
                    <div class="patient-item">
                        <div class="patient-header" onclick="togglePatient(this)">
                            <div class="patient-info">
                                患者ID: {{ result.patient_id }}
                                {% if result.deviations %}
                                <span class="deviation-tag tag-{{ result.deviations[0].deviation_type.value | lower | replace(' ', '') }}">
                                    {{ result.deviations|length }} 处偏离
                                </span>
                                {% endif %}
                            </div>
                            <div>
                                <span class="patient-score {{ 'score-high' if result.conformance_score >= 80 else 'score-medium' if result.conformance_score >= 60 else 'score-low' }}">
                                    {{ result.conformance_score }}分
                                </span>
                            </div>
                        </div>
                        <div class="patient-details">
                            {% if result.deviations %}
                            <p><strong>偏离详情:</strong></p>
                            {% for dev in result.deviations %}
                            <p style="margin-top:8px;">
                                <span class="deviation-tag tag-{{ dev.deviation_type.value | lower | replace(' ', '') }}">{{ dev.deviation_type.value }}</span>
                                {% if dev.expected_node %}期望: {{ dev.expected_node }}{% endif %}
                                {% if dev.actual_node %}实际: {{ dev.actual_node }}{% endif %}
                                <br><small>{{ dev.description }}</small>
                            </p>
                            {% endfor %}
                            {% else %}
                            <p style="color: var(--success)">该患者无偏离记录</p>
                            {% endif %}
                            <p style="margin-top:12px;"><strong>期望路径:</strong></p>
                            <div class="sequence-view">
                                {% for node in result.expected_sequence %}
                                <span class="seq-node">{{ node }}</span>
                                {% if not loop.last %}<span class="seq-arrow">→</span>{% endif %}
                                {% endfor %}
                            </div>
                            <p style="margin-top:8px;"><strong>实际路径:</strong></p>
                            <div class="sequence-view">
                                {% for node in result.actual_sequence %}
                                <span class="seq-node {% if node in result.deviations|map(attribute='actual_node') or node in result.deviations|map(attribute='expected_node') %}deviation{% endif %}">{{ node }}</span>
                                {% if not loop.last %}<span class="seq-arrow">→</span>{% endif %}
                                {% endfor %}
                            </div>
                        </div>
                    </div>
                    {% endfor %}
                </div>
            </div>
        </div>

        {% if narratives %}
        <div id="tab-narratives" class="tab-content">
            <div class="card">
                <div class="card-title">LLM 偏离叙事分析</div>
                {% for narrative in narratives %}
                <div class="narrative {% if narrative.is_fallback %}fallback{% endif %}">
                    <p><strong>患者 {{ narrative.patient_id }}:</strong></p>
                    <p>{{ narrative.narrative }}</p>
                    {% if narrative.is_fallback %}
                    <p style="font-size:0.75rem;color:var(--warning);margin-top:4px;">
                        ⚠️ 系统降级模式生成 | LLM Provider: {{ narrative.llm_provider }}
                    </p>
                    {% endif %}
                </div>
                {% endfor %}
            </div>
        </div>
        {% endif %}

        <div class="footer">
            <p>Clinical Pathway Time Detective - 临床路径时间侦探</p>
            <p>Generated at {{ generated_at }}</p>
        </div>
    </div>

    <script>
        function showTab(tabName) {
            document.querySelectorAll('.tab').forEach(t => t.classList.remove('active'));
            document.querySelectorAll('.tab-content').forEach(c => c.classList.remove('active'));
            document.querySelector(`[onclick="showTab('${tabName}')"]`).classList.add('active');
            document.getElementById('tab-' + tabName).classList.add('active');
        }
        function togglePatient(el) {
            const details = el.nextElementSibling;
            details.classList.toggle('active');
        }
    </script>
</body>
</html>"""

    def _generate_deviation_stats_svg(self, summary: ConformanceCheckSummary) -> str:
        """生成偏离统计柱状图 SVG"""
        if not summary or not summary.deviation_type_counts:
            return self._generate_empty_chart("无偏离数据")

        fig, ax = plt.subplots(figsize=(6, 4), dpi=100)

        dev_types = list(summary.deviation_type_counts.keys())
        counts = list(summary.deviation_type_counts.values())
        colors = ["#ef4444", "#f59e0b", "#3b82f6", "#8b5cf6"][:len(dev_types)]

        bars = ax.bar(range(len(dev_types)), counts, color=colors)
        ax.set_xticks(range(len(dev_types)))
        ax.set_xticklabels([t[:6] for t in dev_types], rotation=30, ha="right")
        ax.set_ylabel("偏离次数")
        ax.set_title("偏离类型分布")

        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2., height,
                    f"{int(height)}",
                    ha="center", va="bottom", fontsize=9)

        plt.tight_layout()

        buf = _fig_to_svg_buf(fig)
        plt.close(fig)
        return buf

    def _generate_deviation_pie_svg(self, summary: ConformanceCheckSummary) -> str:
        """生成偏离严重程度饼图 SVG"""
        if not summary:
            return self._generate_empty_chart("无数据")

        sizes = [summary.high_severity_count, summary.medium_severity_count, summary.low_severity_count]
        labels = ["重度", "中度", "轻度"]
        colors = ["#ef4444", "#f59e0b", "#22c55e"]

        if sum(sizes) == 0:
            return self._generate_empty_chart("无偏离数据")

        fig, ax = plt.subplots(figsize=(5, 5), dpi=100)
        wedges, texts, autotexts = ax.pie(
            sizes,
            labels=labels,
            colors=colors,
            autopct="%1.0f%%",
            startangle=90,
        )
        ax.set_title("偏离严重程度分布")

        for text in texts:
            text.set_fontsize(10)
        for autotext in autotexts:
            autotext.set_fontsize(9)
            autotext.set_color("white")

        plt.tight_layout()
        buf = _fig_to_svg_buf(fig)
        plt.close(fig)
        return buf

    def _generate_empty_chart(self, message: str) -> str:
        """生成空图表占位符"""
        fig, ax = plt.subplots(figsize=(4, 3), dpi=100)
        ax.text(0.5, 0.5, message, ha="center", va="center", fontsize=12, color="#94a3b8")
        ax.axis("off")
        plt.tight_layout()
        buf = _fig_to_svg_buf(fig)
        plt.close(fig)
        return buf

    def _render_template(self, data: ReportData) -> str:
        """渲染 HTML 模板"""
        if self._env is not None:
            try:
                template = self._env.get_template("report.html")
                return template.render(**data.to_dict())
            except Exception:
                pass

        # 使用默认内联模板
        template_str = self._build_default_template()

        # 简单模板渲染
        result = template_str
        result = result.replace("{{ title }}", data.title or "")
        result = result.replace("{{ generated_at }}", (data.generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S"))

        pathway_name = data.pathway.name if data.pathway else ""
        pathway_disease = data.pathway.disease_name if data.pathway else ""
        result = result.replace("{{ pathway_name }}", pathway_name)
        result = result.replace("{{ pathway_disease }}", pathway_disease)
        result = result.replace("{{ total_patients }}", str(len(data.conformance_results)))

        # 渲染 SVG
        result = result.replace("{{ svg_flowchart }}", data.svg_flowchart)
        result = result.replace("{{ deviation_stats_svg }}", data.deviation_stats_svg)
        result = result.replace("{{ deviation_pie_svg }}", data.deviation_pie_svg)

        # 渲染 filter_info
        filter_html = ""
        if data.filter_info:
            parts = []
            if data.filter_info.get("department"):
                parts.append(f'<span>科室: {data.filter_info["department"]}</span>')
            if data.filter_info.get("diagnosis"):
                parts.append(f'<span>诊断: {data.filter_info["diagnosis"]}</span>')
            if data.filter_info.get("date_range"):
                parts.append(f'<span>日期: {data.filter_info["date_range"]}</span>')
            if parts:
                filter_html = '<label>筛选条件:</label>' + "\n            ".join(parts) + f'\n            <span>共 {len(data.conformance_results)} 位患者</span>'
        result = result.replace("{% if filter_info %}" + chr(10) + "        " + filter_html + "        {% endif %}" if filter_html else "{% if filter_info %}{% endif %}", filter_html)

        # 渲染 conformance_summary
        if data.conformance_summary:
            summary = data.conformance_summary
            result = result.replace("{{ conformance_summary.total_patients }}", str(summary.total_patients))
            result = result.replace("{{ conformance_summary.compliant_patients }}", str(summary.compliant_patients))
            result = result.replace("{{ conformance_summary.non_compliant_patients }}", str(summary.non_compliant_patients))
            result = result.replace("{{ conformance_summary.avg_conformance_score }}", str(summary.avg_conformance_score))
            result = result.replace("{{ conformance_summary.high_severity_count }}", str(summary.high_severity_count))
            result = result.replace("{{ conformance_summary.medium_severity_count }}", str(summary.medium_severity_count))
        else:
            result = result.replace("{% if conformance_summary %}", "{% if false %}")
            result = result.replace("{% endif %}", "")

        # 渲染患者列表
        patient_items = []
        for r in data.conformance_results:
            score_class = "score-high" if r.conformance_score >= 80 else "score-medium" if r.conformance_score >= 60 else "score-low"
            deviation_count = len(r.deviations)
            dev_tags = ""
            for dev in r.deviations[:3]:
                dev_type_val = dev.deviation_type.value if hasattr(dev.deviation_type, 'value') else str(dev.deviation_type)
                tag_class = "tag-sequence" if "顺序" in dev_type_val else "tag-missing" if "缺失" in dev_type_val else "tag-extra"
                dev_tags += f'<span class="deviation-tag {tag_class}">{dev_type_val}</span>'
            if deviation_count > 3:
                dev_tags += f'<span class="deviation-tag">+{deviation_count - 3} 更多</span>'

            expected_seq = " → ".join(r.expected_sequence[:8]) + (" → ..." if len(r.expected_sequence) > 8 else "")
            actual_seq = " → ".join(r.actual_sequence[:8]) + (" → ..." if len(r.actual_sequence) > 8 else "")

            patient_items.append(f'''
                    <div class="patient-item">
                        <div class="patient-header" onclick="togglePatient(this)">
                            <div class="patient-info">
                                患者ID: {r.patient_id}
                                {f'<span class="deviation-tag tag-extra">{deviation_count} 处偏离</span>' if deviation_count else ''}
                            </div>
                            <span class="patient-score {score_class}">{r.conformance_score}分</span>
                        </div>
                        <div class="patient-details">
                            {"<p><strong>偏离详情:</strong></p>" + "".join(f"<p style='margin-top:8px;'><span class='deviation-tag tag-{'sequence' if '顺序' in (d.deviation_type.value if hasattr(d.deviation_type,'value') else str(d.deviation_type)) else 'missing' if '缺失' in (d.deviation_type.value if hasattr(d.deviation_type,'value') else str(d.deviation_type)) else 'extra'}'>{d.deviation_type.value if hasattr(d.deviation_type,'value') else str(d.deviation_type)}</span>{f'期望: {d.expected_node}' if d.expected_node else ''}{f'实际: {d.actual_node}' if d.actual_node else ''}<br><small>{d.description}</small></p>" for d in r.deviations) if r.deviations else "<p style='color:var(--success)'>该患者无偏离记录</p>"}
                            <p style="margin-top:12px;"><strong>期望路径:</strong></p>
                            <div class="sequence-view">{chr(10).join(f'<span class="seq-node">{n}</span>' + ('' if i == len(r.expected_sequence)-1 else '<span class="seq-arrow">→</span>') for i, n in enumerate(r.expected_sequence[:8])) + ('...' if len(r.expected_sequence) > 8 else '')}</div>
                            <p style="margin-top:8px;"><strong>实际路径:</strong></p>
                            <div class="sequence-view">{chr(10).join(f'<span class="seq-node deviation">{n}</span>' + ('' if i == len(r.actual_sequence)-1 else '<span class="seq-arrow">→</span>') for i, n in enumerate(r.actual_sequence[:8])) + ('...' if len(r.actual_sequence) > 8 else '')}</div>
                        </div>
                    </div>''')

        result = result.replace("{% for result in conformance_results %}", "{% for result in [] %}")
        result = result.replace("{% endfor %}", "")

        # 渲染 narratives
        narrative_section = ""
        if data.narratives:
            narrative_items = []
            for n in data.narratives:
                fallback_class = "fallback" if n.is_fallback else ""
                fallback_warning = f'<p style="font-size:0.75rem;color:var(--warning);margin-top:4px;">⚠️ 系统降级模式生成 | LLM Provider: {n.llm_provider}</p>' if n.is_fallback else ""
                narrative_items.append(f'''
                <div class="narrative {fallback_class}">
                    <p><strong>患者 {n.patient_id}:</strong></p>
                    <p>{n.narrative}</p>
                    {fallback_warning}
                </div>''')
            narrative_section = f'''
            <div id="tab-narratives" class="tab-content">
                <div class="card">
                    <div class="card-title">LLM 偏离叙事分析</div>
                    {chr(10).join(narrative_items)}
                </div>
            </div>'''
        result = result.replace("{% if narratives %}", "{% if false %}")

        return result

    def generate_report(
        self,
        data: ReportData,
        output_path: Optional[str] = None,
        open_browser: bool = False,
    ) -> str:
        """
        生成 HTML 报告

        Args:
            data: 报告数据
            output_path: 输出文件路径
            open_browser: 是否在生成后打开浏览器

        Returns:
            生成的报告文件路径
        """
        output_dir = self._ensure_output_dir()
        output_file = output_path or str(output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html")

        # 设置默认生成时间
        if data.generated_at is None:
            data.generated_at = datetime.now()

        # 如果没有 SVG 图表且有汇总数据，则生成
        if not data.deviation_stats_svg and data.conformance_summary:
            data.deviation_stats_svg = self._generate_deviation_stats_svg(data.conformance_summary)

        if not data.deviation_pie_svg and data.conformance_summary:
            data.deviation_pie_svg = self._generate_deviation_pie_svg(data.conformance_summary)

        # 渲染 HTML
        html_content = self._render_template(data)

        # 写入文件
        with open(output_file, "w", encoding="utf-8") as f:
            f.write(html_content)

        if open_browser:
            import webbrowser
            webbrowser.open(f"file://{os.path.abspath(output_file)}")

        return output_file

    def generate_from_results(
        self,
        conformance_results: list[ConformanceResult],
        pathway: StandardPathway,
        process_discovery: Optional[ProcessDiscoveryResult] = None,
        narratives: Optional[list[NarrativeResult]] = None,
        summary: Optional[ConformanceCheckSummary] = None,
        filter_info: Optional[dict] = None,
        output_path: Optional[str] = None,
        svg_flowchart: str = "",
    ) -> str:
        """
        从分析结果生成报告

        Args:
            conformance_results: 合规性检查结果
            pathway: 标准临床路径
            process_discovery: 流程发现结果
            narratives: LLM 叙事结果
            summary: 汇总数据
            filter_info: 筛选信息
            output_path: 输出路径
            svg_flowchart: SVG 流程图

        Returns:
            报告文件路径
        """
        if summary is None:
            from .conformance import ConformanceChecker
            checker = ConformanceChecker(pathway)
            summary = checker.get_summary(conformance_results)

        data = ReportData(
            title=f"临床路径偏离分析报告 - {pathway.name}",
            pathway=pathway,
            conformance_results=conformance_results,
            conformance_summary=summary,
            process_discovery=process_discovery,
            narratives=narratives or [],
            svg_flowchart=svg_flowchart,
            filter_info=filter_info or {},
        )

        return self.generate_report(data, output_path)


def _fig_to_svg_buf(fig: plt.Figure) -> str:
    """将 matplotlib Figure 转换为 SVG 字符串"""
    buf = BytesIO()
    fig.savefig(buf, format="svg", bbox_inches="tight", facecolor=fig.get_facecolor())
    buf.seek(0)
    svg_str = buf.read().decode("utf-8")
    buf.close()
    return svg_str


from io import BytesIO


class MarkdownExporter:
    """
    Markdown 报告导出器
    生成纯文本 Markdown 格式的偏离分析报告
    """

    def __init__(self, output_dir: Optional[str] = None):
        """
        初始化 Markdown 导出器

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = output_dir or "output"

    def _ensure_output_dir(self, output_dir: Optional[str] = None) -> Path:
        """确保输出目录存在"""
        dir_path = Path(output_dir or self.output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    def generate_report(
        self,
        data: ReportData,
        output_path: Optional[str] = None,
    ) -> str:
        """
        生成 Markdown 报告

        Args:
            data: 报告数据
            output_path: 输出文件路径

        Returns:
            生成的报告文件路径
        """
        output_dir = self._ensure_output_dir()
        output_file = output_path or str(output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md")

        if data.generated_at is None:
            data.generated_at = datetime.now()

        content = self._build_markdown(data)

        with open(output_file, "w", encoding="utf-8") as f:
            f.write(content)

        return output_file

    def generate_from_results(
        self,
        conformance_results: list[ConformanceResult],
        pathway: StandardPathway,
        process_discovery: Optional[ProcessDiscoveryResult] = None,
        narratives: Optional[list[NarrativeResult]] = None,
        summary: Optional[ConformanceCheckSummary] = None,
        filter_info: Optional[dict] = None,
        output_path: Optional[str] = None,
        svg_flowchart: str = "",
    ) -> str:
        """
        从分析结果生成 Markdown 报告

        Args:
            conformance_results: 合规性检查结果
            pathway: 标准临床路径
            process_discovery: 流程发现结果
            narratives: LLM 叙事结果
            summary: 汇总数据
            filter_info: 筛选信息
            output_path: 输出路径
            svg_flowchart: SVG 流程图

        Returns:
            报告文件路径
        """
        if summary is None:
            from .conformance import ConformanceChecker
            checker = ConformanceChecker(pathway)
            summary = checker.get_summary(conformance_results)

        data = ReportData(
            title=f"临床路径偏离分析报告 - {pathway.name}",
            pathway=pathway,
            conformance_results=conformance_results,
            conformance_summary=summary,
            process_discovery=process_discovery,
            narratives=narratives or [],
            svg_flowchart=svg_flowchart,
            filter_info=filter_info or {},
        )

        return self.generate_report(data, output_path)

    def _build_markdown(self, data: ReportData) -> str:
        """构建 Markdown 内容"""
        lines = []

        # 标题
        lines.append(f"# {data.title}")
        lines.append("")

        # 元信息
        generated_at = (data.generated_at or datetime.now()).strftime("%Y-%m-%d %H:%M:%S")
        lines.append(f"**生成时间**: {generated_at}")
        if data.pathway:
            lines.append(f"**标准路径**: {data.pathway.name}")
            lines.append(f"**疾病**: {data.pathway.disease_name}")
        if data.filter_info:
            if data.filter_info.get("department"):
                lines.append(f"**科室**: {data.filter_info['department']}")
            if data.filter_info.get("diagnosis"):
                lines.append(f"**诊断**: {data.filter_info['diagnosis']}")
            if data.filter_info.get("date_range"):
                lines.append(f"**日期范围**: {data.filter_info['date_range']}")
        lines.append("")

        # 汇总统计
        if data.conformance_summary:
            summary = data.conformance_summary
            lines.append("## 汇总统计")
            lines.append("")
            lines.append(f"- **总患者数**: {summary.total_patients}")
            lines.append(f"- **合规患者**: {summary.compliant_patients} ({summary.compliant_patients/summary.total_patients*100:.1f}%)" if summary.total_patients > 0 else "- **合规患者**: 0")
            lines.append(f"- **不合规患者**: {summary.non_compliant_patients} ({summary.non_compliant_patients/summary.total_patients*100:.1f}%)" if summary.total_patients > 0 else "- **不合规患者**: 0")
            lines.append(f"- **平均合规得分**: {summary.avg_conformance_score}%")
            lines.append("")
            lines.append("### 偏离类型分布")
            lines.append("")
            if summary.deviation_type_counts:
                for dev_type, count in summary.deviation_type_counts.items():
                    lines.append(f"- **{dev_type}**: {count}")
            else:
                lines.append("*无偏离记录*")
            lines.append("")
            lines.append("### 严重程度分布")
            lines.append("")
            lines.append(f"- **重度偏离**: {summary.high_severity_count}")
            lines.append(f"- **中度偏离**: {summary.medium_severity_count}")
            lines.append(f"- **轻度偏离**: {summary.low_severity_count}")
            lines.append("")

        # 流程图（如果可用）
        if data.svg_flowchart:
            lines.append("## 患者流程图")
            lines.append("")
            lines.append("*流程图请参考 HTML 报告中的交互式版本*")
            lines.append("")

        # 患者详情
        lines.append("## 患者偏离详情")
        lines.append("")
        for result in data.conformance_results:
            score_label = "合规" if result.is_compliant else "不合规"
            lines.append(f"### 患者 {result.patient_id}")
            lines.append("")
            lines.append(f"- **合规得分**: {result.conformance_score}%")
            lines.append(f"- **状态**: {score_label}")
            lines.append(f"- **偏离数量**: {len(result.deviations)}")
            if result.deviations:
                lines.append("")
                lines.append("**偏离详情**:")
                for dev in result.deviations:
                    dev_type_val = dev.deviation_type.value if hasattr(dev.deviation_type, 'value') else str(dev.deviation_type)
                    lines.append(f"- **{dev_type_val}**")
                    if dev.expected_node:
                        lines.append(f"  - 期望步骤: {dev.expected_node}")
                    if dev.actual_node:
                        lines.append(f"  - 实际步骤: {dev.actual_node}")
                    if dev.description:
                        lines.append(f"  - 说明: {dev.description}")
            lines.append("")
            lines.append(f"**期望路径**: `{' -> '.join(result.expected_sequence)}`")
            lines.append("")
            lines.append(f"**实际路径**: `{' -> '.join(result.actual_sequence)}`")
            lines.append("")
            lines.append("---")
            lines.append("")

        # LLM 叙事
        if data.narratives:
            lines.append("## LLM 偏离叙事分析")
            lines.append("")
            for n in data.narratives:
                lines.append(f"### 患者 {n.patient_id}")
                lines.append("")
                lines.append(n.narrative)
                if n.is_fallback:
                    lines.append("")
                    lines.append(f"*（降级模式生成 | LLM Provider: {n.llm_provider}）*")
                lines.append("")
                lines.append("---")
                lines.append("")

        # 页脚
        lines.append("")
        lines.append("---")
        lines.append("")
        lines.append("*Clinical Pathway Time Detective - 临床路径时间侦探*")

        return "\n".join(lines)


class PDFExporter:
    """
    PDF 报告导出器
    使用 weasyprint 或 pdfkit 生成 PDF 格式的报告
    """

    def __init__(self, output_dir: Optional[str] = None):
        """
        初始化 PDF 导出器

        Args:
            output_dir: 输出目录路径
        """
        self.output_dir = output_dir or "output"
        self._pdf_backend: Optional[str] = None
        self._init_pdf_backend()

    def _init_pdf_backend(self) -> None:
        """初始化 PDF 后端"""
        # 尝试 weasyprint
        try:
            import weasyprint
            self._pdf_backend = "weasyprint"
            return
        except ImportError:
            pass

        # 尝试 pdfkit
        try:
            import pdfkit
            self._pdf_backend = "pdfkit"
            return
        except ImportError:
            pass

        self._pdf_backend = None

    def _ensure_output_dir(self, output_dir: Optional[str] = None) -> Path:
        """确保输出目录存在"""
        dir_path = Path(output_dir or self.output_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        return dir_path

    def _generate_html_for_pdf(self, data: ReportData) -> str:
        """生成用于 PDF 的 HTML 内容"""
        from .reporter import HTMLReporter
        html_reporter = HTMLReporter(output_dir=self.output_dir)

        if data.generated_at is None:
            data.generated_at = datetime.now()

        if not data.deviation_stats_svg and data.conformance_summary:
            data.deviation_stats_svg = html_reporter._generate_deviation_stats_svg(data.conformance_summary)

        if not data.deviation_pie_svg and data.conformance_summary:
            data.deviation_pie_svg = html_reporter._generate_deviation_pie_svg(data.conformance_summary)

        return html_reporter._render_template(data)

    def generate_report(
        self,
        data: ReportData,
        output_path: Optional[str] = None,
    ) -> str:
        """
        生成 PDF 报告

        Args:
            data: 报告数据
            output_path: 输出文件路径

        Returns:
            生成的报告文件路径
        """
        if self._pdf_backend is None:
            raise RuntimeError(
                "PDF 导出需要安装 weasyprint 或 pdfkit。\n"
                "请运行: pip install weasyprint 或 pip install pdfkit\n"
                "或使用 --format html 生成 HTML 报告后手动打印为 PDF"
            )

        output_dir = self._ensure_output_dir()

        # 先转换为 HTML
        if data.generated_at is None:
            data.generated_at = datetime.now()

        # 生成临时 HTML 文件
        html_content = self._generate_html_for_pdf(data)
        temp_html_path = output_dir / f"_temp_pdf_{datetime.now().strftime('%Y%m%d_%H%M%S')}.html"
        with open(temp_html_path, "w", encoding="utf-8") as f:
            f.write(html_content)

        # 确定 PDF 输出路径
        if output_path:
            pdf_path = output_path if output_path.endswith(".pdf") else output_path + ".pdf"
        else:
            pdf_path = str(output_dir / f"report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf")

        try:
            if self._pdf_backend == "weasyprint":
                import weasyprint
                html = weasyprint.HTML(filename=str(temp_html_path))
                html.write_pdf(pdf_path)
            elif self._pdf_backend == "pdfkit":
                import pdfkit
                pdfkit.from_file(str(temp_html_path), pdf_path)
        finally:
            # 清理临时 HTML 文件
            if temp_html_path.exists():
                temp_html_path.unlink()

        return pdf_path

    def generate_from_results(
        self,
        conformance_results: list[ConformanceResult],
        pathway: StandardPathway,
        process_discovery: Optional[ProcessDiscoveryResult] = None,
        narratives: Optional[list[NarrativeResult]] = None,
        summary: Optional[ConformanceCheckSummary] = None,
        filter_info: Optional[dict] = None,
        output_path: Optional[str] = None,
        svg_flowchart: str = "",
    ) -> str:
        """
        从分析结果生成 PDF 报告

        Args:
            conformance_results: 合规性检查结果
            pathway: 标准临床路径
            process_discovery: 流程发现结果
            narratives: LLM 叙事结果
            summary: 汇总数据
            filter_info: 筛选信息
            output_path: 输出路径
            svg_flowchart: SVG 流程图

        Returns:
            报告文件路径
        """
        if summary is None:
            from .conformance import ConformanceChecker
            checker = ConformanceChecker(pathway)
            summary = checker.get_summary(conformance_results)

        data = ReportData(
            title=f"临床路径偏离分析报告 - {pathway.name}",
            pathway=pathway,
            conformance_results=conformance_results,
            conformance_summary=summary,
            process_discovery=process_discovery,
            narratives=narratives or [],
            svg_flowchart=svg_flowchart,
            filter_info=filter_info or {},
        )

        return self.generate_report(data, output_path)
