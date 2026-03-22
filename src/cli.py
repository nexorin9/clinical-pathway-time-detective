"""
CLI 主程序入口 - 临床路径时间侦探
使用 Click 实现命令行界面，支持所有分析功能
"""

import json
import os
import sys
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import click

# 导入项目模块
from .loaders import (
    CSVTrajectoryLoader,
    StandardPathwayLoader,
    get_builtin_pathway,
)
from .process_mining import ProcessDiscoverer, discover_process_from_traces
from .conformance import ConformanceChecker
from .narrator import DeviationNarrator, LLMProvider
from .reporter import HTMLReporter, MarkdownExporter, PDFExporter

# 版本信息
__version__ = "0.1.0"
__app_name__ = "Clinical Pathway Time Detective"


def setup_logging(level: str = "INFO", log_to_file: bool = True) -> None:
    """配置日志"""
    from .config import setup_logging as config_setup_logging

    config_setup_logging(level=level, log_to_file=log_to_file)


def load_demo_data() -> tuple:
    """
    加载演示数据

    Returns:
        (轨迹列表, 标准路径)
    """
    # 使用内置标准路径
    pathway = get_builtin_pathway("acute_appendicitis")

    # 创建模拟的患者轨迹数据
    from .models import PatientTrace, ClinicalEvent, EventType
    from datetime import timedelta

    base_time = datetime(2024, 1, 15, 9, 0, 0)

    # 生成30条模拟轨迹，包含各种偏离情况
    traces = []
    patients_data: list[Dict[str, Any]] = [
        # 正常轨迹（10人）
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        {"deviations": 0, "extra_steps": 0},
        # 缺失步骤（5人）
        {"deviations": 1, "missing_step": "影像学检查", "extra_steps": 0},
        {"deviations": 1, "missing_step": "术前准备", "extra_steps": 0},
        {"deviations": 1, "missing_step": "术后用药", "extra_steps": 0},
        {"deviations": 1, "missing_step": "实验室检查", "extra_steps": 0},
        {"deviations": 1, "missing_step": "术后监测", "extra_steps": 0},
        # 顺序偏离（5人）
        {"deviations": 1, "sequence_swap": True, "extra_steps": 0},
        {"deviations": 1, "sequence_swap": True, "extra_steps": 0},
        {"deviations": 1, "sequence_swap": True, "extra_steps": 0},
        {"deviations": 1, "sequence_swap": True, "extra_steps": 0},
        {"deviations": 1, "sequence_swap": True, "extra_steps": 0},
        # 额外步骤（5人）
        {"deviations": 1, "extra_steps": 1},
        {"deviations": 1, "extra_steps": 2},
        {"deviations": 1, "extra_steps": 1},
        {"deviations": 1, "extra_steps": 2},
        {"deviations": 1, "extra_steps": 1},
        # 混合偏离（5人）
        {"deviations": 2, "missing_step": "术后用药", "extra_steps": 1},
        {"deviations": 2, "sequence_swap": True, "extra_steps": 1},
        {"deviations": 2, "missing_step": "影像学检查", "extra_steps": 1},
        {"deviations": 2, "sequence_swap": True, "missing_step": "实验室检查"},
        {"deviations": 3, "sequence_swap": True, "missing_step": "术后监测", "extra_steps": 1},
    ]

    for i, patient_info in enumerate(patients_data):
        patient_id = f"P{str(i+1).zfill(3)}"
        events = []
        current_time = base_time + timedelta(days=i % 5, hours=i % 8)

        # 标准顺序：入院 -> 实验室检查 -> 影像学检查 -> 术前准备 -> 手术 -> 术后监测 -> 术后用药 -> 出院
        standard_sequence = [
            ("入院", EventType.ADMISSION, current_time),
            ("实验室检查", EventType.LAB_TEST, current_time + timedelta(hours=2)),
            ("影像学检查", EventType.IMAGING, current_time + timedelta(hours=3)),
            ("术前准备", EventType.OTHER, current_time + timedelta(hours=5)),
            ("手术治疗", EventType.SURGERY, current_time + timedelta(days=1)),
            ("术后监测", EventType.NURSING, current_time + timedelta(days=1, hours=2)),
            ("术后用药", EventType.MEDICATION, current_time + timedelta(days=1, hours=3)),
            ("出院评估", EventType.DISCHARGE, current_time + timedelta(days=3)),
        ]

        # 处理偏离类型
        missing_step = patient_info.get("missing_step")
        sequence_swap = patient_info.get("sequence_swap")
        extra_count = patient_info.get("extra_steps", 0)

        # 构建事件列表
        if sequence_swap and i % 2 == 0:
            # 交换 影像学检查 和 实验室检查 的顺序
            std_seq_copy = standard_sequence.copy()
            for idx, (name, etype, t) in enumerate(std_seq_copy):
                if name == "实验室检查":
                    std_seq_copy[idx] = ("影像学检查", EventType.IMAGING, t)
                elif name == "影像学检查":
                    std_seq_copy[idx] = ("实验室检查", EventType.LAB_TEST, t)
            standard_sequence = std_seq_copy

        # 添加标准步骤
        skipped_steps = set()
        if missing_step:
            # 跳过的步骤
            for name, etype, t in standard_sequence:
                if name != missing_step:
                    events.append(ClinicalEvent(
                        patient_id=patient_id,
                        event_type=etype,
                        event_name=name,
                        department="普外科",
                        timestamp=t,
                        duration_minutes=30,
                    ))
                else:
                    skipped_steps.add(name)
        else:
            for name, etype, t in standard_sequence:
                events.append(ClinicalEvent(
                    patient_id=patient_id,
                    event_type=etype,
                    event_name=name,
                    department="普外科",
                    timestamp=t,
                    duration_minutes=30,
                ))

        # 添加额外步骤
        if extra_count > 0:
            extra_time = current_time + timedelta(hours=4)
            for j in range(extra_count):
                events.append(ClinicalEvent(
                    patient_id=patient_id,
                    event_type=EventType.CONSULTATION,
                    event_name="会诊" if j == 0 else "额外检查",
                    department="普外科",
                    timestamp=extra_time + timedelta(hours=j),
                    duration_minutes=20,
                ))

        # 创建患者轨迹
        trace = PatientTrace(
            patient_id=patient_id,
            name=f"患者{i+1}",
            age=30 + (i % 40),
            gender="男" if i % 2 == 0 else "女",
            admission_date=current_time,
            discharge_date=current_time + timedelta(days=3),
            primary_diagnosis="急性阑尾炎",
            department="普外科",
            events=sorted(events, key=lambda e: e.timestamp),
        )
        traces.append(trace)

    return traces, pathway


@click.group()
@click.version_option(version=__version__, prog_name=__app_name__)
@click.option("--verbose", "-v", is_flag=True, help="显示详细输出")
@click.option(
    "--log-level",
    type=click.Choice(["DEBUG", "INFO", "WARNING", "ERROR"], case_sensitive=False),
    default=None,
    help="日志级别（默认: verbose时为DEBUG，否则为INFO）",
)
@click.pass_context
def cli(ctx: click.Context, verbose: bool, log_level: Optional[str]) -> None:
    """临床路径时间侦探 - 从HIS提取患者住院轨迹，与标准临床路径对比，用LLM生成偏离叙事报告"""
    ctx.ensure_object(dict)
    ctx.obj["verbose"] = verbose

    # 确定日志级别
    if log_level:
        effective_level = log_level
    elif verbose:
        effective_level = "DEBUG"
    else:
        effective_level = "INFO"

    setup_logging(level=effective_level, log_to_file=True)


@cli.command("analyze")
@click.option(
    "--trajectory", "-t",
    type=click.Path(exists=True),
    required=True,
    help="患者轨迹 CSV/Excel 文件路径",
)
@click.option(
    "--pathway", "-p",
    type=str,
    required=True,
    help="标准临床路径 (acute_appendicitis/cholecystectomy/cap) 或 JSON/YAML 文件路径",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default="./output",
    help="输出目录路径",
)
@click.option(
    "--llm-model",
    type=str,
    default="mock",
    help="LLM 模型 (mock/anthropic/openai)",
)
@click.option(
    "--llm-provider",
    type=str,
    default="mock",
    help="LLM 提供商",
)
@click.pass_context
def analyze(
    ctx: click.Context,
    trajectory: str,
    pathway: str,
    output: str,
    llm_model: str,
    llm_provider: str,
) -> None:
    """分析患者轨迹与标准临床路径的偏离情况"""
    verbose = ctx.obj.get("verbose", False)
    logger = logging.getLogger(__name__)

    try:
        # 加载轨迹数据
        logger.info(f"正在加载轨迹数据: {trajectory}")
        loader = CSVTrajectoryLoader(trajectory)
        traces = loader.load()
        logger.info(f"已加载 {len(traces)} 条患者轨迹")

        # 加载标准路径
        logger.info(f"正在加载标准路径: {pathway}")
        if pathway in ["acute_appendicitis", "cholecystectomy", "cap"]:
            standard_pathway = get_builtin_pathway(pathway)
        else:
            pathway_loader = StandardPathwayLoader(pathway)
            standard_pathway = pathway_loader.load()
        logger.info(f"已加载标准路径: {standard_pathway.name}")

        # 流程发现
        logger.info("正在进行流程发现...")
        discoverer = ProcessDiscoverer(traces)
        process_result = discoverer.discover(method="heuristics")

        # 导出 DOT 图
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)
        dot_path = output_dir / "process.dot"
        discoverer.export_dot(str(dot_path), method="heuristics")
        logger.info(f"流程图已保存: {dot_path}")

        # 合规性检查
        logger.info("正在进行合规性检查...")
        checker = ConformanceChecker(standard_pathway)
        results = checker.check_patients(traces)

        # 生成汇总
        summary = checker.get_summary(results)
        logger.info(f"合规性检查完成:")
        logger.info(f"  - 总患者数: {summary.total_patients}")
        logger.info(f"  - 合规患者: {summary.compliant_patients}")
        logger.info(f"  - 不合规患者: {summary.non_compliant_patients}")
        logger.info(f"  - 平均合规得分: {summary.avg_conformance_score}%")

        # LLM 叙事生成
        logger.info(f"正在生成偏离叙事 (provider: {llm_provider}, model: {llm_model})...")
        narrator = DeviationNarrator(provider=llm_provider, model=llm_model)
        narratives = narrator.narrate_batch(results, standard_pathway)
        logger.info(f"已生成 {len(narratives)} 条偏离叙事")

        # 生成报告
        logger.info("正在生成 HTML 报告...")
        reporter = HTMLReporter(output_dir=str(output_dir))
        svg_path = output_dir / "process.svg"
        report_path = reporter.generate_from_results(
            conformance_results=results,
            pathway=standard_pathway,
            process_discovery=process_result,
            narratives=narratives,
            summary=summary,
            output_path=str(output_dir / "report.html"),
        )
        logger.info(f"报告已生成: {report_path}")

        # 保存偏离结果 JSON
        deviations_path = output_dir / "deviations.json"
        with open(deviations_path, "w", encoding="utf-8") as f:
            json.dump(checker.export_deviations_json(results), f, ensure_ascii=False, indent=2)
        logger.info(f"偏离数据已保存: {deviations_path}")

        click.echo(f"\n分析完成！")
        click.echo(f"  报告: {report_path}")
        click.echo(f"  流程图: {dot_path}")
        click.echo(f"  偏离数据: {deviations_path}")

    except FileNotFoundError as e:
        logger.error(f"文件未找到: {e}")
        click.echo(f"错误: 文件未找到 - {e}", err=True)
        sys.exit(1)
    except Exception as e:
        logger.error(f"分析失败: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        click.echo(f"错误: {e}", err=True)
        sys.exit(1)


@cli.command("report")
@click.option(
    "--trajectory", "-t",
    type=click.Path(exists=True),
    required=True,
    help="患者轨迹 CSV/Excel 文件路径",
)
@click.option(
    "--pathway", "-p",
    type=str,
    required=True,
    help="标准临床路径或 JSON/YAML 文件路径",
)
@click.option(
    "--output", "-o",
    type=click.Path(),
    default="./output",
    help="输出目录路径",
)
@click.option(
    "--format", "-f",
    type=click.Choice(["html", "markdown", "pdf"]),
    default="html",
    help="报告格式",
)
@click.pass_context
def report(
    ctx: click.Context,
    trajectory: str,
    pathway: str,
    output: str,
    format: str,
) -> None:
    """生成偏离分析报告"""
    verbose = ctx.obj.get("verbose", False)
    logger = logging.getLogger(__name__)

    try:
        # 加载轨迹数据
        logger.info(f"正在加载轨迹数据: {trajectory}")
        loader = CSVTrajectoryLoader(trajectory)
        traces = loader.load()
        logger.info(f"已加载 {len(traces)} 条患者轨迹")

        # 加载标准路径
        logger.info(f"正在加载标准路径: {pathway}")
        if pathway in ["acute_appendicitis", "cholecystectomy", "cap"]:
            standard_pathway = get_builtin_pathway(pathway)
        else:
            pathway_loader = StandardPathwayLoader(pathway)
            standard_pathway = pathway_loader.load()

        # 流程发现
        logger.info("正在进行流程发现...")
        discoverer = ProcessDiscoverer(traces)
        process_result = discoverer.discover(method="heuristics")

        # 合规性检查
        logger.info("正在进行合规性检查...")
        checker = ConformanceChecker(standard_pathway)
        results = checker.check_patients(traces)
        summary = checker.get_summary(results)

        # 生成报告
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)

        reporter = HTMLReporter(output_dir=str(output_dir))

        if format == "html":
            report_path = reporter.generate_from_results(
                conformance_results=results,
                pathway=standard_pathway,
                process_discovery=process_result,
                summary=summary,
                output_path=str(output_dir / "report.html"),
            )
            logger.info(f"HTML 报告已生成: {report_path}")
            click.echo(f"报告已生成: {report_path}")
        elif format == "markdown":
            md_exporter = MarkdownExporter(output_dir=str(output_dir))
            report_path = md_exporter.generate_from_results(
                conformance_results=results,
                pathway=standard_pathway,
                process_discovery=process_result,
                narratives=None,
                summary=summary,
                output_path=str(output_dir / "report.md"),
            )
            logger.info(f"Markdown 报告已生成: {report_path}")
            click.echo(f"报告已生成: {report_path}")
        elif format == "pdf":
            pdf_exporter = PDFExporter(output_dir=str(output_dir))
            try:
                report_path = pdf_exporter.generate_from_results(
                    conformance_results=results,
                    pathway=standard_pathway,
                    process_discovery=process_result,
                    narratives=None,
                    summary=summary,
                    output_path=str(output_dir / "report.pdf"),
                )
                logger.info(f"PDF 报告已生成: {report_path}")
                click.echo(f"报告已生成: {report_path}")
            except RuntimeError as e:
                logger.error(f"PDF 生成失败: {e}")
                click.echo(f"错误: {e}", err=True)
                # 回退到 HTML
                html_path = reporter.generate_from_results(
                    conformance_results=results,
                    pathway=standard_pathway,
                    process_discovery=process_result,
                    summary=summary,
                    output_path=str(output_dir / "report.html"),
                )
                click.echo(f"已生成 HTML 报告替代: {html_path}")
                click.echo(f"请在浏览器中打开 {html_path} 并打印为 PDF")

    except Exception as e:
        logger.error(f"报告生成失败: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        click.echo(f"错误: {e}", err=True)
        sys.exit(1)


@cli.command("demo")
@click.option(
    "--output", "-o",
    type=click.Path(),
    default="./output",
    help="输出目录路径",
)
@click.option(
    "--llm-model",
    type=str,
    default="mock",
    help="LLM 模型 (mock/anthropic/openai)",
)
@click.option(
    "--llm-provider",
    type=str,
    default="mock",
    help="LLM 提供商",
)
@click.pass_context
def demo(
    ctx: click.Context,
    output: str,
    llm_model: str,
    llm_provider: str,
) -> None:
    """使用内置示例数据演示完整流程"""
    verbose = ctx.obj.get("verbose", False)
    logger = logging.getLogger(__name__)

    click.echo("=" * 60)
    click.echo("临床路径时间侦探 - 演示模式")
    click.echo("=" * 60)

    try:
        # 加载演示数据
        click.echo("\n[1/5] 正在加载演示数据...")
        traces, standard_pathway = load_demo_data()
        logger.info(f"已加载 {len(traces)} 条演示轨迹")
        logger.info(f"标准路径: {standard_pathway.name}")
        click.echo(f"  已加载 {len(traces)} 条患者轨迹")
        click.echo(f"  标准路径: {standard_pathway.name} ({standard_pathway.disease_name})")

        # 流程发现
        click.echo("\n[2/5] 正在进行流程发现...")
        discoverer = ProcessDiscoverer(traces)
        process_result = discoverer.discover(method="heuristics")
        logger.info(f"发现 {len(process_result.activities)} 个活动")
        logger.info(f"发现 {len(process_result.transitions)} 个转换关系")
        click.echo(f"  发现 {len(process_result.activities)} 个活动")
        click.echo(f"  发现 {len(process_result.transitions)} 个转换关系")

        # 导出流程图
        output_dir = Path(output)
        output_dir.mkdir(parents=True, exist_ok=True)
        dot_path = output_dir / "demo_process.dot"
        discoverer.export_dot(str(dot_path), method="heuristics")
        click.echo(f"  流程图已保存: {dot_path}")

        # 合规性检查
        click.echo("\n[3/5] 正在进行合规性检查...")
        checker = ConformanceChecker(standard_pathway)
        results = checker.check_patients(traces)
        summary = checker.get_summary(results)
        logger.info(f"合规性检查完成: 平均得分 {summary.avg_conformance_score}%")
        click.echo(f"  总患者数: {summary.total_patients}")
        if summary.total_patients > 0:
            click.echo(f"  合规患者: {summary.compliant_patients} ({summary.compliant_patients/summary.total_patients*100:.1f}%)")
            click.echo(f"  不合规患者: {summary.non_compliant_patients} ({summary.non_compliant_patients/summary.total_patients*100:.1f}%)")
        else:
            click.echo(f"  合规患者: 0 (0.0%)")
            click.echo(f"  不合规患者: 0 (0.0%)")
        click.echo(f"  平均合规得分: {summary.avg_conformance_score}%")
        if summary.deviation_type_counts:
            click.echo("  偏离类型分布:")
            for dev_type, count in summary.deviation_type_counts.items():
                click.echo(f"    - {dev_type}: {count}")

        # LLM 叙事生成
        click.echo(f"\n[4/5] 正在生成偏离叙事 (provider: {llm_provider}, model: {llm_model})...")
        narrator = DeviationNarrator(provider=llm_provider, model=llm_model)
        narratives = narrator.narrate_batch(results, standard_pathway)
        logger.info(f"已生成 {len(narratives)} 条偏离叙事")
        click.echo(f"  已生成 {len(narratives)} 条偏离叙事")

        # 显示部分叙事示例
        if narratives:
            click.echo("\n  偏离叙事示例:")
            for n in narratives[:3]:
                click.echo(f"    患者 {n.patient_id}:")
                # 显示前100字符
                narrative_preview = n.narrative[:100].replace("\n", " ")
                click.echo(f"      {narrative_preview}...")
                if n.is_fallback:
                    click.echo(f"      (降级模式生成)")

        # 生成报告
        click.echo("\n[5/5] 正在生成 HTML 报告...")
        reporter = HTMLReporter(output_dir=str(output_dir))
        report_path = reporter.generate_from_results(
            conformance_results=results,
            pathway=standard_pathway,
            process_discovery=process_result,
            narratives=narratives,
            summary=summary,
            output_path=str(output_dir / "demo_report.html"),
        )
        logger.info(f"报告已生成: {report_path}")
        click.echo(f"  报告已生成: {report_path}")

        # 保存偏离结果 JSON
        deviations_path = output_dir / "demo_deviations.json"
        with open(deviations_path, "w", encoding="utf-8") as f:
            json.dump(checker.export_deviations_json(results), f, ensure_ascii=False, indent=2)
        click.echo(f"  偏离数据已保存: {deviations_path}")

        click.echo("\n" + "=" * 60)
        click.echo("演示完成！")
        click.echo("=" * 60)
        click.echo(f"\n查看报告: {report_path}")
        click.echo(f"流程图文件: {dot_path}")

    except Exception as e:
        logger.error(f"演示失败: {e}")
        if verbose:
            import traceback
            traceback.print_exc()
        click.echo(f"错误: {e}", err=True)
        sys.exit(1)


def _generate_markdown_report(
    results: list[Any],
    summary: Any,
    pathway: Any,
) -> str:
    """生成 Markdown 格式的报告"""
    lines = [
        f"# {pathway.name} - 临床路径偏离分析报告",
        "",
        f"**生成时间**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"**标准路径**: {pathway.name}",
        f"**疾病**: {pathway.disease_name}",
        "",
        "## 汇总统计",
        "",
        f"- **总患者数**: {summary.total_patients}",
        f"- **合规患者**: {summary.compliant_patients} ({summary.compliant_patients/summary.total_patients*100:.1f}%)" if summary.total_patients > 0 else "- **合规患者**: 0 (0.0%)",
        f"- **不合规患者**: {summary.non_compliant_patients} ({summary.non_compliant_patients/summary.total_patients*100:.1f}%)" if summary.total_patients > 0 else "- **不合规患者**: 0 (0.0%)",
        f"- **平均合规得分**: {summary.avg_conformance_score}%",
        "",
    ]

    if summary.deviation_type_counts:
        lines.append("### 偏离类型分布")
        lines.append("")
        for dev_type, count in summary.deviation_type_counts.items():
            lines.append(f"- **{dev_type}**: {count}")
        lines.append("")

    lines.append("## 患者详情")
    lines.append("")
    for result in results:
        lines.append(f"### 患者 {result.patient_id}")
        lines.append("")
        lines.append(f"- **合规得分**: {result.conformance_score}%")
        lines.append(f"- **是否合规**: {'是' if result.is_compliant else '否'}")
        lines.append(f"- **偏离数量**: {len(result.deviations)}")
        if result.deviations:
            lines.append("")
            lines.append("**偏离详情**:")
            for dev in result.deviations:
                lines.append(f"- {dev.deviation_type.value}: {dev.description}")
        lines.append("")
        lines.append(f"**期望路径**: `{' -> '.join(result.expected_sequence)}`")
        lines.append("")
        lines.append(f"**实际路径**: `{' -> '.join(result.actual_sequence)}`")
        lines.append("")
        lines.append("---")
        lines.append("")

    return "\n".join(lines)


# 便捷函数：用于其他模块调用
def run_demo(output_dir: str = "./output", llm_provider: str = "mock", llm_model: str = "mock") -> str:
    """运行演示（供其他模块调用）"""
    traces, standard_pathway = load_demo_data()
    discoverer = ProcessDiscoverer(traces)
    process_result = discoverer.discover(method="heuristics")
    checker = ConformanceChecker(standard_pathway)
    results = checker.check_patients(traces)
    summary = checker.get_summary(results)
    narrator = DeviationNarrator(provider=llm_provider, model=llm_model)
    narratives = narrator.narrate_batch(results, standard_pathway)

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    reporter = HTMLReporter(output_dir=str(output_path))
    return reporter.generate_from_results(
        conformance_results=results,
        pathway=standard_pathway,
        process_discovery=process_result,
        narratives=narratives,
        summary=summary,
        output_path=str(output_path / "demo_report.html"),
    )


if __name__ == "__main__":
    cli()
