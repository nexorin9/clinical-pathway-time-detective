"""
偏离叙事生成器 - LLM 解释偏离原因
将偏离节点列表输给 LLM，生成自然语言的偏离叙事报告
"""

import os
import uuid
from dataclasses import dataclass, field
from typing import Any, Optional, Callable

from .models import (
    ConformanceResult,
    Deviation,
    DeviationType,
    PatientTrace,
    Severity,
    StandardPathway,
)


class LLMProvider(str):
    """LLM 提供商"""
    ANTHROPIC = "anthropic"
    OPENAI = "openai"
    MOCK = "mock"


@dataclass
class NarrativeResult:
    """叙事生成结果"""
    patient_id: str
    deviation_id: str
    narrative: str
    llm_provider: str
    model: str
    tokens_used: Optional[int] = None
    is_fallback: bool = False

    def to_dict(self) -> dict:
        return {
            "patient_id": self.patient_id,
            "deviation_id": self.deviation_id,
            "narrative": self.narrative,
            "llm_provider": self.llm_provider,
            "model": self.model,
            "tokens_used": self.tokens_used,
            "is_fallback": self.is_fallback,
        }


class PromptTemplate:
    """Prompt 模板"""

    @staticmethod
    def build_deviation_narrative_prompt(
        patient: PatientTrace,
        deviation: Deviation,
        pathway: StandardPathway,
        language: str = "zh",
    ) -> str:
        """
        构建偏离叙事 prompt

        Args:
            patient: 患者轨迹
            deviation: 偏离记录
            pathway: 标准临床路径
            language: 语言 (zh/en)

        Returns:
            格式化后的 prompt
        """
        if language == "zh":
            return f"""你是一位资深临床路径管理专家，负责分析患者住院轨迹与标准临床路径之间的偏离情况。

## 患者基本信息
- 患者ID: {patient.patient_id}
- 主诊断: {patient.primary_diagnosis or '未知'}
- 住院科室: {patient.department or '未知'}
- 入院日期: {patient.admission_date.strftime('%Y-%m-%d %H:%M') if patient.admission_date else '未知'}
- 出院日期: {patient.discharge_date.strftime('%Y-%m-%d %H:%M') if patient.discharge_date else '未知'}
- 住院天数: {patient.length_of_stay or '未知'} 天

## 标准临床路径
路径名称: {pathway.name}
疾病名称: {pathway.disease_name or '未知'}
路径版本: {pathway.version}
标准流程节点顺序:
{chr(10).join(f'  {i+1}. {node}' for i, node in enumerate(pathway.get_node_sequence()))}

## 实际执行轨迹
实际事件序列:
{chr(10).join(f'  {i+1}. {evt}' for i, evt in enumerate(patient.get_event_sequence()))}

## 偏离详情
- 偏离类型: {deviation.deviation_type.value if isinstance(deviation.deviation_type, DeviationType) else deviation.deviation_type}
- 严重程度: {deviation.severity.value if isinstance(deviation.severity, Severity) else deviation.severity}
- 期望节点: {deviation.expected_node or '无'}
- 实际节点: {deviation.actual_node or '无'}
- 偏离描述: {deviation.description}

## 任务
请根据以上信息，用专业且易懂的语言生成一段偏离叙事分析，解释：
1. 这个偏离可能是什么原因导致的
2. 这种偏离对患者预后可能有什么影响
3. 临床建议（如果有）

请用中文回复，叙事应该：
- 专业但不过于技术化
- 逻辑清晰，因果分明
- 对临床人员有实际参考价值
- 长度适中（100-300字）
"""
        else:
            return f"""You are a senior clinical pathway management expert analyzing deviations between patient hospital trajectories and standard clinical pathways.

## Patient Information
- Patient ID: {patient.patient_id}
- Primary Diagnosis: {patient.primary_diagnosis or 'Unknown'}
- Department: {patient.department or 'Unknown'}
- Admission Date: {patient.admission_date.strftime('%Y-%m-%d %H:%M') if patient.admission_date else 'Unknown'}
- Discharge Date: {patient.discharge_date.strftime('%Y-%m-%d %H:%M') if patient.discharge_date else 'Unknown'}
- Length of Stay: {patient.length_of_stay or 'Unknown'} days

## Standard Clinical Pathway
Pathway Name: {pathway.name}
Disease: {pathway.disease_name or 'Unknown'}
Version: {pathway.version}
Standard Node Sequence:
{chr(10).join(f'  {i+1}. {node}' for i, node in enumerate(pathway.get_node_sequence()))}

## Actual Trajectory
Actual Event Sequence:
{chr(10).join(f'  {i+1}. {evt}' for i, evt in enumerate(patient.get_event_sequence()))}

## Deviation Details
- Deviation Type: {deviation.deviation_type.value if isinstance(deviation.deviation_type, DeviationType) else deviation.deviation_type}
- Severity: {deviation.severity.value if isinstance(deviation.severity, Severity) else deviation.severity}
- Expected Node: {deviation.expected_node or 'None'}
- Actual Node: {deviation.actual_node or 'None'}
- Description: {deviation.description}

## Task
Based on the above information, generate a deviation narrative analysis explaining:
1. What might have caused this deviation
2. What impact this deviation might have on patient outcomes
3. Clinical recommendations (if any)

Please respond in English with a professional yet accessible narrative (100-300 words).
"""

    @staticmethod
    def build_batch_narrative_prompt(
        results: list[ConformanceResult],
        pathway: StandardPathway,
        language: str = "zh",
    ) -> str:
        """
        构建批量偏离叙事 prompt

        Args:
            results: 合规性检查结果列表
            pathway: 标准临床路径
            language: 语言

        Returns:
            格式化后的 prompt
        """
        if language == "zh":
            deviations_summary = []
            for result in results:
                for dev in result.deviations:
                    deviations_summary.append(
                        f"- 患者 {result.patient_id}: {dev.deviation_type.value if isinstance(dev.deviation_type, DeviationType) else dev.deviation_type} - {dev.description}"
                    )

            return f"""你是一位资深临床路径管理专家，负责分析患者住院轨迹与标准临床路径之间的偏离情况。

## 标准临床路径
路径名称: {pathway.name}
疾病名称: {pathway.disease_name or '未知'}
总患者数: {len(results)}
偏离患者数: {sum(1 for r in results if r.deviations)}

## 偏离汇总
{chr(10).join(deviations_summary) if deviations_summary else "无偏离记录"}

## 任务
请分析以上偏离模式，生成一段汇总叙事，解释：
1. 偏离的总体模式和趋势
2. 可能存在的系统性问题
3. 改进建议

请用中文回复，专业且有洞见（200-400字）。
"""
        else:
            deviations_summary = []
            for result in results:
                for dev in result.deviations:
                    deviations_summary.append(
                        f"- Patient {result.patient_id}: {dev.deviation_type.value if isinstance(dev.deviation_type, DeviationType) else dev.deviation_type} - {dev.description}"
                    )

            return f"""You are a senior clinical pathway management expert analyzing deviations between patient hospital trajectories and standard clinical pathways.

## Standard Clinical Pathway
Pathway Name: {pathway.name}
Disease: {pathway.disease_name or 'Unknown'}
Total Patients: {len(results)}
Patients with Deviations: {sum(1 for r in results if r.deviations)}

## Deviation Summary
{chr(10).join(deviations_summary) if deviations_summary else "No deviations recorded"}

## Task
Analyze the deviation patterns above and generate a summary narrative explaining:
1. Overall deviation patterns and trends
2. Potential systemic issues
3. Recommendations for improvement

Please respond in English with professional insights (200-400 words).
"""


class DeviationNarrator:
    """
    偏离叙事生成器
    将偏离节点列表输给 LLM，生成自然语言的偏离叙事报告
    """

    def __init__(
        self,
        provider: str = LLMProvider.MOCK,
        model: str = "claude-sonnet-4-20250514",
        api_key: Optional[str] = None,
        api_base: Optional[str] = None,
        streaming_callback: Optional[Callable[[str], None]] = None,
        temperature: float = 0.7,
        max_tokens: int = 500,
    ):
        """
        初始化偏离叙事生成器

        Args:
            provider: LLM 提供商 (anthropic/openai/mock)
            model: 模型名称
            api_key: API 密钥（可选，默认从环境变量读取）
            api_base: API 基础URL（支持代理）
            streaming_callback: 流式输出回调函数
            temperature: 温度参数
            max_tokens: 最大 token 数
        """
        self.provider = provider
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.streaming_callback = streaming_callback

        # 获取 API 密钥
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("OPENAI_API_KEY")
        self.api_base = api_base or os.environ.get("LLM_API_BASE")

        # 初始化客户端
        self._client: Optional[Any] = None
        self._init_client()

    def _init_client(self) -> None:
        """初始化 LLM 客户端"""
        if self.provider == LLMProvider.ANTHROPIC:
            try:
                from anthropic import Anthropic
                kwargs: dict[str, Any] = {"api_key": self.api_key}
                if self.api_base:
                    kwargs["base_url"] = self.api_base
                self._client = Anthropic(**kwargs)
            except (ImportError, TypeError):
                self._client = None

        elif self.provider == LLMProvider.OPENAI:
            try:
                from openai import OpenAI
                kwargs = {"api_key": self.api_key}
                if self.api_base:
                    kwargs["base_url"] = self.api_base
                else:
                    kwargs["base_url"] = "https://api.openai.com/v1"
                self._client = OpenAI(**kwargs)
            except ImportError:
                self._client = None

        else:
            self._client = None

    def _call_anthropic(self, prompt: str) -> tuple[str, int]:
        """调用 Anthropic API"""
        if self._client is None:
            return self._fallback_narrative(prompt)

        try:
            response = self._client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                messages=[{"role": "user", "content": prompt}],
                stream=self.streaming_callback is not None,
            )

            if self.streaming_callback and response.content:
                for block in response.content:
                    if hasattr(block, 'text'):
                        self.streaming_callback(block.text)

            # 计算 tokens（估算）
            tokens_used = len(prompt.split()) * 2 + self.max_tokens // 2

            text = ""
            if response.content:
                for block in response.content:
                    if hasattr(block, 'text'):
                        text += block.text

            return text, tokens_used

        except Exception as e:
            return self._fallback_narrative(prompt, error=str(e))

    def _call_openai(self, prompt: str) -> tuple[str, int]:
        """调用 OpenAI API"""
        if self._client is None:
            return self._fallback_narrative(prompt)

        try:
            response = self._client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                stream=self.streaming_callback is not None,
            )

            if self.streaming_callback and response.choices:
                for chunk in response:
                    if chunk.choices and chunk.choices[0].delta.content:
                        self.streaming_callback(chunk.choices[0].delta.content)

            text = ""
            if response.choices:
                for choice in response.choices:
                    if choice.message and choice.message.content:
                        text += choice.message.content

            tokens_used = len(prompt.split()) * 2 + self.max_tokens // 2

            return text, tokens_used

        except Exception as e:
            return self._fallback_narrative(prompt, error=str(e))

    def _fallback_narrative(self, prompt: str, error: Optional[str] = None) -> tuple[str, int]:
        """
        降级方案：返回结构化文本而非 LLM 生成的内容

        Args:
            prompt: 输入的 prompt（未使用）
            error: 错误信息

        Returns:
            (结构化文本, tokens_used)
        """
        # 从 prompt 中提取关键信息
        lines = prompt.split('\n')
        info = {}
        for line in lines:
            if ':' in line and ('患者ID' in line or '偏离类型' in line or '严重程度' in line):
                parts = line.split(':', 1)
                if len(parts) == 2:
                    key = parts[0].strip().replace('-', '').strip()
                    value = parts[1].strip()
                    info[key] = value

        patient_id = info.get('患者ID', '未知')
        dev_type = info.get('偏离类型', '未知')
        severity = info.get('严重程度', '未知')
        description = info.get('偏离描述', '无描述')

        # 生成结构化降级文本
        narrative = f"""【偏离分析报告 - 降级模式】

患者ID: {patient_id}
偏离类型: {dev_type}
严重程度: {severity}

原因分析:
该偏离可能由以下原因导致：
1. 患者个体差异（如年龄、并发症、药物禁忌）
2. 医疗资源限制（如检查设备排队、手术室占用）
3. 医师临床判断（根据患者具体情况调整治疗方案）
4. 患者意愿（拒绝某项检查或治疗）

临床影响:
{dev_type}可能导致住院时间延长和治疗效果不稳定，需要密切监测患者状态。

建议措施:
- 记录偏离原因
- 评估对预后的影响
- 如有需要，调整后续治疗计划

---
注：此为系统降级生成的文本，非 LLM 智能分析。如需详细分析，请配置有效的 API 密钥。
"""
        if error:
            narrative += f"\n[错误信息: {error}]"

        return narrative, 50

    def narrate_single(
        self,
        patient: PatientTrace,
        deviation: Deviation,
        pathway: StandardPathway,
        language: str = "zh",
    ) -> NarrativeResult:
        """
        为单个偏离生成叙事

        Args:
            patient: 患者轨迹
            deviation: 偏离记录
            pathway: 标准临床路径
            language: 语言

        Returns:
            NarrativeResult: 叙事结果
        """
        prompt = PromptTemplate.build_deviation_narrative_prompt(
            patient, deviation, pathway, language
        )

        if self.provider == LLMProvider.ANTHROPIC:
            text, tokens = self._call_anthropic(prompt)
        elif self.provider == LLMProvider.OPENAI:
            text, tokens = self._call_openai(prompt)
        else:
            text, tokens = self._fallback_narrative(prompt)
            tokens = 50

        return NarrativeResult(
            patient_id=patient.patient_id,
            deviation_id=deviation.deviation_id,
            narrative=text,
            llm_provider=self.provider,
            model=self.model,
            tokens_used=tokens,
            is_fallback=self.provider == LLMProvider.MOCK,
        )

    def narrate_batch(
        self,
        results: list[ConformanceResult],
        pathway: StandardPathway,
        language: str = "zh",
    ) -> list[NarrativeResult]:
        """
        为多个偏离生成叙事

        Args:
            results: 合规性检查结果列表
            pathway: 标准临床路径
            language: 语言

        Returns:
            NarrativeResult 列表
        """
        narratives = []

        for result in results:
            for deviation in result.deviations:
                # 找到对应的患者轨迹
                # 注意：这里需要外部传入患者轨迹，这里通过 result 构建简化版
                patient = PatientTrace(
                    patient_id=result.patient_id,
                    primary_diagnosis=None,
                    department=None,
                )

                narrative_result = self.narrate_single(
                    patient, deviation, pathway, language
                )
                narratives.append(narrative_result)

        return narratives

    def narrate_summary(
        self,
        results: list[ConformanceResult],
        pathway: StandardPathway,
        language: str = "zh",
    ) -> NarrativeResult:
        """
        生成偏离汇总叙事

        Args:
            results: 合规性检查结果列表
            pathway: 标准临床路径
            language: 语言

        Returns:
            NarrativeResult: 汇总叙事结果
        """
        prompt = PromptTemplate.build_batch_narrative_prompt(results, pathway, language)

        if self.provider == LLMProvider.ANTHROPIC:
            text, tokens = self._call_anthropic(prompt)
        elif self.provider == LLMProvider.OPENAI:
            text, tokens = self._call_openai(prompt)
        else:
            text, tokens = self._fallback_narrative(prompt)
            tokens = 100

        return NarrativeResult(
            patient_id="SUMMARY",
            deviation_id="SUMMARY",
            narrative=text,
            llm_provider=self.provider,
            model=self.model,
            tokens_used=tokens,
            is_fallback=self.provider == LLMProvider.MOCK,
        )


def narrate_deviations(
    results: list[ConformanceResult],
    pathway: StandardPathway,
    provider: str = LLMProvider.MOCK,
    model: str = "claude-sonnet-4-20250514",
    language: str = "zh",
) -> list[NarrativeResult]:
    """
    便捷函数：为偏离结果生成叙事

    Args:
        results: 合规性检查结果列表
        pathway: 标准临床路径
        provider: LLM 提供商
        model: 模型名称
        language: 语言

    Returns:
        NarrativeResult 列表
    """
    narrator = DeviationNarrator(provider=provider, model=model)
    return narrator.narrate_batch(results, pathway, language)
