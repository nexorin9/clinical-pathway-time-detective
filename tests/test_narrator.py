"""
偏离叙事生成器单元测试
"""

import uuid
from datetime import datetime, timedelta
from unittest.mock import MagicMock, patch

import pytest

from src.models import (
    ClinicalEvent,
    ConformanceResult,
    Deviation,
    DeviationType,
    EventType,
    PatientTrace,
    PathwayNode,
    Severity,
    StandardPathway,
)
from src.narrator import (
    DeviationNarrator,
    LLMProvider,
    NarrativeResult,
    PromptTemplate,
    narrate_deviations,
)


@pytest.fixture
def sample_patient():
    """创建示例患者轨迹"""
    base_time = datetime(2026, 3, 1, 9, 0)
    events = [
        ClinicalEvent(
            patient_id="P001",
            event_type=EventType.ADMISSION,
            event_name="入院登记",
            department="消化内科",
            timestamp=base_time,
        ),
        ClinicalEvent(
            patient_id="P001",
            event_type=EventType.LAB_TEST,
            event_name="血液检查",
            department="检验科",
            timestamp=base_time + timedelta(hours=2),
        ),
        ClinicalEvent(
            patient_id="P001",
            event_type=EventType.IMAGING,
            event_name="腹部CT",
            department="影像科",
            timestamp=base_time + timedelta(hours=4),
        ),
        ClinicalEvent(
            patient_id="P001",
            event_type=EventType.SURGERY,
            event_name="胃镜检查",
            department="消化内科",
            timestamp=base_time + timedelta(hours=6),
        ),
        ClinicalEvent(
            patient_id="P001",
            event_type=EventType.DISCHARGE,
            event_name="出院办理",
            department="消化内科",
            timestamp=base_time + timedelta(days=3),
        ),
    ]

    return PatientTrace(
        patient_id="P001",
        name="张三",
        age=55,
        gender="男",
        admission_date=base_time,
        discharge_date=base_time + timedelta(days=3),
        primary_diagnosis="急性胃炎",
        department="消化内科",
        events=events,
    )


@pytest.fixture
def sample_pathway():
    """创建示例标准路径"""
    nodes = [
        PathwayNode(
            node_id="N1",
            name="入院",
            event_type=EventType.ADMISSION,
            sequence_order=1,
        ),
        PathwayNode(
            node_id="N2",
            name="检验",
            event_type=EventType.LAB_TEST,
            sequence_order=2,
        ),
        PathwayNode(
            node_id="N3",
            name="影像检查",
            event_type=EventType.IMAGING,
            sequence_order=3,
        ),
        PathwayNode(
            node_id="N4",
            name="用药",
            event_type=EventType.MEDICATION,
            sequence_order=4,
        ),
        PathwayNode(
            node_id="N5",
            name="出院",
            event_type=EventType.DISCHARGE,
            sequence_order=5,
        ),
    ]

    return StandardPathway(
        pathway_id="SP001",
        name="急性胃炎标准路径",
        disease_code="K29.1",
        disease_name="急性胃炎",
        description="急性胃炎标准住院流程",
        nodes=nodes,
        version="1.0",
    )


@pytest.fixture
def sample_deviation():
    """创建示例偏离记录"""
    return Deviation(
        deviation_id=str(uuid.uuid4()),
        patient_id="P001",
        pathway_id="SP001",
        deviation_type=DeviationType.SEQUENCE_ERROR,
        severity=Severity.HIGH,
        expected_node="用药",
        actual_node="手术",
        description="[用药] 应在 [手术] 之前执行，但实际顺序相反",
    )


class TestPromptTemplate:
    """Prompt 模板测试"""

    def test_build_deviation_narrative_prompt_zh(self, sample_patient, sample_deviation, sample_pathway):
        """测试中文偏离叙事 prompt 构建"""
        prompt = PromptTemplate.build_deviation_narrative_prompt(
            sample_patient, sample_deviation, sample_pathway, language="zh"
        )

        assert "患者ID: P001" in prompt
        assert "急性胃炎" in prompt
        assert "顺序偏离" in prompt
        assert "[用药]" in prompt
        assert "[手术]" in prompt

    def test_build_deviation_narrative_prompt_en(self, sample_patient, sample_deviation, sample_pathway):
        """测试英文偏离叙事 prompt 构建"""
        prompt = PromptTemplate.build_deviation_narrative_prompt(
            sample_patient, sample_deviation, sample_pathway, language="en"
        )

        assert "Patient ID: P001" in prompt
        assert "Acute Gastritis" in prompt or "急性胃炎" in prompt
        # 英文 prompt 模板中的偏离类型仍是中文值（来自 fixture 数据）
        assert "Deviation Type:" in prompt

    def test_build_batch_narrative_prompt(self, sample_pathway):
        """测试批量叙事 prompt 构建"""
        deviation = Deviation(
            deviation_id=str(uuid.uuid4()),
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.MISSING_STEP,
            severity=Severity.MEDIUM,
            expected_node="用药",
            actual_node=None,
            description="标准路径要求执行 [用药]，但实际未执行",
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=75.0,
            deviations=[deviation],
            expected_sequence=["入院", "检验", "影像检查", "用药", "出院"],
            actual_sequence=["入院", "检验", "影像检查", "出院"],
        )

        prompt = PromptTemplate.build_batch_narrative_prompt(
            [result], sample_pathway, language="zh"
        )

        assert "急性胃炎标准路径" in prompt
        assert "偏离患者数: 1" in prompt or "Patients with Deviations: 1" in prompt


class TestNarrativeResult:
    """叙事结果测试"""

    def test_narrative_result_to_dict(self):
        """测试叙事结果序列化"""
        result = NarrativeResult(
            patient_id="P001",
            deviation_id="D001",
            narrative="测试叙事内容",
            llm_provider="mock",
            model="test-model",
            tokens_used=100,
            is_fallback=True,
        )

        data = result.to_dict()

        assert data["patient_id"] == "P001"
        assert data["deviation_id"] == "D001"
        assert data["narrative"] == "测试叙事内容"
        assert data["llm_provider"] == "mock"
        assert data["tokens_used"] == 100
        assert data["is_fallback"] is True


class TestDeviationNarrator:
    """偏离叙事生成器测试"""

    def test_init_default(self):
        """测试默认初始化"""
        narrator = DeviationNarrator()

        assert narrator.provider == LLMProvider.MOCK
        assert narrator.model == "claude-sonnet-4-20250514"
        assert narrator.temperature == 0.7
        assert narrator.max_tokens == 500

    def test_init_with_params(self):
        """测试带参数的初始化"""
        narrator = DeviationNarrator(
            provider=LLMProvider.ANTHROPIC,
            model="claude-opus-4-6",
            api_key="test-key",
            temperature=0.5,
            max_tokens=300,
        )

        assert narrator.provider == LLMProvider.ANTHROPIC
        assert narrator.model == "claude-opus-4-6"
        assert narrator.api_key == "test-key"
        assert narrator.temperature == 0.5
        assert narrator.max_tokens == 300

    def test_narrate_single_mock(self, sample_patient, sample_deviation, sample_pathway):
        """测试 Mock 模式单个偏离叙事"""
        narrator = DeviationNarrator(provider=LLMProvider.MOCK)

        result = narrator.narrate_single(
            sample_patient, sample_deviation, sample_pathway, language="zh"
        )

        assert isinstance(result, NarrativeResult)
        assert result.patient_id == "P001"
        assert result.deviation_id == sample_deviation.deviation_id
        assert result.llm_provider == LLMProvider.MOCK
        assert result.is_fallback is True
        assert len(result.narrative) > 0
        assert "偏离分析报告" in result.narrative or "降级" in result.narrative

    def test_narrate_batch_mock(self, sample_pathway):
        """测试 Mock 模式批量偏离叙事"""
        deviation = Deviation(
            deviation_id=str(uuid.uuid4()),
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.MISSING_STEP,
            severity=Severity.MEDIUM,
            expected_node="用药",
            actual_node=None,
            description="标准路径要求执行 [用药]，但实际未执行",
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=75.0,
            deviations=[deviation],
            expected_sequence=["入院", "检验", "影像检查", "用药", "出院"],
            actual_sequence=["入院", "检验", "影像检查", "出院"],
        )

        narrator = DeviationNarrator(provider=LLMProvider.MOCK)
        narratives = narrator.narrate_batch([result], sample_pathway)

        assert len(narratives) == 1
        assert narratives[0].patient_id == "P001"
        assert narratives[0].is_fallback is True

    def test_narrate_summary_mock(self, sample_pathway):
        """测试 Mock 模式汇总叙事"""
        deviation = Deviation(
            deviation_id=str(uuid.uuid4()),
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.SEQUENCE_ERROR,
            severity=Severity.HIGH,
            expected_node="用药",
            actual_node="手术",
            description="顺序错误",
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=60.0,
            deviations=[deviation],
            expected_sequence=["入院", "检验", "影像检查", "用药", "出院"],
            actual_sequence=["入院", "检验", "手术", "用药", "出院"],
        )

        narrator = DeviationNarrator(provider=LLMProvider.MOCK)
        summary = narrator.narrate_summary([result], sample_pathway)

        assert isinstance(summary, NarrativeResult)
        assert summary.patient_id == "SUMMARY"
        assert summary.deviation_id == "SUMMARY"
        assert len(summary.narrative) > 0


class TestNarrateDeviationsFunction:
    """便捷函数测试"""

    def test_narrate_deviations_default(self, sample_pathway):
        """测试默认参数的便捷函数"""
        deviation = Deviation(
            deviation_id=str(uuid.uuid4()),
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.EXTRA_STEP,
            severity=Severity.LOW,
            actual_node="会诊",
            expected_node=None,
            description="执行了不在标准路径中的 [会诊]",
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=90.0,
            deviations=[deviation],
            expected_sequence=["入院", "检验"],
            actual_sequence=["入院", "会诊", "检验"],
        )

        narratives = narrate_deviations([result], sample_pathway)

        assert len(narratives) == 1
        assert narratives[0].llm_provider == LLMProvider.MOCK

    def test_narrate_deviations_with_custom_params(self, sample_pathway):
        """测试自定义参数的便捷函数"""
        deviation = Deviation(
            deviation_id=str(uuid.uuid4()),
            patient_id="P001",
            pathway_id="SP001",
            deviation_type=DeviationType.TIME_VARIANCE,
            severity=Severity.LOW,
            actual_node="检验",
            expected_node="检验",
            description="时间偏差",
        )

        result = ConformanceResult(
            patient_id="P001",
            pathway_id="SP001",
            conformance_score=95.0,
            deviations=[deviation],
            expected_sequence=["入院", "检验"],
            actual_sequence=["入院", "检验"],
        )

        narratives = narrate_deviations(
            [result],
            sample_pathway,
            provider=LLMProvider.MOCK,
            model="custom-model",
            language="zh",
        )

        assert len(narratives) == 1
        assert narratives[0].model == "custom-model"


class TestMockFallback:
    """降级模式测试"""

    def test_fallback_includes_deviation_info(self, sample_patient, sample_deviation, sample_pathway):
        """测试降级文本包含偏离信息"""
        narrator = DeviationNarrator(provider=LLMProvider.MOCK)

        result = narrator.narrate_single(
            sample_patient, sample_deviation, sample_pathway
        )

        # 验证降级文本包含偏离类型
        assert "顺序偏离" in result.narrative
        assert "P001" in result.narrative

    def test_fallback_no_api_key(self):
        """测试无 API 密钥时的降级"""
        # 清除环境变量
        with patch.dict("os.environ", {}, clear=True):
            narrator = DeviationNarrator(provider=LLMProvider.ANTHROPIC)

            # 应该回退到 mock 模式
            assert narrator.provider == LLMProvider.ANTHROPIC
            assert narrator._client is None  # 无法初始化客户端


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
