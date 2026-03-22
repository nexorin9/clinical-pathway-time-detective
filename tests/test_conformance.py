"""
合规性检查模块单元测试
"""

import unittest
from datetime import datetime

from src.models import (
    ClinicalEvent,
    DeviationType,
    EventType,
    PatientTrace,
    StandardPathway,
    PathwayNode,
)
from src.conformance import (
    ConformanceChecker,
    check_conformance,
    SequenceAlignmentMethod,
)


class TestConformanceChecker(unittest.TestCase):
    """ConformanceChecker 单元测试"""

    def _create_simple_pathway(self) -> StandardPathway:
        """创建简单的测试用标准路径"""
        nodes = [
            PathwayNode(
                node_id="N1",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
            PathwayNode(
                node_id="N2",
                name="实验室检查",
                event_type=EventType.LAB_TEST,
                sequence_order=2,
            ),
            PathwayNode(
                node_id="N3",
                name="手术治疗",
                event_type=EventType.SURGERY,
                sequence_order=3,
            ),
            PathwayNode(
                node_id="N4",
                event_type=EventType.DISCHARGE,
                name="出院评估",
                sequence_order=4,
            ),
        ]
        return StandardPathway(
            pathway_id="test_pathway",
            name="测试路径",
            nodes=nodes,
        )

    def _create_trace(self, patient_id: str, event_names: list[tuple[str, str]]) -> PatientTrace:
        """创建测试用患者轨迹"""
        events = []
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        for i, (event_type_str, event_name) in enumerate(event_names):
            event_type = EventType.OTHER
            for et in EventType:
                if et.value == event_type_str:
                    event_type = et
                    break
            events.append(ClinicalEvent(
                patient_id=patient_id,
                event_type=event_type,
                event_name=event_name,
                department="测试科室",
                timestamp=base_time,
            ))
            base_time = base_time.replace(hour=base_time.hour + 1)
        return PatientTrace(
            patient_id=patient_id,
            events=events,
            admission_date=datetime(2024, 1, 1),
            discharge_date=datetime(2024, 1, 2),
        )

    def test_check_compliant_patient(self):
        """测试完全合规的患者"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        # 完全按照标准路径执行的患者
        trace = self._create_trace("P001", [
            ("入院", "入院"),
            ("检验", "实验室检查"),
            ("手术", "手术治疗"),
            ("出院", "出院评估"),
        ])

        result = checker.check_patient(trace)

        self.assertEqual(result.patient_id, "P001")
        self.assertGreaterEqual(result.conformance_score, 80)
        self.assertTrue(result.is_compliant)
        self.assertEqual(len(result.deviations), 0)

    def test_check_missing_step(self):
        """测试缺失步骤偏离"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        # 缺失 "实验室检查" 的患者
        trace = self._create_trace("P002", [
            ("入院", "入院"),
            ("手术", "手术治疗"),
            ("出院", "出院评估"),
        ])

        result = checker.check_patient(trace)

        self.assertEqual(result.patient_id, "P002")
        self.assertLess(result.conformance_score, 80)
        self.assertFalse(result.is_compliant)

        missing_devs = [d for d in result.deviations if d.deviation_type == DeviationType.MISSING_STEP]
        self.assertGreater(len(missing_devs), 0)

    def test_check_extra_step(self):
        """测试额外步骤偏离"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        # 多做了一个额外检查的患者
        trace = self._create_trace("P003", [
            ("入院", "入院"),
            ("检验", "实验室检查"),
            ("检查", "额外CT检查"),
            ("手术", "手术治疗"),
            ("出院", "出院评估"),
        ])

        result = checker.check_patient(trace)

        self.assertEqual(result.patient_id, "P003")
        self.assertGreaterEqual(result.conformance_score, 70)

    def test_check_sequence_error(self):
        """测试顺序偏离"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        # 先手术后检查（顺序错误）
        trace = self._create_trace("P004", [
            ("入院", "入院"),
            ("手术", "手术治疗"),
            ("检验", "实验室检查"),  # 应该在做手术前做实验室检查
            ("出院", "出院评估"),
        ])

        result = checker.check_patient(trace)

        self.assertEqual(result.patient_id, "P004")
        self.assertLess(result.conformance_score, 100)

    def test_check_multiple_patients(self):
        """测试批量检查多个患者"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        traces = [
            self._create_trace("P101", [
                ("入院", "入院"),
                ("检验", "实验室检查"),
                ("手术", "手术治疗"),
                ("出院", "出院评估"),
            ]),
            self._create_trace("P102", [
                ("入院", "入院"),
                ("手术", "手术治疗"),
                ("出院", "出院评估"),
            ]),
        ]

        results = checker.check_patients(traces)

        self.assertEqual(len(results), 2)
        self.assertTrue(results[0].is_compliant)
        self.assertFalse(results[1].is_compliant)

    def test_get_summary(self):
        """测试汇总统计"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        traces = [
            self._create_trace("P201", [
                ("入院", "入院"),
                ("检验", "实验室检查"),
                ("手术", "手术治疗"),
                ("出院", "出院评估"),
            ]),
            self._create_trace("P202", [
                ("入院", "入院"),
                ("手术", "手术治疗"),
                ("出院", "出院评估"),
            ]),
        ]

        results = checker.check_patients(traces)
        summary = checker.get_summary(results)

        self.assertEqual(summary.total_patients, 2)
        self.assertEqual(summary.compliant_patients, 1)
        self.assertEqual(summary.non_compliant_patients, 1)
        self.assertGreater(summary.avg_conformance_score, 0)

    def test_empty_pathway_raises(self):
        """测试空路径抛出异常"""
        empty_pathway = StandardPathway(
            pathway_id="empty",
            name="空路径",
            nodes=[],
        )

        with self.assertRaises(ValueError):
            ConformanceChecker(empty_pathway)

    def test_alignment_method_type_only(self):
        """测试仅按类型对齐的方法"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway, SequenceAlignmentMethod.TYPE_ONLY)

        # 使用带详细名称的事件
        trace = self._create_trace("P301", [
            ("入院", "入院:办理入院"),
            ("检验", "检验:血液检查"),
            ("手术", "手术:腹腔镜手术"),
            ("出院", "出院:出院评估"),
        ])

        result = checker.check_patient(trace)
        self.assertGreaterEqual(result.conformance_score, 80)

    def test_export_deviations_json(self):
        """测试导出偏离为 JSON"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway)

        traces = [
            self._create_trace("P401", [
                ("入院", "入院"),
                ("手术", "手术治疗"),
                ("出院", "出院评估"),
            ]),
        ]

        results = checker.check_patients(traces)
        json_data = checker.export_deviations_json(results)

        self.assertIsInstance(json_data, list)
        for item in json_data:
            self.assertIn("deviation_id", item)
            self.assertIn("patient_id", item)

    def test_fuzzy_alignment_method(self):
        """测试模糊对齐方法"""
        pathway = self._create_simple_pathway()
        checker = ConformanceChecker(pathway, SequenceAlignmentMethod.FUZZY)

        # 使用部分匹配的名称
        trace = self._create_trace("P501", [
            ("入院", "入院"),
            ("检验", "化验检查"),  # 模糊匹配 "实验室检查"
            ("手术", "手术治疗"),
            ("出院", "出院评估"),
        ])

        result = checker.check_patient(trace)
        self.assertGreaterEqual(result.conformance_score, 80)


class TestConvenienceFunction(unittest.TestCase):
    """便捷函数测试"""

    def test_check_conformance_function(self):
        """测试 check_conformance 便捷函数"""
        nodes = [
            PathwayNode(
                node_id="N1",
                name="入院",
                event_type=EventType.ADMISSION,
                sequence_order=1,
            ),
            PathwayNode(
                node_id="N2",
                name="出院",
                event_type=EventType.DISCHARGE,
                sequence_order=2,
            ),
        ]
        pathway = StandardPathway(
            pathway_id="simple",
            name="简单路径",
            nodes=nodes,
        )

        base_time = datetime(2024, 1, 1, 8, 0, 0)
        traces = [
            PatientTrace(
                patient_id="P001",
                events=[
                    ClinicalEvent(
                        patient_id="P001",
                        event_type=EventType.ADMISSION,
                        event_name="入院",
                        department="测试",
                        timestamp=base_time,
                    ),
                    ClinicalEvent(
                        patient_id="P001",
                        event_type=EventType.DISCHARGE,
                        event_name="出院",
                        department="测试",
                        timestamp=base_time,
                    ),
                ],
            ),
        ]

        results = check_conformance(traces, pathway)

        self.assertEqual(len(results), 1)
        self.assertTrue(results[0].is_compliant)


if __name__ == "__main__":
    unittest.main()
