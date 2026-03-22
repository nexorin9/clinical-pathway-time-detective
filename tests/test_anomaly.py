"""
异常轨迹检测模块单元测试
"""

import unittest
from datetime import datetime, timedelta

from src.models import (
    ClinicalEvent,
    EventType,
    PatientTrace,
)
from src.anomaly import (
    AnomalyDetector,
    AnomalyType,
    detect_anomalies,
    get_anomaly_patients,
)


class TestAnomalyDetector(unittest.TestCase):
    """AnomalyDetector 单元测试"""

    def _create_trace(self, patient_id: str, event_specs: list[tuple[str, str, int]]) -> PatientTrace:
        """
        创建测试用患者轨迹

        Args:
            patient_id: 患者ID
            event_specs: 事件规格列表，每项为 (事件类型字符串, 事件名称, 小时偏移)
        """
        events = []
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        for event_type_str, event_name, hour_offset in event_specs:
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
                timestamp=base_time + timedelta(hours=hour_offset),
                duration_minutes=30,
            ))
        return PatientTrace(
            patient_id=patient_id,
            events=events,
            admission_date=datetime(2024, 1, 1),
            discharge_date=datetime(2024, 1, 3),
        )

    def _create_normal_traces(self) -> list[PatientTrace]:
        """创建正常的患者轨迹（符合主流路径）"""
        # 大部分患者遵循: 入院 -> 检验 -> 手术 -> 出院
        traces = []
        for i in range(5):
            trace = self._create_trace(f"Normal_{i}", [
                ("入院", "入院", 0),
                ("检验", "实验室检查", 1),
                ("手术", "手术治疗", 3),
                ("出院", "出院评估", 6),
            ])
            traces.append(trace)
        return traces

    def _create_anomalous_trace(self, patient_id: str) -> PatientTrace:
        """创建一个异常轨迹（罕见序列和转换）"""
        # 异常: 入院 -> 直接手术（跳过检验）-> 多次转科
        return self._create_trace(patient_id, [
            ("入院", "入院", 0),
            ("手术", "手术治疗", 1),  # 跳过检验
            ("转科", "转入ICU", 2),
            ("转科", "转回普通病房", 3),
            ("用药", "紧急用药", 4),
            ("出院", "出院评估", 5),
        ])

    def test_detect_no_anomalies_in_normal_traces(self):
        """测试正常轨迹不应被判定为异常"""
        traces = self._create_normal_traces()
        detector = AnomalyDetector(traces, threshold=0.5)

        scores = detector.detect_anomalies()

        self.assertEqual(len(scores), 5)
        for score in scores:
            # 正常轨迹不应被判定为异常
            self.assertLessEqual(score.anomaly_score, 0.8)

    def test_detect_anomalies_in_mixed_traces(self):
        """测试混合轨迹中能检测出异常"""
        traces = self._create_normal_traces()
        # 添加一个明显异常的轨迹
        anomalous = self._create_anomalous_trace("Anomaly_1")
        traces.append(anomalous)

        detector = AnomalyDetector(traces, threshold=0.3)
        scores = detector.detect_anomalies()

        # 找出异常轨迹的得分
        anomaly_scores = [s for s in scores if s.patient_id == "Anomaly_1"]
        self.assertEqual(len(anomaly_scores), 1)

        # 异常轨迹应该被检测出来
        self.assertTrue(anomaly_scores[0].is_anomaly)
        self.assertGreater(anomaly_scores[0].anomaly_score, 0.3)

    def test_get_anomalies_returns_only_anomalies(self):
        """测试 get_anomalies 只返回异常轨迹"""
        traces = self._create_normal_traces()
        anomalous = self._create_anomalous_trace("Anomaly_1")
        traces.append(anomalous)

        detector = AnomalyDetector(traces, threshold=0.3)
        anomalies = detector.get_anomalies()

        for a in anomalies:
            self.assertTrue(a.is_anomaly)
            self.assertGreater(a.anomaly_score, 0.3)

    def test_get_anomaly_summary(self):
        """测试异常汇总统计"""
        traces = self._create_normal_traces()
        anomalous = self._create_anomalous_trace("Anomaly_1")
        traces.append(anomalous)

        detector = AnomalyDetector(traces, threshold=0.3)
        scores = detector.detect_anomalies()
        summary = detector.get_anomaly_summary(scores)

        self.assertEqual(summary.total_patients, 6)
        self.assertGreaterEqual(summary.anomaly_count, 1)
        self.assertGreater(summary.anomaly_rate, 0)
        self.assertGreater(summary.avg_anomaly_score, 0)

    def test_high_risk_patients(self):
        """测试获取高风险患者"""
        traces = self._create_normal_traces()
        for i in range(3):
            anomalous = self._create_anomalous_trace(f"Anomaly_{i}")
            traces.append(anomalous)

        detector = AnomalyDetector(traces, threshold=0.3)
        high_risk = detector.get_high_risk_patients(top_n=3)

        self.assertEqual(len(high_risk), 3)
        # 高风险患者应该按异常得分降序排列
        for i in range(len(high_risk) - 1):
            self.assertGreaterEqual(high_risk[i].anomaly_score, high_risk[i + 1].anomaly_score)

    def test_export_anomalies_json(self):
        """测试导出异常结果为 JSON"""
        traces = self._create_normal_traces()
        anomalous = self._create_anomalous_trace("Anomaly_1")
        traces.append(anomalous)

        detector = AnomalyDetector(traces, threshold=0.3)
        scores = detector.detect_anomalies()
        json_data = detector.export_anomalies_json(scores)

        self.assertIsInstance(json_data, list)
        self.assertEqual(len(json_data), 6)

        for item in json_data:
            self.assertIn("patient_id", item)
            self.assertIn("anomaly_score", item)
            self.assertIn("is_anomaly", item)
            self.assertIn("anomaly_types", item)
            self.assertIn("reasons", item)

    def test_empty_traces_raises(self):
        """测试空轨迹列表抛出异常"""
        with self.assertRaises(ValueError):
            AnomalyDetector([])

    def test_anomaly_types_identify(self):
        """测试异常类型识别"""
        traces = self._create_normal_traces()
        # 创建一个有罕见转换的轨迹
        rare_trace = self._create_trace("Rare_1", [
            ("入院", "入院", 0),
            ("检验", "实验室检查", 2),
            ("护理", "术后护理", 3),  # 这个转换可能比较罕见
            ("手术", "手术治疗", 4),  # 手术后做护理再手术？顺序很奇怪
            ("出院", "出院评估", 6),
        ])
        traces.append(rare_trace)

        detector = AnomalyDetector(traces, threshold=0.2)
        scores = detector.detect_anomalies()

        rare_scores = [s for s in scores if s.patient_id == "Rare_1"]
        self.assertEqual(len(rare_scores), 1)

        # 异常轨迹应该有异常类型标注
        if rare_scores[0].is_anomaly:
            self.assertGreater(len(rare_scores[0].anomaly_types), 0)

    def test_statistical_method_threshold(self):
        """测试统计方法不同阈值的效果"""
        traces = self._create_normal_traces()
        anomalous = self._create_anomalous_trace("Anomaly_1")
        traces.append(anomalous)

        # 高阈值
        detector_high = AnomalyDetector(traces, threshold=0.8, method="statistical")
        scores_high = detector_high.detect_anomalies()
        anomalies_high = [s for s in scores_high if s.is_anomaly]

        # 低阈值
        detector_low = AnomalyDetector(traces, threshold=0.2, method="statistical")
        scores_low = detector_low.detect_anomalies()
        anomalies_low = [s for s in scores_low if s.is_anomaly]

        # 低阈值应该检测出更多异常
        self.assertGreaterEqual(len(anomalies_low), len(anomalies_high))


class TestConvenienceFunctions(unittest.TestCase):
    """便捷函数测试"""

    def _create_simple_trace(self, patient_id: str) -> PatientTrace:
        """创建简单测试轨迹"""
        base_time = datetime(2024, 1, 1, 8, 0, 0)
        return PatientTrace(
            patient_id=patient_id,
            events=[
                ClinicalEvent(
                    patient_id=patient_id,
                    event_type=EventType.ADMISSION,
                    event_name="入院",
                    department="测试",
                    timestamp=base_time,
                ),
                ClinicalEvent(
                    patient_id=patient_id,
                    event_type=EventType.LAB_TEST,
                    event_name="实验室检查",
                    department="测试",
                    timestamp=base_time + timedelta(hours=1),
                ),
                ClinicalEvent(
                    patient_id=patient_id,
                    event_type=EventType.SURGERY,
                    event_name="手术治疗",
                    department="测试",
                    timestamp=base_time + timedelta(hours=3),
                ),
                ClinicalEvent(
                    patient_id=patient_id,
                    event_type=EventType.DISCHARGE,
                    event_name="出院评估",
                    department="测试",
                    timestamp=base_time + timedelta(hours=6),
                ),
            ],
            admission_date=datetime(2024, 1, 1),
            discharge_date=datetime(2024, 1, 2),
        )

    def test_detect_anomalies_function(self):
        """测试 detect_anomalies 便捷函数"""
        traces = [self._create_simple_trace(f"P_{i}") for i in range(3)]
        scores = detect_anomalies(traces, threshold=0.5)

        self.assertEqual(len(scores), 3)
        self.assertIsInstance(scores[0].anomaly_score, float)

    def test_get_anomaly_patients_function(self):
        """测试 get_anomaly_patients 便捷函数"""
        traces = [self._create_simple_trace(f"P_{i}") for i in range(3)]
        anomalies = get_anomaly_patients(traces, threshold=0.5)

        # 所有结果都应该是 AnomalyScore 对象
        for a in anomalies:
            self.assertTrue(a.is_anomaly)


if __name__ == "__main__":
    unittest.main()
