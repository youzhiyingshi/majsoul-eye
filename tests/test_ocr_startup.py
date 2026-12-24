"""新安装不需要私人截图，OCR 初始化和识别失败都必须阻止启动。"""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from majsoul_eye.vision.field_reader import FieldReader
from scripts import run_advisor


class AlternateOCR:
    """只提供推理入口，没有 text_detector 等私有属性。"""
    def __call__(self, image, use_det=True, use_cls=True):
        if use_det:
            return [[[], "25000", 0.95]], None
        return [["25000", 0.95]], None


class OCRStartupTest(unittest.TestCase):
    def test_real_ocr(self):
        FieldReader().check_ocr()

    @patch("rapidocr_onnxruntime.RapidOCR", return_value=AlternateOCR())
    def test_alternate_api(self, factory):
        FieldReader().check_ocr()

    @patch("majsoul_eye.vision.field_reader._table_ocr")
    def test_empty_result(self, factory):
        factory.return_value.return_value = (None, None)
        with self.assertRaisesRegex(RuntimeError, "25000"):
            FieldReader().check_ocr()

    @patch.object(run_advisor, "AdvisorWorker")
    @patch.object(run_advisor, "_run_self_check",
                  return_value=([("FAIL", "OCR")], [], 1, "OCR failed"))
    def test_failure_stops_launcher(self, check, worker):
        self.assertEqual(run_advisor.main(["--console", "--self-check"]), 4)
        worker.assert_not_called()


if __name__ == "__main__":
    unittest.main()
