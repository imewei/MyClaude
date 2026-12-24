import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch


# Helper to import source files from arbitrary paths
def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


# Define paths to scripts
PLUGIN_ROOT = Path(__file__).parent.parent.parent / "plugins" / "science-suite"
COMPARE_SCRIPT = (
    PLUGIN_ROOT / "skills/training-diagnostics/scripts/compare_training_runs.py"
)


class TestCompareTrainingRuns(unittest.TestCase):
    def setUp(self):
        if not COMPARE_SCRIPT.exists():
            self.skipTest(f"Script not found: {COMPARE_SCRIPT}")

        self.module = import_from_path("compare_training_runs", COMPARE_SCRIPT)

    def test_print_comparison_report(self):
        configs = {
            "run1": {"lr": 0.001, "batch_size": 32},
            "run2": {"lr": 0.002, "batch_size": 32},
        }
        metrics = {
            "run1": {"val_loss": [0.5, 0.4, 0.3]},
            "run2": {"val_loss": [0.6, 0.5, 0.2]},
        }

        with patch("builtins.print") as mock_print:
            self.module.print_comparison_report(
                configs, metrics, primary_metric="val_loss"
            )

            # Check for header
            self.assertTrue(
                any("COMPARISON REPORT" in str(c) for c in mock_print.call_args_list)
            )
            # Check for config diff
            printed_text = " ".join(
                [str(call.args[0]) for call in mock_print.call_args_list]
            )
            self.assertIn("lr", printed_text)
            self.assertIn("0.001", printed_text)
            self.assertIn("0.002", printed_text)
