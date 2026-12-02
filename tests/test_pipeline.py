import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from run import run
from src.io_utils import ROOT, read_jsonl
from src.retrieval import BM25
from src.validation import prediction, validate


class DemoModel:
    def __init__(self):
        self.stages = []

    def complete(self, stage, prompt, log):
        self.stages.append(stage)
        if "b002" not in prompt:
            raise AssertionError("Synthetic evidence was not retrieved")
        log["llm_calls"].append({"stage": stage, "source": "synthetic_mock"})
        return {
            "verdict": "warranted", "confidence": 0.9, "predicted_eids": ["b002"],
            "issue_tags": [], "rationale_short": "Synthetic example only.",
        }


class PipelineTests(unittest.TestCase):
    def execute(self, mode, no_self_check=False):
        with TemporaryDirectory() as directory:
            output = Path(directory) / "output.jsonl"
            log = Path(directory) / "log.jsonl"
            args = argparse.Namespace(method=mode, input=ROOT / "data/examples/inputs.jsonl",
                                      output=output, log=log, no_self_check=no_self_check,
                                      top_k=10, context_chars=20000)
            model = DemoModel()
            self.assertEqual(run(args, model), 1)
            self.assertEqual(read_jsonl(output)[0]["predicted_eids"], ["b002"])
            self.assertEqual(len(read_jsonl(log)[0]["llm_calls"]), len(model.stages))
            return model.stages

    def test_baseline_one_call(self):
        self.assertEqual(self.execute("baseline"), ["baseline"])

    def test_agent_ablation(self):
        self.assertEqual(self.execute("agent", no_self_check=True), ["verification"])

    def test_agent_self_check_is_separate(self):
        if not (ROOT / "src/self_check.py").is_file():
            self.skipTest("Apply the second participant's BTT component to test full agent")
        self.assertEqual(self.execute("agent"), ["verification", "self_check"])

    def test_table_rank(self):
        blocks = [
            {"bid": "b001", "kind": "text", "text": "Other experiment."},
            {"bid": "b002", "kind": "table", "label": "Table 3", "text": "TSP 2-OPT gap 20.09%"},
        ]
        self.assertEqual(BM25(blocks).rank("TSP 2-OPT gap")[0][0]["bid"], "b002")

    def test_reject_unknown_bid(self):
        result = {"verdict": "warranted", "confidence": .9, "predicted_eids": ["missing"],
                  "issue_tags": [], "rationale_short": "Synthetic."}
        with self.assertRaises(ValueError):
            prediction(result, "synthetic", [{"bid": "b002"}])

    def test_reject_boolean_confidence_and_duplicate_block_id(self):
        result = {"instance_id": "test", "verdict": "insufficient", "confidence": True,
                  "predicted_eids": [], "issue_tags": [], "rationale_short": "Synthetic."}
        with self.assertRaises(ValueError):
            validate("prediction", result)
        block = {"bid": "b001", "kind": "text", "text": "Synthetic."}
        with self.assertRaises(ValueError):
            validate("paper", {"paper_id": "demo", "title": "Synthetic", "blocks": [block, block]})


if __name__ == "__main__":
    unittest.main()
