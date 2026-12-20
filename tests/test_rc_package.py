"""Check configuration and command routing without loading model weights."""
import os
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "ablation_experiments"
TASKS = ("mme", "scienceqa", "textvqa", "gqa", "mmbench", "pope")


class TestRCPackage(unittest.TestCase):
    def test_rc_windows(self):
        loader = runpy.run_path(str(BASE / "core/config_loader.py"))["ConfigLoader"]
        parse = runpy.run_path(str(BASE / "methods/layer_selection.py"))["safe_parse_layer_selection"]
        config = loader.load_from_file(str(BASE / "configs/custom/multi_layer_cls_head_attention.json"))
        self.assertTrue(config["enabled"])
        self.assertEqual(parse(config["selection"]["params"]["layers"]), [20, 21, 22, 23])
        self.assertEqual(parse(config["similarity"]["params"]["layers"]), [0, 1, 2, 3])
        self.assertEqual(config["max_compression_ratio"], 0.105)

    def test_task_dispatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            shutil.copy(ROOT / "eval/all.sh", folder)
            for task in TASKS:
                script = task + ".sh"
                self.assertTrue((ROOT / "eval" / script).exists())
                (folder / script).write_text('echo "CHECK $0 $ABLATION_CONFIG $1 $2"\n')
            for cfg in ("templates/baseline", "custom/multi_layer_cls_head_attention"):
                path = BASE / "configs" / (cfg + ".json")
                result = subprocess.run(
                    ["bash", str(folder / "all.sh"), str(ROOT), "all", "/test/model",
                     "--ablation-config", path.stem], cwd=ROOT, env={"PATH": os.environ["PATH"]},
                    capture_output=True, text=True, check=True)
                for task in TASKS:
                    self.assertIn(f"CHECK {folder}/{task}.sh {path} {ROOT} /test/model", result.stdout)


if __name__ == "__main__":
    unittest.main()
