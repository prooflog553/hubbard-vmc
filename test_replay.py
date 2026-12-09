"""Short three-stage trajectory covering legacy configuration and branch replay."""
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from engine import parse_args, run
import numpy as np
from replay import replay


class ReplayTest(unittest.TestCase):
    def test_legacy_interrupted_restored_and_averaged_stages(self):
        scratch=Path(__file__).resolve().parent/".tmp"
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as tmp:
            base=Path(tmp)
            archive,out=base/"archive",base/"replay"
            common=["--out",str(archive),"--lx","3","--ly","4","--particles","5",
                    "--level","2","--seed","A","--bc","PBC","--rng","925",
                    "--chains","8","--samples","4","--stride","3","--measure","16",
                    "--warmup","9","--rewarm","3","--rebuild","8","--stage-warmup","5"]
            checked=["--continue-stage","--canonicalize","--collective",
                     "--holdout",".5","--line-trials","2"]
            with redirect_stdout(io.StringIO()):
                run(parse_args(common+["--steps","3"]))
                run(parse_args(common+checked+["--steps","5","--restore-epoch","1"]))
                run(parse_args(common+checked+["--steps","7","--average-last","2","--coherent-sr"]))

            # Model an older archive with new options absent, and a requested
            # first-stage target beyond the actual historical branch point.
            path=archive/"trace.npz"
            with np.load(path,allow_pickle=False) as trace:
                arrays={k:trace[k] for k in trace.files}
            stages=json.loads(arrays["stages_json"].item())
            stages[0]["settings"]["steps"]=12
            stages[0]["settings"]["resume"]=True
            for key in ("holdout","line_ess","line_z","line_trials","coherent_sr",
                        "average_last","canonicalize","collective","collective_gain"):
                stages[0]["settings"].pop(key,None)
            stages[1]["settings"].pop("restore_epoch")
            stages[2]["settings"].pop("average_last")
            arrays["stages_json"]=json.dumps(stages)
            np.savez(path,**arrays)
            before=path.read_bytes()
            with redirect_stdout(io.StringIO()) as output:
                replay(archive,out,dry_run=True)
            self.assertIn("Epochs [0, 3)",output.getvalue())
            self.assertFalse(out.exists())
            with self.assertRaises(ValueError):
                replay(archive,archive/"accidental-output")
            with redirect_stdout(io.StringIO()):
                record=replay(path,out)
            self.assertTrue(record["same_theta"])
            self.assertEqual(record["epochs"],7)
            with np.load(out/"trace.npz") as re:
                for key in ("theta","energy","restart_up","restart_down","restart_rng"):
                    np.testing.assert_array_equal(re[key],arrays[key],err_msg=key)
            self.assertEqual(path.read_bytes(),before)
            self.assertTrue((out/"average_0005_last2.npz").is_file())
            self.assertTrue((out/"eval_0003.npz").is_file())
            with self.assertRaises(FileExistsError):
                replay(archive,out)


if __name__=="__main__":
    unittest.main()
