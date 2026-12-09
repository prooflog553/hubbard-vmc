"""Check a short coherent-SR trial using chains independent of step selection."""
import hashlib
import json
from pathlib import Path
from engine import reweighted_difference
from wave import Wave
import numpy as np


def evaluate():
    root=Path(__file__).resolve().parent/"results"
    with np.load(root/"16_L3_B"/"eval_0680.npz") as old:
        theta=old["theta"]
        energy=old["energy"][:,::4]
        u,d=old["up"][:,::4].reshape(-1,28),old["down"][:,::4].reshape(-1,28)
    with np.load(root/"coherent_smoke"/"trace.npz") as tr:
        chosen=tr["line_direction"].tolist()
        trials=[*tr["theta"][2:],tr["restart_theta"]]
        cfg=json.loads(tr["config_json"].item())
    w=Wave(16,4,28,3,"B","OBC",703)
    w.set_theta(theta)
    def signed_logs():
        return np.concatenate([w.signed_log_amplitude(u[i:i+64],d[i:i+64])[1]
                               for i in range(0,len(u),64)])
    old_log=signed_logs()
    results=[]
    for epoch,trial in enumerate(trials,2):
        w.set_theta(trial)
        logweight=2*(signed_logs()-old_log)
        local=np.concatenate([w.state(u[i:i+64],d[i:i+64]).energy()
                              for i in range(0,len(u),64)])
        delta,se,ess=reweighted_difference(logweight.reshape(energy.shape),
                                           local.reshape(energy.shape),energy)
        results.append(dict(after_updates=epoch,change=delta/64,se=se/64,ess=ess,
                            trial_parameters_sha256=hashlib.sha256(trial.tobytes()).hexdigest()))
    record=dict(source="results/16_L3_B/eval_0680.npz",training_config=cfg,
                validation_shape=list(energy.shape),sample_stride_from_frozen=4,directions=chosen,
                results=results,method="Independent frozen reference chains from the archived B state, "
                  "disjoint from new training and line-search chains. Correlated sampling gives finite-step "
                  "energy changes from that reference. Long-run acceleration requires separate verification.")
    (root/"diagnostic_coherent.json").write_text(json.dumps(record,indent=2),encoding="utf-8")
    return results


if __name__=="__main__":
    print(evaluate())
