import json
import torch
from pathlib import Path

def save_run(run_name, config, history, summary):
    run_dir = Path("runs") / run_name # create platform-independent file path
    run_dir.mkdir(parents=True, exist_ok=True) # create directory...AND its missing parent directories but only iff they DNE

    results = {
        "config": config,
        "history": history,
        "summary": summary
    }

    with (run_dir / "results.json").open("w") as f:
        json.dump(results, f, indent=4) # serialize python data into json file

def load_run(run_name):
    path = Path("runs") / run_name / "results.json"

    with path.open("r") as f:
        return json.load(f)

def synchronize(device):
    """ Wait for pending GPU computations to finish """
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()