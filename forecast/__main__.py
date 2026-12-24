import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from .experiment import run
from .prepare import KEY, TARGET, prepare, synthetic


def main():
    parser = argparse.ArgumentParser(description="Offline next-window forecasting")
    parser.add_argument("--config", type=Path, default=Path("configs/demo.json"))
    parser.add_argument("--input", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = json.loads(args.config.read_text())
    source = cfg["source"]
    if cfg["policy"] not in ("A", "B"):
        parser.error("Use A or B")
    if source == "synthetic" and args.input is None:
        frame = prepare(synthetic(cfg["seed"]), cfg["policy"])
    elif source == "flows" and args.input:
        frame = prepare(pd.read_csv(args.input), cfg["policy"])
    elif source == "windows" and args.input:
        frame = pd.read_csv(args.input)
        if "policy" not in frame or not frame.policy.eq(cfg["policy"]).all():
            parser.error("Expected verified policy column on all windows")
    else:
        parser.error("Synthetic forbids input. Flows and windows require --input.")
    report, predictions = run(frame, cfg)
    report["config"] = cfg
    report["table_sha256"] = hashlib.sha256(
        frame.to_csv(index=False).encode()
    ).hexdigest()
    args.out.mkdir(parents=True, exist_ok=False)
    (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False))
    predictions.to_csv(args.out / "predictions.csv", index=False)
    frame[[KEY, "next_window_start", TARGET]].to_csv(
        args.out / "alignment.csv", index=False
    )
    print(
        source, report["splits"], report["selected"], report["test"][report["selected"]]
    )


if __name__ == "__main__":
    main()
