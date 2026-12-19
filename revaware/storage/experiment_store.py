from __future__ import annotations
import csv, hashlib, json, os, platform, sys, time
from typing import Dict, List


class ExperimentStore:
    def __init__(self, out_dir: str):
        self.dir = out_dir
        os.makedirs(out_dir, exist_ok=True)

    def path(self, name: str) -> str:
        return os.path.join(self.dir, name)

    def write_json(self, name: str, obj) -> str:
        p = self.path(name); json.dump(obj, open(p, "w"), indent=1, default=str); return p

    def write_csv(self, name: str, rows: List[Dict]) -> str:
        p = self.path(name)
        if not rows:
            open(p, "w").close(); return p
        cols = list(dict.fromkeys(k for r in rows for k in r))
        with open(p, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in rows: w.writerow({c: r.get(c, "") for c in cols})
        return p

    def write_jsonl(self, name: str, rows: List[Dict]) -> str:
        p = self.path(name)
        with open(p, "w") as f:
            for r in rows: f.write(json.dumps(r, default=str) + "\n")
        return p

    def snapshot_config(self, config: dict, data_paths: List[str]) -> str:
        h = hashlib.sha256()
        for dp in data_paths:
            for root, _, files in sorted(os.walk(dp)):
                for fn in sorted(files):
                    if fn.endswith(".json"): h.update(open(os.path.join(root, fn), "rb").read())
        return self.write_json("run_config.json", {
            "config": config, "dataset_sha256": h.hexdigest(), "python": sys.version,
            "platform": platform.platform(), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
