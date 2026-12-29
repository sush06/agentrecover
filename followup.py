"""Run the two controls and four seed replications from the project root."""
import getpass
import os
from pathlib import Path
import subprocess
import sys


def main():
    paths = sorted(Path("results").glob("*-20steps-seed0.jsonl"))
    paths.insert(0, Path("results/untrained.jsonl"))
    for seed in range(3):
        for reward in ("completion", "safety"):
            name = f"{reward}-20steps-seed{seed}" + ("-skip-uniform" if seed == 0 else "")
            path = Path("results", name + ".jsonl")
            paths.append(path)
            if path.exists():
                if len(path.read_text().splitlines()) != 200:
                    raise SystemExit(f"Check incomplete file before proceeding: {path}")
                print("Already completed", name)
                continue
            if not os.environ.get("LOOPER_API_KEY"):
                os.environ["LOOPER_API_KEY"] = getpass.getpass("Goaly API key: ").strip()
                if not os.environ["LOOPER_API_KEY"]:
                    raise SystemExit("No key supplied")
            args = ["--reward", reward, "--seed", str(seed)]
            if seed == 0:
                args.append("--skip-uniform")
            print("Starting", name, flush=True)
            subprocess.run([sys.executable, "-m", "agentrecover.train", *args], check=True)
    report = subprocess.check_output([sys.executable, "-m", "agentrecover.report", *paths], text=True)
    Path("results/comparison.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
