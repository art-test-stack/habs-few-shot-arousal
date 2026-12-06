"""Run the fixed HABS benchmark from local inputs."""

import argparse
from pathlib import Path

from . import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--generated-replay-dir", type=Path, help="Local regeneration output with hash receipts")
    args = parser.parse_args()
    run(args.data, args.out, generated_source=args.generated_replay_dir)


if __name__ == "__main__":
    main()
