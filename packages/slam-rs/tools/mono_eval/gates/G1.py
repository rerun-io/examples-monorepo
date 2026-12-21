"""Compare the full stereo replay CSVs."""

import subprocess
import sys
from pathlib import Path

import orjson
from serde import serde
from serde.json import from_json


@serde
class Segment:
    csv_sha256: str


@serde
class Report:
    segments: dict[str, Segment]


def main(base: Path, branch: Path) -> None:
    before: Report = from_json(Report, base.read_text())
    after: Report = from_json(Report, branch.read_text())
    equal: int = sum(item == after.segments.get(key) for key, item in before.segments.items())
    passed: bool = equal == len(before.segments) == len(after.segments) == 14
    data = {
        "gate": "G1",
        "pass": passed,
        "numbers": {"equal": equal},
        "thresholds": {"equal": 14},
        "baseline": 14,
        "inputs": sys.argv[1:],
        "commit": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
    }
    (branch.parent / "G1.json").write_bytes(orjson.dumps(data))
    print("G1", "PASS" if passed else "FAIL", equal, "/14")
    raise SystemExit(int(not passed))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
