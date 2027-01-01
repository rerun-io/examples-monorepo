"""The queue in front of a shared GPU's lock file."""

import os
from pathlib import Path

from simplecv.gpu_queue import jobs_ahead


def test_the_page_counts_the_jobs_ahead_of_it(tmp_path: Path) -> None:
    file = os.stat(tmp_path)
    name = f"{os.major(file.st_dev):02x}:{os.minor(file.st_dev):02x}:{file.st_ino}"
    locks = f"""60: FLOCK  ADVISORY  WRITE 7 00:99:1 0 EOF
61: FLOCK  ADVISORY  WRITE 100 {name} 0 EOF
61: -> FLOCK  ADVISORY  WRITE 200 {name} 0 EOF
61:  -> FLOCK  ADVISORY  WRITE 300 {name} 0 EOF
"""
    assert jobs_ahead(locks, file, 300) == 2
    assert jobs_ahead(locks, file, 7) is None
