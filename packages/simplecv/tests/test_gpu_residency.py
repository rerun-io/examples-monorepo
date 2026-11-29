"""The CUPTI copy counter sees each host <-> device copy with its direction, size, pinned flag and stage (GPU)."""

import pytest
import torch

from simplecv.gpu_residency import CopyCounter

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def test_the_counter_sees_each_copy_in_its_stage() -> None:
    host: torch.Tensor = torch.zeros(1 << 20, dtype=torch.uint8)
    with CopyCounter() as copies:
        copies.mark("upload")
        device: torch.Tensor = host.cuda()
        torch.cuda.synchronize()
        copies.mark("download")
        device.cpu()
        pinned: torch.Tensor = torch.empty_like(host).pin_memory()
        pinned.copy_(device, non_blocking=True)
        torch.cuda.synchronize()
        copies.mark("resident")
        device.mul_(2)
        torch.cuda.synchronize()
    assert copies.count("HtoD", min_bytes=1 << 20, label="upload") == 1
    assert copies.count("DtoH", min_bytes=1 << 20, label="download") == 2
    assert [record.pinned for record in copies.records if record.label == "download" and record.kind == "DtoH"] == [False, True]
    assert copies.count("HtoD", label="resident") == copies.count("DtoH", label="resident") == 0
    assert copies.summary()["download"]["DtoH"] == (2, 2 << 20)

