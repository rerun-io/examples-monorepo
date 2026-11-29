"""A hand-off moves GPU tensors to another thread's stream without a host copy on the producer's stream (GPU)."""

from concurrent.futures import ThreadPoolExecutor

import pytest
import torch

from simplecv.gpu_handoff import DeviceHandoff, side_stream
from simplecv.gpu_residency import CopyCounter

pytestmark = [pytest.mark.integration, pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")]


def test_the_consumer_copies_on_its_own_stream_and_reads_what_the_producer_wrote() -> None:
    with ThreadPoolExecutor(1, initializer=side_stream) as logging_thread, CopyCounter() as copies:
        torch.ones(1 << 20, dtype=torch.uint8, device="cuda").cpu()  # one copy on the producer's (default) stream
        frames: torch.Tensor = torch.zeros((8, 3, 256, 256), dtype=torch.uint8, device="cuda")
        frames.add_(7)  # still queued on the producer's stream when the hand-off is made
        handoff = DeviceHandoff.of(frames)
        del frames  # the producer lets go at once: the hand-off keeps the memory alive

        def consume() -> tuple[int, int]:
            (received,) = handoff.take()
            host: torch.Tensor = received.cpu()  # the one copy to the host, on the logging thread's stream
            return int(host.min()), torch.cuda.current_stream().cuda_stream

        (low, stream) = logging_thread.submit(consume).result()
        torch.cuda.synchronize()
    assert low == 7, "the consumer saw the producer's writes"
    assert stream != torch.cuda.default_stream().cuda_stream
    (producer_copy,) = [record for record in copies.records if record.kind == "DtoH" and record.nbytes == 1 << 20]
    (frame_copy,) = [record for record in copies.records if record.kind == "DtoH" and record.nbytes == 8 * 3 * 256 * 256]
    assert frame_copy.stream_id != producer_copy.stream_id, "the frames' copy ran on the logging thread's stream"
