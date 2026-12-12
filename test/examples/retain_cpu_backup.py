import logging
import os
import sys

import torch

from torch_memory_saver import torch_memory_saver


def _pause_and_check(tensor, expected):
    torch_memory_saver.pause()
    backup = torch_memory_saver.get_cpu_backup(tensor, zero_copy=True)
    assert torch.equal(backup, expected)
    return backup.data_ptr()


def run(hook_mode: str):
    torch_memory_saver.hook_mode = hook_mode
    # With expandable segments, TMS_INIT_ENABLE* puts every allocation under the saver.
    expandable = "expandable_segments:True" in os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    logging.basicConfig(level=logging.DEBUG, stream=sys.stdout)
    torch_memory_saver.memory_margin_bytes = 0

    assert torch_memory_saver.retain_cpu_backup is False
    torch_memory_saver.retain_cpu_backup = True
    assert torch_memory_saver.retain_cpu_backup is True

    # Large enough to span several expandable-segment handles.
    if expandable:
        tensor = torch.arange(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
        assert any(segment["is_expandable"] for segment in torch.cuda.memory_snapshot())
    else:
        with torch_memory_saver.region(enable_cpu_backup=True):
            tensor = torch.arange(64 * 1024 * 1024, dtype=torch.int32, device="cuda")
    torch.cuda.synchronize()

    first_ptr = _pause_and_check(tensor, torch.arange(64 * 1024 * 1024, dtype=torch.int32))
    torch_memory_saver.resume()
    assert tensor[-1].item() == 64 * 1024 * 1024 - 1
    # The retained backup is not exposed while the allocation is active. (A
    # tensor spanning several expandable-segment handles cannot be queried
    # while active at all, with or without retention.)
    if not expandable:
        assert torch_memory_saver.get_cpu_backup(tensor) is None

    # The next pause copies the new contents into the same host buffer.
    tensor.mul_(3)
    torch.cuda.synchronize()
    expected = tensor.cpu()
    assert _pause_and_check(tensor, expected) == first_ptr
    torch_memory_saver.resume()
    assert torch.equal(tensor.cpu(), expected)

    # Without retention the resume frees the buffer, as before.
    torch_memory_saver.retain_cpu_backup = False
    tensor.add_(1)
    torch.cuda.synchronize()
    expected = tensor.cpu()
    _pause_and_check(tensor, expected)
    torch_memory_saver.resume()
    assert torch.equal(tensor.cpu(), expected)


if __name__ == "__main__":
    run(hook_mode=sys.argv[1])
