import os
from dataclasses import dataclass
from typing import List, Sequence, TypeVar

import torch
import torch.distributed as dist


T = TypeVar("T")


@dataclass(frozen=True)
class DistributedContext:
    rank: int = 0
    local_rank: int = 0
    world_size: int = 1
    backend: str | None = None

    @property
    def enabled(self) -> bool:
        return self.world_size > 1

    @property
    def is_main(self) -> bool:
        return self.rank == 0

    @property
    def device(self) -> torch.device:
        if torch.cuda.is_available():
            index = self.local_rank if self.enabled else torch.cuda.current_device()
            return torch.device("cuda", index)
        return torch.device("cpu")

    def shard(self, values: Sequence[T]) -> List[T]:
        return list(values[self.rank :: self.world_size])

    def broadcast_float(self, value: float, source: int = 0) -> float:
        if not self.enabled:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.broadcast(tensor, src=source)
        return tensor.item()

    def mean_float(self, value: float) -> float:
        if not self.enabled:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        return (tensor / self.world_size).item()

    def max_float(self, value: float) -> float:
        if not self.enabled:
            return value
        tensor = torch.tensor(value, dtype=torch.float64, device=self.device)
        dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
        return tensor.item()

    def barrier(self) -> None:
        if self.enabled:
            dist.barrier()


def initialize_distributed() -> DistributedContext:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size <= 1:
        return DistributedContext()

    local_rank = int(os.environ["LOCAL_RANK"])
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
    if not dist.is_initialized():
        kwargs = (
            {"device_id": torch.device("cuda", local_rank)}
            if backend == "nccl"
            else {}
        )
        dist.init_process_group(backend=backend, init_method="env://", **kwargs)
    return DistributedContext(
        rank=dist.get_rank(),
        local_rank=local_rank,
        world_size=dist.get_world_size(),
        backend=backend,
    )


def get_distributed_context() -> DistributedContext:
    if not dist.is_available() or not dist.is_initialized():
        return DistributedContext()
    return DistributedContext(
        rank=dist.get_rank(),
        local_rank=int(os.environ.get("LOCAL_RANK", "0")),
        world_size=dist.get_world_size(),
        backend=dist.get_backend(),
    )


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()
