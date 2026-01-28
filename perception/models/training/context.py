################################################################################
# Authors: Codex
################################################################################

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from datetime import timedelta

import torch
import torch.distributed as dist

from .config import AuxiliaryTrainingConfig


@dataclass
class DistributedContext:
    world_size: int
    rank: int
    local_rank: int
    device: torch.device

    @property
    def is_distributed(self) -> bool:
        return self.world_size > 1

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0


def log_training_config(config: AuxiliaryTrainingConfig, *, rank: int = 0) -> None:
    if rank != 0:
        return
    print('Training configuration:')
    config_dict = config.model_dump()
    print(json.dumps(config_dict, indent=2, default=str))


def setup_distributed_context(config: AuxiliaryTrainingConfig) -> DistributedContext:
    if not config.distributed.enabled:
        device = torch.device(config.device)
        local_rank = device.index if device.index is not None else 0
        return DistributedContext(
            world_size=1, rank=0, local_rank=local_rank, device=device
        )

    if not dist.is_available():
        raise RuntimeError(
            'Distributed training requested but torch.distributed is not available.'
        )

    if 'RANK' not in os.environ or 'WORLD_SIZE' not in os.environ:
        raise RuntimeError(
            'Distributed training requires RANK and WORLD_SIZE environment variables (use torchrun).'
        )

    rank = int(os.environ['RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    local_rank = int(os.environ.get('LOCAL_RANK', rank))

    if torch.cuda.is_available():
        torch.cuda.set_device(local_rank)
        device = torch.device('cuda', local_rank)
    else:
        device = torch.device('cpu')

    dist.init_process_group(
        backend=config.distributed.backend,
        init_method=config.distributed.init_method,
        world_size=world_size,
        rank=rank,
        timeout=timedelta(minutes=15),
    )

    return DistributedContext(
        world_size=world_size, rank=rank, local_rank=local_rank, device=device
    )


def cleanup_distributed_context(context: DistributedContext) -> None:
    if context.is_distributed and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


__all__ = [
    'DistributedContext',
    'log_training_config',
    'setup_distributed_context',
    'cleanup_distributed_context',
]
