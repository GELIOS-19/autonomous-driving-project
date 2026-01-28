################################################################################
# Authors: Arjun Sheshadri
################################################################################

import datetime
from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel


class GPUModel(StrEnum):
    NVIDIA_A100 = 'A100'


class SLURMConfig(BaseModel):
    job_name: str = 'Task'
    n_tasks_per_node: int = 24
    gpu_model: GPUModel = GPUModel.NVIDIA_A100
    num_gpu_nodes: int = 2
    time: datetime.timedelta = datetime.timedelta(hours=2)
    log_dir: str = './.logs'
    output_file_name: str = 'task.out'
    env_path: str = './.conda'
    script_path: str = './task.py'


def gen_slurm_script(slurm_config: SLURMConfig):
    with open(Path(__file__).parent / 'template.txt', 'r') as template:
        print(template.read().format(**slurm_config.model_dump()))


gen_slurm_script(slurm_config=SLURMConfig())
