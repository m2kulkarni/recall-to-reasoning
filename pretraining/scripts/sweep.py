import subprocess
from itertools import product
from omegaconf import OmegaConf
import os
from glob import glob
import socket


def flatten(config):
    """Flatten a nested dictionary."""
    flat_config = {}
    for k, v in config.items():
        if isinstance(v, dict) or OmegaConf.is_dict(v):
            for k2, v2 in flatten(v).items():
                flat_config[f"{k}.{k2}"] = v2
        else:
            flat_config[k] = v
    return flat_config


def grid_to_list(grid):
    """Convert a grid to a list of configs."""
    flat_grid = flatten(grid)
    iter_overwrites = {}
    flat_overwrites = {}
    for k, v in flat_grid.items():
        if isinstance(v, list) or OmegaConf.is_list(v):
            iter_overwrites[k] = v
        else:
            flat_overwrites[k] = v

    product_values = list(product(*iter_overwrites.values()))
    grid_list = []
    for values in product_values:
        overwrite_dict = dict(zip(iter_overwrites.keys(), values))
        overwrite_dict.update(flat_overwrites)
        grid_list.append(overwrite_dict)
    return grid_list


def get_free_port():
    """Get a random free port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(('', 0))
        return s.getsockname()[1]


def run(cli_args):
    script_file = "OLMo/scripts/train.py"

    if '--debug' in cli_args:
        print("Debug Mode")
        slurm_cpus_per_task = 4
        slurm_job_id = 0
        slurm_task_id = 1
        checkpoints_path = "/tmp/checkpoints"
    else:
        slurm_cpus_per_task = os.environ.get("SLURM_CPUS_PER_TASK")
        slurm_job_id = os.environ.get("SLURM_ARRAY_JOB_ID")
        if slurm_job_id is None:
            slurm_job_id = os.environ.get("SLURM_JOB_ID")
        slurm_task_id = int(os.environ.get("SLURM_ARRAY_TASK_ID", 0))
        checkpoints_path = os.environ.get("CHECKPOINTS_PATH")

    # Load base config and sweep config
    if '--base_config' not in cli_args or '--sweep_config' not in cli_args:
        raise ValueError("Both base_config and sweep_config must be provided")
    
    base_config = OmegaConf.load(cli_args['--base_config'])
    sweep_config = OmegaConf.load(cli_args['--sweep_config'])
    
    # Extract sweep_id for naming
    base_run_name = base_config.get("run_name", "sweep")
    sweep_id = sweep_config.get("sweep_id", "sweep")
    
    # Compute overrides
    if "sweep" in sweep_config:
        list_of_sweeps = sweep_config.pop("sweep")
        config_list = []
        for sweep in list_of_sweeps:
            merged_sweep = OmegaConf.merge(sweep_config, sweep)
            config_list += grid_to_list(merged_sweep)
    else:
        config_list = grid_to_list(sweep_config)
    
    overrides = config_list[slurm_task_id - 1]
    
    # Remove sweep_id from overrides since it's only used for naming
    if 'sweep_id' in overrides:
        del overrides['sweep_id']

    if '--debug' in cli_args:
        print(f"Total configurations: {len(config_list)}")
        print(f"Current configuration: {overrides}")
    
    run_name = f"{base_run_name}_{sweep_id}"
    for k, v in overrides.items():
        run_name += f"_{k}{v}"

    # Get a free port to avoid conflicts with other sweep jobs
    master_port = get_free_port()
    
    launch_args = [
        "torchrun",
        "--nproc_per_node=2",
        f"--master_port={master_port}",
        script_file,
        cli_args['--base_config'],
        f"--run_name={run_name}",
        f"--wandb.name={run_name}",
        f"--save_folder={checkpoints_path}/{run_name}/",
    ]
    for k, v in overrides.items():
        launch_args.append(f"--{k}={v}")

    if '--debug' in cli_args:
        launch_args.append("--wandb=null")
        launch_args.append("--save_overwrite")
        print("Launch command:", " ".join(launch_args))
    subprocess.run(launch_args)


def path_glob(*paths):
    out = []
    for path in paths:
        matches = sorted(glob(path))
        if not matches:
            raise FileNotFoundError(f"{path} does not match any files or dirs")
        out.extend(matches)
    return out


if __name__ == "__main__":
    OmegaConf.register_new_resolver("path.glob", path_glob, replace=True)
    cli_args = OmegaConf.from_cli()
    run(cli_args)