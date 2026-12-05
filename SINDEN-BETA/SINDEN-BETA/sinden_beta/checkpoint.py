from pathlib import Path
import torch
from safetensors.torch import save_file, load_file

def save_shard(state_dict, path: str | Path):
    """Save a CPU state-dict shard. Caller is responsible for rank-specific filenames."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cpu_state = {k: v.detach().contiguous().cpu() for k, v in state_dict.items()}
    save_file(cpu_state, str(path))

def load_shard(path: str | Path, device: str = "cpu"):
    return load_file(str(path), device=device)
