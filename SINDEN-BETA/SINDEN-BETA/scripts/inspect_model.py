import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sinden_beta.config import SindenConfig, estimate_parameter_count
from sinden_beta.model import SindenBetaForCausalLM

def main():
    parser = argparse.ArgumentParser(description="Inspect SINDEN-BETA on meta device.")
    parser.add_argument("--config", default="configs/sinden_beta_546b.json")
    args = parser.parse_args()
    cfg = SindenConfig.from_file(args.config)
    count = estimate_parameter_count(cfg)
    print(f"Model: {cfg.model_name} {cfg.model_version}")
    print(f"Target parameters: {cfg.target_parameters:,}")
    print(f"Estimated parameters: {count:,}")
    print(f"BF16 weights (decimal GB): {count * 2 / 1e9:.2f}")
    print(f"INT8 weights (decimal GB): {count / 1e9:.2f}")
    print(f"INT4 weights (decimal GB): {count / 2 / 1e9:.2f}")
    print("Constructing metadata only on PyTorch meta device...")
    with torch.device("meta"):
        model = SindenBetaForCausalLM(cfg)
    actual = sum(p.numel() for p in model.parameters())
    print(f"Meta model parameter count: {actual:,}")
    print("No model weights were allocated.")
if __name__ == "__main__":
    main()
