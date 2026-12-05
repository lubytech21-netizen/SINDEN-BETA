import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from sinden_beta.config import SindenConfig, estimate_parameter_count
from sinden_beta.model import SindenBetaForCausalLM

def main():
    p = argparse.ArgumentParser(description="Guarded SINDEN-BETA training starter.")
    p.add_argument("--config", default="configs/sinden_beta_546b.json")
    p.add_argument("--tokens", required=True, help="Path to a .pt file containing input_ids [batch, seq].")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--allow-large-allocation", action="store_true",
                   help="Explicitly acknowledge that this may require a multi-node GPU cluster.")
    args = p.parse_args()

    cfg = SindenConfig.from_file(args.config)
    count = estimate_parameter_count(cfg)
    if count > 10_000_000_000 and not args.allow_large_allocation:
        raise SystemExit(
            f"Refusing to allocate {count:,} parameters. Use meta inspection for development. "
            "Only pass --allow-large-allocation on a provisioned distributed GPU cluster."
        )
    if count > 10_000_000_000 and torch.cuda.device_count() < 8:
        raise SystemExit(
            "This starter requires at least 8 visible GPUs for the large-model path; "
            "real 546B training needs a properly sized multi-node cluster and distributed wrapping."
        )

    # This is a small-model starter loop, not a complete FSDP/TP 546B trainer.
    model = SindenBetaForCausalLM(cfg).to("cuda" if torch.cuda.is_available() else "cpu")
    batch_ids = torch.load(args.tokens, map_location="cpu", weights_only=True)
    if isinstance(batch_ids, dict):
        batch_ids = batch_ids["input_ids"]
    device = next(model.parameters()).device
    batch_ids = batch_ids.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    model.train()
    for step in range(args.steps):
        optimizer.zero_grad(set_to_none=True)
        out = model(batch_ids, labels=batch_ids)
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        print(f"step={step+1} loss={out['loss'].item():.5f}")
    print("Starter run complete. For production training, integrate FSDP/TP, sharded optimizer states, data streaming, and checkpoint resumption.")

if __name__ == "__main__":
    main()
