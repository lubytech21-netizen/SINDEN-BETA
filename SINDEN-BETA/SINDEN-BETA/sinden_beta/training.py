from dataclasses import dataclass
import torch

@dataclass
class TrainStepResult:
    loss: float
    grad_norm: float | None

def train_step(model, batch, optimizer, scaler=None, max_grad_norm=1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    input_ids = batch["input_ids"]
    labels = batch.get("labels", input_ids)
    output = model(input_ids, labels=labels)
    loss = output["loss"]
    if loss is None:
        raise RuntimeError("Training batch did not produce a loss.")
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    optimizer.step()
    return TrainStepResult(float(loss.detach()), float(grad_norm))
