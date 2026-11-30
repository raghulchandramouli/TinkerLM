from pathlib import Path

import torch


def set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pick_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def train_steps(
    model: torch.nn.Module,
    batch: torch.Tensor,
    steps: int,
    lr: float,
    seed: int,
    device: torch.device | str | None = None,
) -> list[float]:
    set_seed(seed)
    device = pick_device() if device is None else torch.device(device)
    model.to(device)
    batch = batch.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses: list[float] = []
    model.train()
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model.loss(batch)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return losses


def save_checkpoint(path: str | Path, model: torch.nn.Module) -> None:
    torch.save({"model": model.state_dict()}, path)


def load_checkpoint(path: str | Path, model: torch.nn.Module) -> None:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"])