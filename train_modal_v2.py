import json
from pathlib import Path
import modal

APP_NAME = "gpt2-small-pretraining"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "tiktoken",
        "tqdm",
        "matplotlib",
    )
    .add_local_python_source(
        "config",
        "dataloader",
        "model",
        "utils",
        "dataset",
    )
)

dataset_volume = modal.Volume.from_name("gpt-dataset-vol", create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("gpt-checkpoints-vol", create_if_missing=True)

DATA_MOUNT = Path("/data")
CHECKPOINT_MOUNT = Path("/checkpoints")

app = modal.App(APP_NAME)

def load_latest_checkpoint(ckpt_dir: Path, model, optimizer, scaler=None, device="cpu") -> dict | None:
    import torch

    latest_path = ckpt_dir / "latest.json"
    ckpt_path: Path | None = None

    if latest_path.is_file():
        try:
            latest = json.loads(latest_path.read_text(encoding="utf-8"))
            candidate = Path(latest.get("path", ""))
            if candidate.is_file():
                ckpt_path = candidate
            else:
                # Fallback if path was recorded from another mount/prefix
                alt = ckpt_dir / candidate.name
                if alt.is_file():
                    ckpt_path = alt
        except Exception as exc:
            print(f"[CKPT] Failed to parse {latest_path}: {exc}", flush=True)

    if ckpt_path is None:
        candidates = sorted(ckpt_dir.glob("ckpt_*.pt"))
        if not candidates:
            print(f"[CKPT] No checkpoint found in {ckpt_dir}; starting fresh.", flush=True)
            return None
        ckpt_path = candidates[-1]
        print(f"[CKPT] latest.json missing/stale; falling back to {ckpt_path}", flush=True)

    print(f"[CKPT] Loading checkpoint: {ckpt_path}", flush=True)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    missing, unexpected = model.load_state_dict(payload["model_state_dict"], strict=True)
    if missing or unexpected:
        print(f"[CKPT] State dict warning: missing={missing}, unexpected={unexpected}", flush=True)

    if "optimizer_state_dict" in payload and optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    if scaler is not None and payload.get("scaler_state_dict") and scaler.is_enabled():
        scaler.load_state_dict(payload["scaler_state_dict"])

    return payload

def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    use_amp,
    tokenizer,
    ckpt_dir: Path,
    ckpt_vol: modal.Volume | None = None,
    save_freq: int = 500,
    keep_last: int = 3,
    resume: bool = True,
    grad_clip: float = 1.0,
):
    import torch
    from tqdm import tqdm
    from utils import calc_loss_batch, evaluate_model, generate_and_print
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    start_epoch = 0
    
    amp_enabled = bool(use_amp and device.type == "cuda")
    if amp_enabled:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    else:
        amp_dtype = torch.float32
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    if resume:
        state = load_latest_checkpoint(ckpt_dir, model, optimizer, scaler=scaler, device=device)
        if state is not None:
            start_epoch = state["epoch"]
            global_step = state["global_step"]
            tokens_seen = state["tokens_seen"]
            train_losses = list(state.get("train_losses", []))
            val_losses = list(state.get("val_losses", []))
            track_tokens_seen = list(state.get("track_tokens_seen", []))
            print(
                f"Resumed from step {global_step} (epoch {start_epoch}, tokens {tokens_seen:,})",
                flush=True,
            )
            
    try:
        total_batches = len(train_loader)
    except TypeError:
        total_batches = None

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        step_count = 0

        progress = tqdm(
            train_loader,
            desc=f"Epoch {epoch + 1}/{num_epochs}",
            total=total_batches,
            unit="batch",
            dynamic_ncols=True,
            disable=False,
        )
        
        for input_batch, target_batch in progress:
            optimizer.zero_grad(set_to_none=True)

            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    loss = calc_loss_batch(input_batch, target_batch, model, device)
            else:
                loss = calc_loss_batch(input_batch, target_batch, model, device)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                if grad_clip > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                if grad_clip > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            batch_loss = float(loss.detach().item())
            running_loss += batch_loss
            step_count += 1

            tokens_seen += input_batch.numel()
            global_step += 1
            
            postfix = {
                "loss": f"{batch_loss:.3f}",
                "avg": f"{running_loss / step_count:.3f}",
                "step": global_step,
                "tokens": f"{tokens_seen:,}",
            }

def save_checkpoints(
    model, optimizer, ckpt_dir: Path, tag: str = "final"
) -> tuple[Path, Path]:
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_path = ckpt_dir / f"model_{tag}.pth"
    opt_path = ckpt_dir / f"optimizer_{tag}.pth"

    torch.save(model.state_dict(), model_path)
    torch.save(optimizer.state_dict(), opt_path)
    return model_path, opt_path

def save_loss_plot(train_losses, val_losses, tokens_seen, out_path: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    fig, ax1 = plt.subplots(figsize=(7, 4))
    ax1.plot(range(len(train_losses)), train_losses, label="Training loss")
    ax1.plot(range(len(val_losses)), val_losses, linestyle="--", label="Validation loss")
    ax1.set_xlabel("Evaluations")
    ax1.set_ylabel("Loss")
    ax1.xaxis.set_major_locator(MaxNLocator(integer=True))
    ax1.legend(loc="upper right")

    ax2 = ax1.twiny()
    ax2.plot(tokens_seen, train_losses, alpha=0)
    ax2.set_xlabel("Tokens seen")

    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 10,
    volumes={
        str(DATA_MOUNT): dataset_volume,
        str(CHECKPOINT_MOUNT): checkpoint_volume
    }
)
def training_loop(
    run_tag: str = "v1",
    save_freq: int = 1000,
    keep_last: int = 3,
    resume: bool = True
) -> dict:
    import tiktoken
    import torch
    from config import GPT_CONFIG, H_PARAMS
    from dataloader import create_dataloaders
    from model import Model
    from utils import calc_loss_batch
    
    dataset_volume.reload()
    checkpoint_volume.reload()
    
    train_path = DATA_MOUNT / "bin" / "train.bin"
    val_path = DATA_MOUNT / "bin" / "val.bin"
    checkpoint_path = CHECKPOINT_MOUNT / run_tag

    train_loader, val_loader = create_dataloaders(train_path, val_path)
    print(f"Train loader batches: {len(train_loader)}", flush=True)
    print(f"Val loader batches: {len(val_loader)}", flush=True)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(GPT_CONFIG).to(device)
    tokenizer = tiktoken.get_encoding("gpt2")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=H_PARAMS["lr"],
        weight_decay=H_PARAMS["weight_decay"],
    )
    
    use_amp = bool(H_PARAMS.get("use_amp", True))
    
    train_losses, val_losses, tokens_seen = train(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=H_PARAMS["num_epochs"],
        use_amp=use_amp,
        tokenizer=tokenizer,
        checkpoint_dir=checkpoint_path,
        checkpoint_volume=checkpoint_volume,
        save_freq=save_freq,
        keep_last=keep_last,
        resume=resume
    )
        
    model_path, opt_path = save_checkpoints(model, optimizer, checkpoint_path, tag=run_tag)
    plot_path = checkpoint_path / f"loss_{run_tag}.png"
    save_loss_plot(train_losses, val_losses, tokens_seen, plot_path)

    checkpoint_volume.commit()
    print(f"Saved model to {model_path} and optimizer to {opt_path}", flush=True)
    return {
        "model_path": str(model_path),
        "optimizer_path": str(opt_path),
        "plot_path": str(plot_path),
        "final_val_loss": val_losses[-1] if val_losses else None,
    }
@app.local_entrypoint()
def main(
    run_tag: str = "v1",
    save_freq: int = 1000,
    keep_last: int = 3,
    resume: bool = True,
) -> None:
    result = training_loop.remote(
        run_tag=run_tag,
        save_freq=save_freq,
        keep_last=keep_last,
        resume=resume
    )
    print(f"training finished: {result}")