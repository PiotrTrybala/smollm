import modal
import json
from pathlib import Path

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch",
        "tiktoken",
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

APP_NAME = "gpt2-medium-pretraining"
app = modal.App(APP_NAME)

dataset_vol = modal.Volume.from_name("gpt-dataset-volume", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("gpt-models-volume", create_if_missing=True)

DATA_MOUNT = Path("/data")
CKPT_MOUNT = Path("/checkpoints")

def save_checkpoint_bundle(
    model,
    optimizer,
    ckpt_dir: Path,
    tag: str,
    epoch: int,
    global_step: int,
    tokens_seen: int,
    train_losses: list[float],
    val_losses: list[float],
    track_tokens_seen: list[int],
    scaler=None,
    ckpt_vol: modal.Volume | None = None,
) -> Path:
    import torch

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"ckpt_{tag}.pt"
    latest_path = ckpt_dir / "latest.json"

    payload = {
        "epoch": epoch,
        "global_step": global_step,
        "tokens_seen": tokens_seen,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "train_losses": train_losses,
        "val_losses": val_losses,
        "track_tokens_seen": track_tokens_seen,
    }
    if scaler is not None and scaler.is_enabled():
        payload["scaler_state_dict"] = scaler.state_dict()

    tmp_path = ckpt_dir / f".tmp_ckpt_{tag}.pt"
    torch.save(payload, tmp_path)
    tmp_path.replace(ckpt_path)

    tmp_meta = ckpt_dir / ".tmp_latest.json"
    tmp_meta.write_text(
        json.dumps(
            {
                "tag": tag,
                "path": str(ckpt_path),
                "epoch": epoch,
                "global_step": global_step,
                "tokens_seen": tokens_seen,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tmp_meta.replace(latest_path)

    if ckpt_vol is not None:
        ckpt_vol.commit()

    return ckpt_path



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

def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    use_amp,
    ckpt_dir,
    grad_clip: int = 1,
    log_freq: int = 100,
    eval_freq: int = 100,
    eval_iter: int = 1
):
    import torch
    from utils import calc_loss_batch, evaluate_model, generate_and_print

    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    start_epoch = 0

    amp_enabled = bool(use_amp and device.type == "cuda")
    if amp_enabled:
        # T4 (Turing) lacks native bfloat16, so use float16 + GradScaler.
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    else:
        amp_dtype = torch.float32
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    try:
        total_batches = len(train_loader)
    except TypeError:
        total_batches = None

    for epoch in range(start_epoch, num_epochs):
        model.train()
        running_loss = 0.0
        step_count = 0

        total_label = f"/{total_batches}" if total_batches is not None else ""
        print(f"Starting Epoch {epoch + 1}/{num_epochs}", flush=True)

        for batch_idx, (input_batch, target_batch) in enumerate(train_loader, start=1):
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

            avg_loss = running_loss / step_count
            if log_freq > 0 and (batch_idx % log_freq == 0 or (total_batches is not None and batch_idx == total_batches)):
                print(
                    f"Epoch {epoch + 1}/{num_epochs} | Batch {batch_idx}{total_label} | "
                    f"Step {global_step:06d} | Loss {batch_loss:.3f} | Avg {avg_loss:.3f} | "
                    f"Tokens {tokens_seen:,}",
                    flush=True,
                )

            if eval_freq > 0 and global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                print(
                    f"Epoch {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f} | Val loss {val_loss:.3f}",
                    flush=True,
                )

        epoch_path = save_checkpoint_bundle(
            model=model,
            optimizer=optimizer,
            ckpt_dir=ckpt_dir,
            tag=f"epoch_{epoch + 1}",
            epoch=epoch + 1,
            global_step=global_step,
            tokens_seen=tokens_seen,
            train_losses=train_losses,
            val_losses=val_losses,
            track_tokens_seen=track_tokens_seen,
            scaler=scaler,
            ckpt_vol=ckpt_vol,
        )
        print(f"Epoch checkpoint saved & committed: {epoch_path}", flush=True)

    return train_losses, val_losses, track_tokens_seen


@app.function(
    image=image,
    gpu="A10G",
    timeout=60 * 60 * 10,
    volumes={
        str(DATA_MOUNT): dataset_vol
    }
)
def training(
    run_tag: str = "v3",
    save_freq: int = 100,
) -> dict:
    import tiktoken
    import torch
    from config import GPT_CONFIG, H_PARAMS
    from dataloader import create_dataloaders
    from model import Model
    from utils import calc_loss_batch
    
    dataset_vol.reload()
    train_path = DATA_MOUNT / "bin" / "train.bin"
    val_path = DATA_MOUNT / "bin" / "val.bin"
    ckpt_dir = CKPT_MOUNT / run_tag

    train_loader, val_loader = create_dataloaders(train_path, val_path)
    print(f"Train loader batches: {len(train_loader)}", flush=True)
    print(f"Val loader batches: {len(val_loader)}", flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(GPT_CONFIG).to(device)
    use_amp = bool(H_PARAMS.get("use_amp", True))

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=H_PARAMS["lr"],
        weight_decay=H_PARAMS["weight_decay"],
    )
    
    train_losses, val_losses, tokens_seen = train(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=H_PARAMS["num_epochs"],
        use_amp=use_amp,
        save_freq=save_freq,
        ckpt_dir=ckpt_dir
    )

    model_path, opt_path = save_checkpoints(model, optimizer, ckpt_dir, tag=run_tag)
    plot_path = ckpt_dir / f"loss_{run_tag}.png"
    save_loss_plot(train_losses, val_losses, tokens_seen, plot_path)
    
    ckpt_vol.commit()

    print(f"Saved model to {model_path} and optimizer to {opt_path}", flush=True)
    return {
        "model_path": str(model_path),
        "optimizer_path": str(opt_path),
        "plot_path": str(plot_path),
        "final_val_loss": val_losses[-1] if val_losses else None,
    }

@app.local_entrypoint()
def main():
    result = training.remote(
        run_tag="v3"
    )
    
    print(f"training finished: {result}")