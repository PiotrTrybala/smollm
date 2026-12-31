from pathlib import Path
import modal

APP_NAME = "gpt-pretrain"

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
        "dataset"
    )
)

dataset_vol = modal.Volume.from_name("gpt-dataset-vol", create_if_missing=True)
ckpt_vol = modal.Volume.from_name("gpt-checkpoints-vol", create_if_missing=True)

DATA_MOUNT = Path("/data")
CKPT_MOUNT = Path("/checkpoints")

app = modal.App(APP_NAME)


def train(
    model,
    train_loader,
    val_loader,
    optimizer,
    device,
    num_epochs,
    use_quant,
    eval_freq,
    eval_iter,
    start_context,
    tokenizer,
):
    import torch
    from tqdm import tqdm
    from utils import calc_loss_batch, evaluate_model, generate_and_print

    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1

    use_amp = bool(use_quant and device.type == "cuda")
    if use_amp:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    else:
        amp_dtype = torch.float32
        scaler = torch.amp.GradScaler("cuda", enabled=False)

    try:
        total_batches = len(train_loader)
    except TypeError:
        total_batches = None

    for epoch in range(num_epochs):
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

            if use_amp:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=True):
                    loss = calc_loss_batch(input_batch, target_batch, model, device)
            else:
                loss = calc_loss_batch(input_batch, target_batch, model, device)

            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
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

            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)

                postfix["val"] = f"{val_loss:.3f}"
                print(
                    f"Epoch {epoch + 1} (Step {global_step:06d}): "
                    f"Train loss {train_loss:.3f} | Val loss {val_loss:.3f}",
                    flush=True,
                )

            progress.set_postfix(postfix)

        progress.close()
        generate_and_print(model, tokenizer, device, start_context)

    return train_losses, val_losses, track_tokens_seen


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
    gpu="A10G",  # e.g., "T4", "L4", "A10G", "A100", "H100"
    timeout=60 * 60 * 8, 
    volumes={
        str(DATA_MOUNT): dataset_vol,
        str(CKPT_MOUNT): ckpt_vol,
    },
)
def run_training(run_tag: str = "final") -> dict:
    import tiktoken
    import torch
    from config import GPT_CONFIG, H_PARAMS
    from dataloader import create_dataloaders
    from model import Model

    # Refresh volume state in case files were uploaded right before starting
    dataset_vol.reload()

    train_path = DATA_MOUNT / "bin" / "train.bin"
    val_path = DATA_MOUNT / "bin" / "val.bin"
    ckpt_dir = CKPT_MOUNT / run_tag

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

    train_losses, val_losses, tokens_seen = train(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=H_PARAMS["num_epochs"],
        use_quant=H_PARAMS["use_quant"],
        eval_freq=H_PARAMS["eval_freq"],
        eval_iter=H_PARAMS["eval_iter"],
        start_context="Every effort moves you",
        tokenizer=tokenizer,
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
def main(run_tag: str = "final") -> None:
    result = run_training.remote(run_tag=run_tag)
    print("Training finished:", result)
