import torch
import tiktoken

from config import GPT_CONFIG, H_PARAMS
from dataloader import create_dataloaders
from model import Model
from utils import calc_loss_batch, calc_loss_loader, evaluate_model, generate_and_print

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from pathlib import Path

def train(model, train_loader, val_loader, optimizer, device, num_epochs, use_quant, eval_freq, eval_iter, start_context, tokenizer):
    train_losses, val_losses, track_tokens_seen = [], [], []
    tokens_seen, global_step = 0, -1
    
    if use_quant:
        use_amp = device.type == "cuda"
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    
    for epoch in range(num_epochs):
        model.train()
        for input_batch, target_batch in train_loader:
            optimizer.zero_grad(sets_to_none=True)
            # support for bf16 or float16, depending on arch and model
            if use_quant:
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    loss = calc_loss_batch(input_batch, target_batch, model, device)
            else:
                loss = calc_loss_batch(
                    input_batch, target_batch, model, device
                )
                
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
            tokens_seen += input_batch.numel()
            global_step += 1
            
            if global_step % eval_freq == 0:
                train_loss, val_loss = evaluate_model(
                    model, train_loader, val_loader, device, eval_iter
                )
                train_losses.append(train_loss)
                val_losses.append(val_loss)
                track_tokens_seen.append(tokens_seen)
                print(f"Epoch {epoch + 1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}"
                      f"Val loss {val_loss:.3f}"
                      )
        generate_and_print(
            model, tokenizer, device, start_context,
        )

    return train_losses, val_losses, track_tokens_seen

def save_checkpoints(model, optimizer, ckpt_dir: Path, tag: str = "final") -> tuple[Path, Path]:
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    model_path = ckpt_dir / f"model_{tag}.pth"
    opt_path = ckpt_dir / f"optimizer_{tag}.pth"

    torch.save(model.state_dict(), model_path)
    torch.save(optimizer.state_dict(), opt_path)
    return model_path, opt_path

if __name__ == "__main__":
    
    train_path = Path("./dataset/bin/train.bin")
    val_path = Path("./dataset/bin/val.bin")
    ckpt_dir = Path("./checkpoints")
    
    train_loader, val_loader = create_dataloaders(train_path, val_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Model(GPT_CONFIG).to(device)
    
    tokenizer = tiktoken.get_encoding("gpt2")
    
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.0004, weight_decay=0.1
    )
    
    train_losses, val_losses, tokens_seen = train(
        model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=H_PARAMS["num_epochs"],
        use_quant=H_PARAMS["use_quant"],
        eval_freq=5,
        eval_iter=5,
        start_context="Every effort moves you",
        tokenizer=tokenizer
    )
    
    model_path, opt_path = save_checkpoints(model, optimizer, ckpt_dir, tag="final")
    print(f"Saved model to {model_path} and optimizer to {opt_path}")