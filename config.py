
# gpt2-medium model config
GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    
    # gpt2-small settings
    "emb_dim": 768,
    "n_heads": 12,
    "n_layers": 12,
    
    "qkv_bias": False,
    "emb_drop_rate": 0.1,
    "shortcut_drop_rate": 0.1,
    "mha_drop_rate": 0.1,
}

H_PARAMS = {
    "batch_size": 1,
    "num_epochs": 1,
    "lr": 0.004,
    "weight_decay": 0.1,
    "use_quant": False,
    "eval_freq": 20,
    "eval_iter": 10,
}