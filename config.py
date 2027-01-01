
# gpt2-medium model config
GPT_CONFIG_SMALL = {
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

GPT_CONFIG_MEDIUM = {
    "vocab_size": 50257,
    "context_length": 1024,
    
    # gpt2-medium settings
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    
    "qkv_bias": False,
    "emb_drop_rate": 0.1,
    "shortcut_drop_rate": 0.1,
    "mha_drop_rate": 0.1,
}

GPT_CONFIG = GPT_CONFIG_MEDIUM

H_PARAMS = {
    "batch_size": 1,
    "num_epochs": 1,
    "lr": 0.004,
    "weight_decay": 0.1,
    "use_quant": False,
    "eval_freq": 50,
    "eval_iter": 5,
}