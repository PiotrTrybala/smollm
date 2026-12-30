
# gpt2-medium model config
GPT_CONFIG = {
    "vocab_size": 50257,
    "context_length": 1024,
    "emb_dim": 1024,
    "n_heads": 16,
    "n_layers": 24,
    "qkv_bias": False,
    "emb_drop_rate": 0.1,
    "shortcut_drop_rate": 0.1,
    "mha_drop_rate": 0.1,
}

H_PARAMS = {
    "batch_size": 1,
    "num_epochs": 10,
    "use_quant": True
}