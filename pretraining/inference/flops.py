def mamba_flops(L, mlp_ratio=8, d_model=768, d_state=16, layers=12):
    dff = mlp_ratio * d_model
    return layers * (9 * L * d_model * d_state + 4 * L * d_model * dff)

def mamba2_flops(L, mlp_ratio=8, d_model=768, heads=12, layers=12):
    dff = mlp_ratio * d_model
    return layers * (5 * L * d_model**2 // heads + 4 * L * d_model * dff)

def gla_flops(L, mlp_ratio=8, d_model=768, heads=12, layers=12):
    dff = mlp_ratio * d_model
    return layers * (7 * L * d_model**2 // heads + 4 * L * d_model * dff)

def gdn_flops(L, mlp_ratio=8, d_model=768, heads=12, layers=12):
    dff = mlp_ratio * d_model
    return layers * (8 * L * d_model**2 // heads + 4 * L * d_model * dff)

def transformer_flops(L, mlp_ratio=8, d_model=768, layers=12):
    dff = mlp_ratio * d_model
    return layers * (8 * L * d_model**2 + 2 * L**2 * d_model + 4 * L * d_model * dff)

def calculate_flops(model_config, seq_length):
    total_layers = model_config.get('num_layers', 12)
    d_model = model_config.get('d_model', 768)
    mlp_ratio = model_config.get('mlp_ratio', 8)

    if hasattr(model_config, 'mamba') and model_config.mamba is not None and model_config.mamba.layers:
        d_state = model_config.mamba.get('d_state', 16)
        a_layers = len(model_config.mamba.layers)
        b_layers = total_layers - a_layers

        return mamba_flops(seq_length, mlp_ratio, d_model, d_state, a_layers) + transformer_flops(seq_length, mlp_ratio, d_model, b_layers)
    
    if hasattr(model_config, 'mamba2') and model_config.mamba2 is not None and model_config.mamba2.layers:
        heads = model_config.mamba2.get('heads', 12)
        a_layers = len(model_config.mamba2.layers)
        b_layers = total_layers - a_layers

        return mamba2_flops(seq_length, mlp_ratio, d_model, heads, a_layers) + transformer_flops(seq_length, mlp_ratio, d_model, b_layers)

    if hasattr(model_config, 'gla') and model_config.gla is not None and model_config.gla.layers:
        heads = model_config.gla.get('heads', 12)
        a_layers = len(model_config.gla.layers)
        b_layers = total_layers - a_layers

        return gla_flops(seq_length, mlp_ratio, d_model, heads, a_layers) + transformer_flops(seq_length, mlp_ratio, d_model, b_layers)

    if hasattr(model_config, 'gdn') and model_config.gdn is not None and model_config.gdn.layers:
        heads = model_config.gdn.get('heads', 12)
        a_layers = len(model_config.gdn.layers)
        b_layers = total_layers - a_layers

        return gdn_flops(seq_length, mlp_ratio, d_model, heads, a_layers) + transformer_flops(seq_length, mlp_ratio, d_model, b_layers)

    return transformer_flops(seq_length, mlp_ratio, d_model, total_layers)


    


