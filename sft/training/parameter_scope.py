"""Select the exact source-audio embedding tables from the pinned Hibiki layout."""


def select_trainable(model, scope):
    if scope == "full":
        model.requires_grad_(True)
        return dict(model.named_parameters())
    if scope != "hindi_input_embeddings":
        raise ValueError(f"Unknown training scope: {scope}")
    if (model.n_q, model.dep_q, model.audio_offset, len(model.emb)) != (32, 16, 1, 32):
        raise ValueError("Expected 16 English output books followed by 16 Hindi input books")

    names = {f"emb.{i}.weight" for i in range(16, 32)}
    parameters = dict(model.named_parameters(remove_duplicate=False))
    if names - parameters.keys():
        raise ValueError(f"Missing expected source tables: {sorted(names - parameters.keys())}")
    selected = {name: parameters[name] for name in sorted(names)}
    selected_ids = {id(p) for p in selected.values()}
    if len(selected_ids) != len(names) or any(id(p) in selected_ids for name, p in parameters.items() if name not in names):
        raise ValueError("A source embedding tensor is shared with another parameter")
    model.requires_grad_(False)
    for parameter in selected.values():
        parameter.requires_grad_(True)
    return selected


def verify_frozen_export(initial, exported, trainable, *, model_type=None):
    """Verify the export against SFT75 after the loader's deterministic initialization."""
    from safetensors import safe_open
    import torch

    with safe_open(str(initial), framework="pt", device="cpu") as before, safe_open(
        str(exported), framework="pt", device="cpu"
    ) as after:
        names = set(before.keys())
        if names != set(after.keys()) or set(trainable) - names:
            raise ValueError("Initial and exported checkpoint tensor keys differ")
        changed = []
        loader_rewrites = []
        for name in sorted(names):
            a, b = before.get_tensor(name), after.get_tensor(name)
            if (a.shape, a.dtype) != (b.shape, b.dtype):
                raise ValueError(f"Shape or dtype changed for {name}")
            if model_type == "hibiki" and name == "text_emb.weight":
                # Moshi 0.2.13's Hibiki loader sets the input EOS embedding to the PAD row.
                a = a.clone()
                a[2].copy_(a[3])
                loader_rewrites.append("text_emb.weight[2] <- initial text_emb.weight[3]")
            if torch.equal(a.reshape(-1).view(torch.uint8), b.reshape(-1).view(torch.uint8)):
                continue
            if name not in trainable:
                raise ValueError(f"Frozen checkpoint tensor changed: {name}")
            changed.append(name)
    return {"frozen_tensors_equal": len(names) - len(trainable), "changed_exported_tables": changed,
            "expected_loader_rewrites": loader_rewrites}
