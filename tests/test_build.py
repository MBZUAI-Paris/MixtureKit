import glob
import json
import os
import re

import pytest
import torch
from safetensors.torch import load_file

from MixtureKit import build_moe
from conftest import FAMILIES, PROMPT, load, moe_config

METHODS = ["btx", "traditional", "bts"]


def read_weights(path):
    weights = {}
    for file in glob.glob(os.path.join(path, "*.safetensors")):
        weights.update(load_file(file))
    return weights


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("method", METHODS)
def test_forward_and_cached_generation(experts, build, family, method):
    model = load(build(method, experts[family], f"{family}{method}")).eval()
    with torch.no_grad():
        logits = model(input_ids=PROMPT).logits
    assert torch.isfinite(logits).all()

    cached = model.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=True)
    uncached = model.generate(PROMPT, max_new_tokens=6, do_sample=False, use_cache=False)
    assert torch.equal(cached, uncached)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("method", METHODS)
def test_trainable_weights_receive_gradients(experts, build, family, method):
    model = load(build(method, experts[family], f"{family}{method}")).train()
    if method == "bts":
        trainable = [p for n, p in model.named_parameters() if ".stitches.w_proj." in n]
    else:
        trainable = [p for n, p in model.named_parameters() if n.endswith(".gate.weight")]
    assert trainable
    model(input_ids=PROMPT, labels=PROMPT).loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in trainable)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_identical_experts_reproduce_the_base_model(experts, build, family, method):
    same = [experts[family][0]] * 3
    model = load(build(method, same, f"{family}{method}same")).eval()
    base = load(experts[family][0]).eval()
    with torch.no_grad():
        diff = (model(input_ids=PROMPT).logits - base(input_ids=PROMPT).logits).abs().max()
    assert diff < 1e-5


@pytest.mark.parametrize("reentrant", [None, True, False])
@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_load_balancing_loss_trains_routers(experts, build, method, reentrant):
    model = load(build(method, experts["qwen3"], f"qwen3{method}"))
    for name, param in model.named_parameters():
        param.requires_grad_(name.endswith(".gate.weight"))
    if reentrant is not None:
        model.gradient_checkpointing_enable({"use_reentrant": reentrant})
        model.enable_input_require_grads()
    model.train()

    grads = []
    for alpha in (0.0, 1.0):
        model.set_load_balancing_alpha(alpha)
        model.zero_grad()
        model(input_ids=PROMPT, labels=PROMPT).loss.backward()
        grads.append(torch.cat([p.grad.flatten() for p in model.parameters() if p.requires_grad]))
    assert not torch.allclose(grads[0], grads[1])

    # The gradient is the one of loss + aux_loss
    model.set_load_balancing_alpha(1.0)
    outputs = model(input_ids=PROMPT, labels=PROMPT)
    # Averaged over the routers: 1 for a perfectly balanced load, at most num_experts / top_k
    assert 0.9 < outputs.aux_loss.item() <= 1.5
    model.eval()
    assert getattr(model(input_ids=PROMPT), "aux_loss", None) is None


def test_load_balancing_gradient_matches_explicit_loss(experts, build):
    model = load(build("btx", experts["qwen3"], "qwen3btx")).train()
    model.set_load_balancing_alpha(1.0)
    routers = [p for n, p in model.named_parameters() if n.endswith(".gate.weight")]

    model.zero_grad()
    model(input_ids=PROMPT, labels=PROMPT).loss.backward()
    attached = [p.grad.clone() for p in routers]

    # Same gradient with the loss written explicitly from the router outputs
    from importlib import import_module

    modeling = import_module(type(model).__module__)
    model.zero_grad()
    captured = []
    hooks = [
        m.gate.register_forward_hook(lambda mod, inp, out: captured.append(out))
        for m in model._routed_modules
    ]
    model.set_load_balancing_alpha(0.0)
    ce = model(input_ids=PROMPT, labels=PROMPT).loss
    for h in hooks:
        h.remove()
    k = model.config.num_experts_per_tok
    aux = sum(
        modeling.switch_load_balancing_loss(logits, logits.topk(k, dim=-1).indices, model.config.num_experts)
        for logits in captured
    ) / len(captured)
    (ce + aux).backward()
    for a, b in zip(attached, routers):
        assert torch.allclose(a, b.grad, atol=1e-6)


@pytest.mark.parametrize("family", ["qwen3", "gemma3"])
def test_bts_beam_search_matches_uncached(experts, build, family):
    model = load(build("bts", experts[family], f"{family}bts")).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if ".stitches." in name:
                param.normal_(0, 0.5)
    kwargs = dict(max_new_tokens=6, do_sample=False, num_beams=3, pad_token_id=0)
    assert torch.equal(
        model.generate(PROMPT, use_cache=True, **kwargs),
        model.generate(PROMPT, use_cache=False, **kwargs),
    )


@pytest.mark.parametrize("method", METHODS)
def test_streaming_matches_full_loading(experts, build, method):
    streamed = read_weights(build(method, experts["llama"], f"llama{method}", streaming=True))
    loaded = read_weights(build(method, experts["llama"], f"llama{method}", streaming=False))
    assert streamed.keys() == loaded.keys()
    assert all(torch.equal(streamed[k], loaded[k]) for k in streamed)


def test_fresh_bts_build_has_all_stitch_weights(experts, build):
    path = build("bts", experts["gemma3"], "gemma3bts")
    _, info = load(path, output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    weights = read_weights(path)
    stitches = [k for k in weights if ".stitches." in k]
    assert stitches
    for key in stitches:
        expected = torch.eye(32) if ".w_proj." in key else torch.zeros(32, 32)
        assert torch.equal(weights[key], expected)


def test_merged_config(experts, build):
    config = json.load(open(os.path.join(build("btx", experts["llama"], "llamabtx"), "config.json")))
    assert config["architectures"] == ["MixtureKitForCausalLM"]
    assert config["base_model_class"] == "LlamaForCausalLM"
    assert config["num_experts"] == 3
    assert config["router_layers_index"] == [0, 1, 2, 3]


def test_rebuild_replaces_previous_shards(experts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    build_moe(config=moe_config("btx", "rebuilt", experts["qwen3"][:2]), torch_dtype=torch.float32)
    from MixtureKit.MoeExperts import MoeExperts

    merger = MoeExperts(
        moe_config("btx", "rebuilt", experts["qwen3"]), torch_dtype=torch.float32, max_shard_size="20KB"
    )
    merger.compose()
    merger.save_checkpoint("models_merge/rebuilt")
    files = sorted(os.listdir("models_merge/rebuilt"))
    assert "model.safetensors" not in files
    assert "model.safetensors.index.json" in files

    model = load("models_merge/rebuilt")
    expert = load(experts["qwen3"][2])
    assert torch.equal(
        model.model.layers[0].mlp.up_proj.experts.expert_2.weight,
        expert.model.layers[0].mlp.up_proj.weight,
    )


def test_experts_with_different_architectures_raise(experts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    mixed = [experts["llama"][0], experts["qwen3"][1]]
    with pytest.raises(ValueError):
        build_moe(config=moe_config("btx", "mixed", mixed), torch_dtype=torch.float32)


def test_checkpoint_layout(experts, build):
    btx = read_weights(build("btx", experts["llama"], "llamabtx"))
    assert "model.layers.0.mlp.up_proj.gate.weight" not in btx  # routers start untrained
    assert "model.layers.0.mlp.up_proj.experts.expert_2.weight" in btx
    traditional = read_weights(build("traditional", experts["llama"], "llamatraditional"))
    assert "model.layers.0.mlp.experts.2.up_proj.weight" in traditional
    bts = read_weights(build("bts", experts["llama"], "llamabts"))
    assert "model.expert_layers.3.1.mlp.up_proj.weight" in bts
    assert "model.expert_embed_tokens.1.weight" in bts


def test_modeling_files_are_small_and_standalone(experts, build):
    path = build("btx", experts["llama"], "llamabtx")
    modeling = open(os.path.join(path, "modeling_llamabtx.py")).read()
    # Loadable without MixtureKit installed
    assert not re.search(r"^\s*(import|from)\s+MixtureKit\b", modeling, flags=re.MULTILINE)
    assert "class MixtureKitForCausalLM(_Base)" in modeling


@pytest.mark.parametrize("method", METHODS)
def test_multimodal_experts_merge_their_language_model(experts, build, method):
    path = build(method, experts["gemma3mm"], f"gemma3mm{method}")
    weights = read_weights(path)
    assert not any("vision" in k or "multi_modal" in k for k in weights)
    model = load(path).eval()
    cached = model.generate(PROMPT, max_new_tokens=4, do_sample=False, use_cache=True)
    assert torch.equal(cached, model.generate(PROMPT, max_new_tokens=4, do_sample=False, use_cache=False))

    # The averaged attention is the mean of the three language models
    if method != "bts":
        # Read from the files: the layout of the language model depends on the version
        stored = [read_weights(p) for p in experts["gemma3mm"]]
        source = next(k for k in stored[0] if k.endswith("layers.1.self_attn.o_proj.weight"))
        key = "model.layers.1.self_attn.o_proj.weight"
        mean = sum(w[source] for w in stored) / 3
        assert torch.allclose(weights[key], mean, atol=1e-6)


@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_load_balancing_gradient_follows_loss_scaling(experts, build, method):
    """Gradient accumulation and fp16 loss scaling multiply the whole loss."""
    model = load(build(method, experts["qwen3"], f"qwen3{method}")).train()
    routers = [p for n, p in model.named_parameters() if n.endswith(".gate.weight")]

    def router_grads(alpha, scale):
        model.set_load_balancing_alpha(alpha)
        model.zero_grad()
        (model(input_ids=PROMPT, labels=PROMPT).loss * scale).backward()
        return torch.cat([p.grad.flatten() for p in routers])

    for scale in (0.0, 0.5, 4.0):
        aux_part = router_grads(1.0, scale) - router_grads(0.0, scale)
        reference = router_grads(1.0, 1.0) - router_grads(0.0, 1.0)
        assert torch.allclose(aux_part, scale * reference, atol=1e-6)


def test_return_dict_false_in_training(experts, build):
    model = load(build("btx", experts["qwen3"], "qwen3btx")).train()
    model.set_load_balancing_alpha(1.0)
    loss = model(input_ids=PROMPT, labels=PROMPT, return_dict=False)[0]
    reference = model(input_ids=PROMPT, labels=PROMPT)
    assert torch.allclose(loss, reference.loss, atol=1e-5)


def test_bts_deepcopy_uses_its_own_experts(experts, build):
    import copy

    model = load(build("bts", experts["qwen3"], "qwen3bts")).eval()
    twin = copy.deepcopy(model)
    with torch.no_grad():
        before = twin(input_ids=PROMPT).logits
        for embed in model.model.expert_embed_tokens:
            embed.weight.zero_()
        assert torch.equal(twin(input_ids=PROMPT).logits, before)
        for embed in twin.model.expert_embed_tokens:
            embed.weight.zero_()
        assert not torch.equal(twin(input_ids=PROMPT).logits, before)


@pytest.mark.parametrize("method", METHODS)
def test_save_pretrained_roundtrip(experts, build, method, tmp_path):
    model = load(build(method, experts["llama"], f"llama{method}")).eval()
    model.save_pretrained(tmp_path)
    reloaded = load(str(tmp_path)).eval()
    with torch.no_grad():
        assert torch.equal(model(input_ids=PROMPT).logits, reloaded(input_ids=PROMPT).logits)


def test_bts_layers_are_not_split_across_devices(experts, build):
    model = load(build("bts", experts["llama"], "llamabts"))
    assert any(name.startswith("Bts") for name in model._no_split_modules)


def test_generation_config_has_no_null_values(experts, build):
    path = build("btx", experts["gemma3"], "gemma3btx")
    generation = json.load(open(os.path.join(path, "generation_config.json")))
    assert None not in generation.values()


def test_legacy_rope_fields():
    from MixtureKit.MoeExperts import _add_legacy_rope_fields

    config = {"rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}
    _add_legacy_rope_fields(config)
    assert config["rope_theta"] == 1e6 and "rope_scaling" not in config

    gemma = {
        "rope_parameters": {
            "full_attention": {"rope_type": "linear", "factor": 8.0, "rope_theta": 1e6},
            "sliding_attention": {"rope_type": "default", "rope_theta": 1e4},
        }
    }
    _add_legacy_rope_fields(gemma)
    assert gemma["rope_theta"] == 1e6 and gemma["rope_local_base_freq"] == 1e4
    assert gemma["rope_scaling"] == {"rope_type": "linear", "factor": 8.0}


def test_upgrade_traditional_checkpoint_from_previous_layout(experts, build, tmp_path):
    """Previous versions stored the router on the layer and the experts per projection."""
    import shutil

    from MixtureKit import upgrade_checkpoint
    from safetensors.torch import save_file

    current = build("traditional", experts["llama"], "llamatraditional")
    old = tmp_path / "oldtraditional"
    shutil.copytree(current, old)
    for name in os.listdir(old):
        if name.endswith(".py"):
            os.remove(old / name)
    weights = read_weights(str(old))
    previous = {}
    for key, value in weights.items():
        match = re.match(r"(.*\.layers\.\d+)\.mlp\.experts\.(\d+)\.([^.]+)\.(weight|bias)$", key)
        previous[f"{match[1]}.mlp.{match[3]}.experts.expert_{match[2]}.{match[4]}" if match else key] = value
    for layer in range(4):
        previous[f"model.layers.{layer}.gate.weight"] = torch.randn(3, 32)
    save_file(previous, str(old / "model.safetensors"), metadata={"format": "pt"})
    config = json.load(open(old / "config.json"))
    for key in ("auto_map", "base_model_class", "architectures"):
        config.pop(key)
    json.dump(config, open(old / "config.json", "w"))

    upgrade_checkpoint(str(old), "LlamaForCausalLM")
    _, info = load(str(old), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    upgraded = read_weights(str(old))
    assert torch.equal(upgraded["model.layers.2.mlp.gate.weight"], previous["model.layers.2.gate.weight"])


def test_upgrade_rejects_a_wrong_base_class(experts, build, tmp_path):
    import shutil

    from MixtureKit import upgrade_checkpoint

    old = tmp_path / "wrongbase"
    shutil.copytree(build("btx", experts["llama"], "llamabtx"), old)
    config = json.load(open(old / "config.json"))
    for key in ("auto_map", "base_model_class", "architectures"):
        config.pop(key)
    json.dump(config, open(old / "config.json", "w"))
    before = sorted(os.listdir(old))
    with pytest.raises(ValueError):
        upgrade_checkpoint(str(old), "Gemma3ForCausalLM")
    # Nothing was changed
    assert sorted(os.listdir(old)) == before


def test_bts_rejects_experts_with_different_vocabularies(experts, tmp_path, monkeypatch):
    from transformers import AutoModelForCausalLM

    path = tmp_path / "bigger_vocab"
    model = AutoModelForCausalLM.from_pretrained(experts["llama"][1])
    model.resize_token_embeddings(model.config.vocab_size + 8)
    model.save_pretrained(path)
    for name in os.listdir(experts["llama"][1]):
        if name.startswith(("tokenizer", "special_tokens")):
            import shutil

            shutil.copy(os.path.join(experts["llama"][1], name), path)
    monkeypatch.chdir(tmp_path)
    for streaming in (True, False):
        with pytest.raises(ValueError, match="vocabulary"):
            build_moe(
                config=moe_config("bts", "mixedvocab", [experts["llama"][0], str(path)]),
                torch_dtype=torch.float32,
                streaming=streaming,
            )


def _without_dropout(model):
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return model


@pytest.mark.parametrize("family", ["llama", "gemma3"])
def test_bts_two_forwards_before_backward_with_checkpointing(experts, build, family):
    """Each forward pass keeps its own expert embeddings when the layers are recomputed."""
    other = PROMPT.flip(-1)
    grads = []
    for checkpointing in (False, True):
        model = _without_dropout(load(build("bts", experts[family], f"{family}bts")))
        if checkpointing:
            model.gradient_checkpointing_enable()
        model.train()
        loss = model(input_ids=PROMPT, labels=PROMPT).loss + model(input_ids=other, labels=other).loss
        loss.backward()
        grads.append({n: p.grad for n, p in model.named_parameters() if p.grad is not None})
    assert grads[0].keys() == grads[1].keys()
    for name in grads[0]:
        assert torch.allclose(grads[0][name], grads[1][name], atol=1e-6), name


def test_bts_needs_input_ids(experts, build):
    model = load(build("bts", experts["llama"], "llamabts")).eval()
    with torch.no_grad():
        embeds = model.get_input_embeddings()(PROMPT)
        model(input_ids=PROMPT)  # the embeddings of another forward pass are not reused
        with pytest.raises(ValueError, match="input_ids"):
            model(inputs_embeds=embeds)


@pytest.mark.parametrize("family", ["llama", "gemma3"])
def test_bts_with_embedding_noise(experts, build, family):
    """Hooks changing the hub embedding (NEFTune, PEFT on the embeddings) keep the expert streams."""
    model = _without_dropout(load(build("bts", experts[family], f"{family}bts")))
    reference = model(input_ids=PROMPT, labels=PROMPT).loss
    handle = model.get_input_embeddings().register_forward_hook(lambda module, args, output: output + 0.0)
    model.gradient_checkpointing_enable()
    model.train()
    loss = model(input_ids=PROMPT, labels=PROMPT).loss
    loss.backward()
    handle.remove()
    assert torch.allclose(loss, reference, atol=1e-6)


def test_bts_streams_keep_their_shared_keys_and_values(experts, tmp_path, monkeypatch):
    """Gemma 4 layers reusing the keys and values of earlier layers read those of their stream."""
    transformers = pytest.importorskip("transformers")
    if not hasattr(transformers, "Gemma4ForCausalLM"):
        pytest.skip("Gemma 4 needs a recent transformers version")
    from conftest import family_config, make_tokenizer

    tokenizer = make_tokenizer()
    config = family_config(
        "gemma4", len(tokenizer),
        layer_types=["sliding_attention", "full_attention"] * 2, num_kv_shared_layers=2,
    )
    paths = []
    for idx in range(2):
        torch.manual_seed(idx)
        path = tmp_path / f"kvshared_{idx}"
        transformers.AutoModelForCausalLM.from_config(config).save_pretrained(path)
        tokenizer.save_pretrained(path)
        paths.append(str(path))
    monkeypatch.chdir(tmp_path)
    # A single stitch layer, on the last block: the hub is the first expert before it
    build_moe(moe_config("bts", "kvshared", paths, stitch_freq=5), torch_dtype=torch.float32)
    model = load("models_merge/kvshared").eval()
    hub = load(paths[0]).eval()
    outputs = {}
    for name, m in (("moe", model), ("hub", hub)):
        m.model.layers[2].register_forward_hook(
            lambda module, args, output, name=name: outputs.__setitem__(name, output[0] if isinstance(output, tuple) else output)
        )
    with torch.no_grad():
        output = model(input_ids=PROMPT, return_shared_kv_states=True)
        hub(input_ids=PROMPT)
    # The store returned keeps the layout of transformers (layer type -> keys and values),
    # in the transformers versions that return it
    assert set(getattr(output, "shared_kv_states", None) or {}) <= set(config.layer_types)
    hidden_size = config.hidden_size
    assert (outputs["moe"][..., :hidden_size] - outputs["hub"]).abs().max() < 1e-5


def test_btx_without_any_routed_layer_raises(experts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = moe_config("btx", "norouter", experts["llama"], router_layers=["mlp.missing_proj"])
    with pytest.raises(ValueError, match="router_layers_index"):
        build_moe(config, torch_dtype=torch.float32)
    assert not os.path.exists("models_merge/norouter/config.json")


def test_saving_again_keeps_the_rotary_fields_of_transformers_4(experts, build, tmp_path):
    """A model trained (saved again) with transformers 5 still loads the same with transformers 4."""
    built = json.load(open(os.path.join(build("btx", experts["llama"], "llamabtx"), "config.json")))
    load(build("btx", experts["llama"], "llamabtx")).save_pretrained(tmp_path / "saved")
    saved = json.load(open(tmp_path / "saved" / "config.json"))
    for key in ("rope_theta", "rope_scaling", "rope_local_base_freq"):
        assert saved.get(key) == built.get(key), key
    assert "rope_theta" in saved


def test_build_moe_has_the_defaults_of_the_command(experts, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = {
        "moe_method": "traditional",
        "model_type": "minimal",
        "experts": [{"expert_name": f"e{i}", "model_id": p} for i, p in enumerate(experts["qwen3"][:2])],
    }
    path = build_moe(config, torch_dtype=torch.float32)
    assert json.load(open(os.path.join(path, "config.json")))["num_experts_per_tok"] == 2


def test_upgrade_refreshes_the_modeling_files_of_a_current_model(experts, build, tmp_path):
    import shutil

    from MixtureKit import upgrade_checkpoint

    path = tmp_path / "model"
    shutil.copytree(build("btx", experts["llama"], "llamabtx"), path)
    modeling = next(path.glob("modeling_*.py"))
    current = modeling.read_text()
    modeling.write_text(current.replace("token_mask", "old_name"))  # an older template
    upgrade_checkpoint(str(path), "LlamaForCausalLM")
    assert modeling.read_text() == current
    assert load(str(path))(input_ids=PROMPT).logits.isfinite().all()


def test_fp32_bf16_averaging_is_permutation_invariant_and_accurate(experts, tmp_path):
    """Shared-weight averaging accumulates in float32 before a single cast to bfloat16."""
    order_a = experts["llama"]
    order_b = [experts["llama"][2], experts["llama"][0], experts["llama"][1]]
    out_a = tmp_path / "bf16_a"
    out_b = tmp_path / "bf16_b"
    out_ns = tmp_path / "bf16_ns"

    build_moe(moe_config("traditional", "bf16a", order_a), torch_dtype=torch.bfloat16, output_dir=str(out_a), streaming=True)
    build_moe(moe_config("traditional", "bf16b", order_b), torch_dtype=torch.bfloat16, output_dir=str(out_b), streaming=True)
    build_moe(moe_config("traditional", "bf16ns", order_a), torch_dtype=torch.bfloat16, output_dir=str(out_ns), streaming=False)

    wa, wb, wns = read_weights(str(out_a)), read_weights(str(out_b)), read_weights(str(out_ns))
    key = "model.layers.0.self_attn.q_proj.weight"
    # Reference exact float32 accumulation of bfloat16 expert weights, cast once to bfloat16
    raw = [read_weights(p)[key].to(torch.bfloat16).float() for p in order_a]
    expected = (sum(raw) / len(raw)).to(torch.bfloat16)
    assert torch.equal(wa[key], expected)
    assert torch.equal(wa[key], wb[key])
    assert torch.equal(wa[key], wns[key])


@pytest.mark.parametrize("streaming", [True, False])
def test_extended_vocab_row_weighting(experts, tmp_path, streaming):
    """Shared vocab rows are averaged over both experts; extended rows keep the extended expert's values."""
    import shutil
    from transformers import AutoModelForCausalLM

    bigger = tmp_path / f"bigger_{streaming}"
    m = AutoModelForCausalLM.from_pretrained(experts["llama"][1])
    base_vocab = m.config.vocab_size
    m.resize_token_embeddings(base_vocab + 4)
    with torch.no_grad():
        m.model.embed_tokens.weight[base_vocab:].fill_(2.5)
    m.save_pretrained(bigger)
    for name in os.listdir(experts["llama"][1]):
        if name.startswith(("tokenizer", "special_tokens")):
            shutil.copy(os.path.join(experts["llama"][1], name), bigger)

    out = tmp_path / f"merged_ext_{streaming}"
    build_moe(
        moe_config("traditional", f"extvocab_{int(streaming)}", [experts["llama"][0], str(bigger)]),
        torch_dtype=torch.float32,
        output_dir=str(out),
        streaming=streaming,
    )
    merged = read_weights(str(out))["model.embed_tokens.weight"]
    w0 = read_weights(experts["llama"][0])["model.embed_tokens.weight"]
    w1 = read_weights(str(bigger))["model.embed_tokens.weight"]
    assert merged.shape[0] == base_vocab + 4
    assert torch.allclose(merged[:base_vocab], 0.5 * (w0 + w1[:base_vocab]), atol=1e-6)
    # Extended rows must NOT be diluted by 1/2
    assert torch.allclose(merged[base_vocab:], torch.full((4, merged.shape[1]), 2.5), atol=1e-6)


@pytest.mark.parametrize(
    "strategy,extra",
    [
        ("base", {"base_expert": 1}),
        ("slerp", {"slerp_t": 0.25}),
        ("ties", {"ties_density": 0.5, "merge_scale": 0.8}),
        ("task_arithmetic", {"merge_scale": 0.7}),
        ("average", {"expert_weights": [0.75, 0.25]}),
    ],
)
def test_shared_weights_strategies_streaming_matches_non_streaming(experts, tmp_path, strategy, extra):
    pair = experts["llama"][:2]
    cfg_extra = dict(extra)
    if strategy in ("ties", "task_arithmetic"):
        cfg_extra["base_model"] = experts["llama"][2]
    out_s = tmp_path / f"sw_{strategy}_s"
    out_ns = tmp_path / f"sw_{strategy}_ns"
    cfg = moe_config("traditional", f"sw_{strategy}", pair, shared_weights=strategy, **cfg_extra)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_s), streaming=True)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_ns), streaming=False)

    ws, wns = read_weights(str(out_s)), read_weights(str(out_ns))
    assert ws.keys() == wns.keys()
    for k in ws:
        assert torch.allclose(ws[k], wns[k], atol=1e-5), (strategy, k)
    saved_cfg = json.load(open(out_s / "config.json"))
    assert saved_cfg["shared_weights"] == strategy

    key = "model.layers.0.self_attn.q_proj.weight"
    w0 = read_weights(pair[0])[key]
    w1 = read_weights(pair[1])[key]
    if strategy == "base":
        assert torch.equal(ws[key], w1)
    elif strategy == "average":
        assert torch.allclose(ws[key], 0.75 * w0 + 0.25 * w1, atol=1e-6)


@pytest.mark.parametrize("router_init", ["uniform", "random", "cheap_embed", "hidden"])
def test_router_init_modes_emit_deterministic_gates(experts, tmp_path, router_init):
    pair = experts["llama"][:2]
    experts_list = [
        {"expert_name": "e0", "model_id": pair[0], "positive_prompts": ["the quick brown fox"], "negative_prompts": ["one two three"]},
        {"expert_name": "e1", "model_id": pair[1], "positive_prompts": ["one two three four"], "negative_prompts": ["the quick brown"]},
    ]
    cfg = {
        "moe_method": "traditional",
        "model_type": f"rinit_{router_init}",
        "num_experts_per_tok": 2,
        "experts": experts_list,
        "router_init": router_init,
        "router_seed": 123,
    }
    out_s = tmp_path / f"rinit_{router_init}_s"
    out_ns = tmp_path / f"rinit_{router_init}_ns"
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_s), streaming=True)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_ns), streaming=False)

    ws, wns = read_weights(str(out_s)), read_weights(str(out_ns))
    gate_keys = [k for k in ws if k.endswith(".gate.weight")]
    assert len(gate_keys) == 4
    for k in gate_keys:
        assert torch.allclose(ws[k], wns[k], atol=1e-5)
        assert torch.isfinite(ws[k]).all()
        if router_init == "uniform":
            assert torch.equal(ws[k], torch.zeros_like(ws[k]))

    model, info = load(str(out_s), output_loading_info=True)
    assert not info["missing_keys"] and not info["unexpected_keys"]
    assert model(input_ids=PROMPT).logits.isfinite().all()
    assert json.load(open(out_s / "config.json"))["router_init"] == router_init


@pytest.mark.parametrize("shared_spec", [0, "average"])
def test_traditional_shared_expert(experts, tmp_path, shared_spec):
    out_s = tmp_path / f"shared_{shared_spec}_s"
    out_ns = tmp_path / f"shared_{shared_spec}_ns"
    cfg = moe_config("traditional", f"tshared_{shared_spec}", experts["qwen3"], shared_expert=shared_spec)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_s), streaming=True)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_ns), streaming=False)

    ws, wns = read_weights(str(out_s)), read_weights(str(out_ns))
    assert ws.keys() == wns.keys()
    for k in ws:
        assert torch.allclose(ws[k], wns[k], atol=1e-6), k
    assert "model.layers.0.mlp.shared_expert.up_proj.weight" in ws
    assert torch.equal(ws["model.layers.0.mlp.shared_expert_gate.weight"], torch.zeros(1, 32))
    assert json.load(open(out_s / "config.json"))["has_shared_expert"] is True

    model = load(str(out_s)).train()
    model(input_ids=PROMPT, labels=PROMPT).loss.backward()
    gate_grad = model.model.layers[0].mlp.shared_expert_gate.weight.grad
    assert gate_grad is not None and gate_grad.abs().sum() > 0


def test_router_z_loss_coef_and_moe_loss_function(experts, tmp_path):
    from MixtureKit.training import moe_loss_function

    out = tmp_path / "zloss"
    cfg = moe_config("traditional", "zlossmoe", experts["qwen3"], alpha=0.0, router_z_loss_coef=0.05)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out))
    saved = json.load(open(out / "config.json"))
    assert saved["router_z_loss_coef"] == pytest.approx(0.05)

    model = load(str(out)).train()
    outputs = model(input_ids=PROMPT, labels=PROMPT)
    assert outputs.z_loss is not None and outputs.z_loss.item() > 0

    # Compare model(labels=...) loss with explicit moe_loss_function(model)
    loss_fn = moe_loss_function(model)
    explicit = loss_fn(model(input_ids=PROMPT), PROMPT)
    assert torch.allclose(outputs.loss, explicit, atol=1e-5)

    # Disabling z-loss via set_router_z_loss_coef(0.0) reduces the loss
    model.set_router_z_loss_coef(0.0)
    loss_no_z = model(input_ids=PROMPT, labels=PROMPT).loss
    assert outputs.loss.item() > loss_no_z.item()

    # Missing router_z_loss_coef on config defaults to 0.0 in moe_loss_function (no unintended z_loss)
    model.set_load_balancing_alpha(1.0)
    delattr(model.config, "router_z_loss_coef")
    out_with_labels = model(input_ids=PROMPT, labels=PROMPT)
    out_explicit = moe_loss_function(model)(model(input_ids=PROMPT), PROMPT)
    assert torch.allclose(out_with_labels.loss, out_explicit, atol=1e-5)


@pytest.mark.parametrize("method", ["btx", "traditional"])
def test_top1_routing_receives_lm_loss_gradients(experts, tmp_path, method):
    """Top-1 routing defaults norm_topk_prob=False (Switch Transformer) so LM loss trains routers."""
    out = tmp_path / f"top1_{method}"
    cfg = moe_config(method, f"top1_{method}", experts["qwen3"], num_experts_per_tok=1, alpha=0.0)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out))
    model = load(str(out)).train()
    routers = [p for n, p in model.named_parameters() if n.endswith(".gate.weight")]
    assert routers
    model(input_ids=PROMPT, labels=PROMPT).loss.backward()
    assert all(p.grad is not None and p.grad.abs().sum() > 0 for p in routers)


@pytest.mark.parametrize(
    "bad_kwargs,match",
    [
        ({"model_type": "../evil"}, "Invalid model_type"),
        ({"model_type": "bad-name"}, "Invalid model_type"),
        ({"model_type": "llama"}, "already a transformers model type"),
        ({"moe_method": "unknown"}, "Invalid moe_method"),
        ({"num_experts_per_tok": 5}, "num_experts_per_tok"),
        ({"shared_expert": 0}, "only supported when moe_method == 'traditional'"),
        ({"shared_weights": "slerp"}, "requires exactly 2 experts"),
        ({"expert_weights": [1.0, 1.0, 1.0], "experts_extra": {"weight": 1.0}}, "not both"),
    ],
)
def test_config_validation_rejects_invalid_inputs(experts, tmp_path, bad_kwargs, match):
    cfg = moe_config("btx", "validname", experts["llama"])
    experts_extra = bad_kwargs.pop("experts_extra", None)
    if experts_extra:
        cfg["experts"][0].update(experts_extra)
    cfg.update(bad_kwargs)
    with pytest.raises(ValueError, match=match):
        build_moe(cfg, torch_dtype=torch.float32, output_dir=str(tmp_path / "out"))


def test_is_routed_uses_exact_segment_matching(experts, tmp_path):
    """Non-projection containers like 'mlp' or partial substrings like 'gate' must not match in BTX."""
    for bad_layers in (["mlp"], ["gate"]):
        cfg = moe_config("btx", "badlayers", experts["llama"], router_layers=bad_layers)
        with pytest.raises(ValueError):
            build_moe(cfg, torch_dtype=torch.float32, output_dir=str(tmp_path / f"out_{bad_layers[0]}"))


def test_quantized_and_fp8_experts_are_rejected(experts, tmp_path):
    import shutil
    from safetensors.torch import save_file

    # 1) quantization_config in config.json
    q_dir = tmp_path / "quant_expert"
    shutil.copytree(experts["llama"][0], q_dir)
    q_cfg = json.load(open(q_dir / "config.json"))
    q_cfg["quantization_config"] = {"quant_method": "bitsandbytes", "load_in_4bit": True}
    json.dump(q_cfg, open(q_dir / "config.json", "w"))
    for streaming in (True, False):
        with pytest.raises(ValueError, match="quantized"):
            build_moe(
                moe_config("traditional", "quantmoe", [str(q_dir), experts["llama"][1]]),
                torch_dtype=torch.float32,
                output_dir=str(tmp_path / f"q_out_{streaming}"),
                streaming=streaming,
            )

    # 2) Raw FP8 tensor in safetensors is rejected by ExpertCheckpoint streaming
    if hasattr(torch, "float8_e4m3fn"):
        from transformers import AutoModelForCausalLM
        from MixtureKit._streaming import ExpertCheckpoint, NotStreamable

        fp8_dir = tmp_path / "fp8_expert"
        shutil.copytree(experts["llama"][0], fp8_dir)
        weights = read_weights(str(fp8_dir))
        first_key = next(iter(weights))
        weights[first_key] = weights[first_key].to(torch.float8_e4m3fn)
        save_file(weights, str(fp8_dir / "model.safetensors"), metadata={"format": "pt"})
        with pytest.raises(NotStreamable, match="FP8|quantiz|F8"):
            ExpertCheckpoint(str(fp8_dir), AutoModelForCausalLM, torch.float32)


@pytest.mark.parametrize("method", ["traditional", "btx"])
def test_aux_loss_free_load_balancing_train_eval_and_save_roundtrip(experts, tmp_path, method):
    """DeepSeek-V3 aux-loss-free balancing updates e_score_correction_bias in train, freezes in eval, and roundtrips."""
    out_s = tmp_path / f"auxfree_{method}_s"
    out_ns = tmp_path / f"auxfree_{method}_ns"
    cfg = moe_config(
        method,
        f"auxfree_{method}",
        experts["qwen3"],
        alpha=0.0,
        router_bias_update_speed=0.05,
    )
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_s), streaming=True)
    build_moe(cfg, torch_dtype=torch.float32, output_dir=str(out_ns), streaming=False)

    # Streaming and non-streaming emit identical zero fp32 e_score_correction_bias buffers
    ws, wns = read_weights(str(out_s)), read_weights(str(out_ns))
    assert ws.keys() == wns.keys()
    bias_keys = [k for k in ws if k.endswith(".e_score_correction_bias")]
    assert bias_keys
    for k in bias_keys:
        assert ws[k].dtype == torch.float32
        assert torch.equal(ws[k], torch.zeros(3, dtype=torch.float32))
        assert torch.equal(ws[k], wns[k])

    saved_cfg = json.load(open(out_s / "config.json"))
    assert saved_cfg["router_bias_update_speed"] == pytest.approx(0.05)
    assert saved_cfg["use_router_bias"] is True
    mk_cfg = json.load(open(out_s / "mixturekit_config.json"))
    assert mk_cfg["router_bias_update_speed"] == pytest.approx(0.05)

    model, info = load(str(out_s), output_loading_info=True)
    assert not info["unexpected_keys"]
    assert not [k for k in info["missing_keys"] if k.endswith(".e_score_correction_bias")]

    # Training forward pass updates e_score_correction_bias away from zero
    model.train()
    before = [m.e_score_correction_bias.clone() for m in model._routed_modules]
    model(input_ids=PROMPT, labels=PROMPT)
    after_train = [m.e_score_correction_bias.clone() for m in model._routed_modules]
    assert any(not torch.equal(a, b) for a, b in zip(before, after_train))
    assert all(b.dtype == torch.float32 and torch.isfinite(b).all() for b in after_train)

    # All-zero attention mask (0 active tokens) does not update biases or produce NaN
    zero_mask = torch.zeros_like(PROMPT)
    model(input_ids=PROMPT, attention_mask=zero_mask)
    for mod, ref in zip(model._routed_modules, after_train):
        assert torch.equal(mod.e_score_correction_bias, ref)

    # Eval forward pass leaves e_score_correction_bias frozen
    model.eval()
    with torch.no_grad():
        eval_logits = model(input_ids=PROMPT).logits
    for mod, ref in zip(model._routed_modules, after_train):
        assert torch.equal(mod.e_score_correction_bias, ref)

    # save_pretrained persists learned biases and reproduces eval logits identically
    saved_dir = tmp_path / f"auxfree_{method}_saved"
    model.save_pretrained(saved_dir)
    reloaded, r_info = load(str(saved_dir), output_loading_info=True)
    assert not r_info["missing_keys"] and not r_info["unexpected_keys"]
    for mod, ref in zip(reloaded._routed_modules, after_train):
        assert torch.equal(mod.e_score_correction_bias, ref)
    with torch.no_grad():
        assert torch.allclose(
            reloaded.eval()(input_ids=PROMPT).logits,
            eval_logits,
            atol=1e-5,
            rtol=1e-5,
        )

    # Setting speed=0.0 freezes updates in train mode while keeping learned biases on save/load
    reloaded.set_router_bias_update_speed(0.0)
    reloaded.train()
    reloaded(input_ids=PROMPT, labels=PROMPT)
    for mod, ref in zip(reloaded._routed_modules, after_train):
        assert torch.equal(mod.e_score_correction_bias, ref)
    frozen_dir = tmp_path / f"auxfree_{method}_frozen"
    reloaded.save_pretrained(frozen_dir)
    reloaded_frozen = load(str(frozen_dir)).eval()
    for mod, ref in zip(reloaded_frozen._routed_modules, after_train):
        assert torch.equal(mod.e_score_correction_bias, ref)


def test_aux_loss_free_default_disabled_dynamic_enable_and_checkpointing(experts, build, tmp_path):
    from MixtureKit.training import configure_router_balancing

    # Default (router_bias_update_speed == 0) emits no bias buffers and keeps forward intact
    default_path = build("traditional", experts["qwen3"], "qwen3traditional")
    default_weights = read_weights(default_path)
    assert not any(k.endswith(".e_score_correction_bias") for k in default_weights)
    model_default = load(default_path).eval()
    assert all(getattr(m, "e_score_correction_bias", None) is None for m in model_default._routed_modules)
    with torch.no_grad():
        assert torch.isfinite(model_default(input_ids=PROMPT).logits).all()

    # Dynamic enable via configure_router_balancing and checkpointing parity (no double update on recompute)
    biases = []
    for use_gc in (False, True):
        m = load(default_path)
        for name, param in m.named_parameters():
            param.requires_grad_(name.endswith(".gate.weight"))
        configure_router_balancing(m, alpha=0.0, router_z_loss_coef=0.01, router_bias_update_speed=0.02)
        if use_gc:
            m.gradient_checkpointing_enable({"use_reentrant": False})
            m.enable_input_require_grads()
        m.train()
        m(input_ids=PROMPT, labels=PROMPT).loss.backward()
        biases.append([mod.e_score_correction_bias.clone() for mod in m._routed_modules])
    assert any(b.abs().sum() > 0 for b in biases[0])
    for b_no_gc, b_gc in zip(biases[0], biases[1]):
        assert torch.equal(b_no_gc, b_gc)

    # Validation rejects negative, NaN, and bool speeds
    for bad in (-0.01, float("nan"), True):
        with pytest.raises(ValueError, match="router_bias_update_speed"):
            model_default.set_router_bias_update_speed(bad)
        with pytest.raises(ValueError, match="router_bias_update_speed"):
            build_moe(
                moe_config("traditional", "badbias", experts["llama"], router_bias_update_speed=bad),
                torch_dtype=torch.float32,
                output_dir=str(tmp_path / "bad_bias_out"),
            )
