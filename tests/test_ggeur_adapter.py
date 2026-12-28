import json

import pytest
import torch
from users.user import UserBase

from privacy_defenses.ggeur_adapter import (
    GGEURAdapter,
    aggregate_class_geometry,
    content_token_mask,
    local_class_moments,
    validate_ggeur_adapter,
)
from trainmodel.transformer_adapter import TransformerAdapterClassifier


def _tiny_adapter(monkeypatch, depth=0):
    from transformers import BertConfig, BertModel

    backbone = BertModel(
        BertConfig(
            vocab_size=32,
            hidden_size=8,
            num_hidden_layers=depth or 1,
            num_attention_heads=2,
            intermediate_size=16,
            hidden_dropout_prob=0.0,
            attention_probs_dropout_prob=0.0,
        )
    )
    monkeypatch.setattr(
        "trainmodel.transformer_adapter.AutoModel.from_pretrained",
        lambda *args, **kwargs: backbone,
    )
    return TransformerAdapterClassifier(
        "unused",
        architecture="bert", cls_depth=depth,
        num_classes=3,
        reduction=2,
        classifier_dropout=0.0,
    )


def test_local_moments_and_global_aggregation_match_direct_covariance():
    torch.manual_seed(0)
    total, dimension, clients = 24, 6, 3
    codes = torch.randn(total, dimension, dtype=torch.float64)
    labels = torch.arange(total) % 2
    per_client = total // clients
    client_stats = {}
    for client_id in range(clients):
        start = client_id * per_client
        stop = start + per_client
        client_stats[client_id] = {
            "classes": local_class_moments(
                codes[start:stop], labels[start:stop]
            )
        }
    for class_id in (0, 1):
        result = aggregate_class_geometry(
            client_stats, class_id, rank=dimension, device=torch.device("cpu")
        )
        rows = codes[labels == class_id]
        centered = rows - rows.mean(dim=0)
        direct = centered.T @ centered / rows.shape[0]
        eigenvectors = result["eigenvectors"].to(torch.float64)
        eigenvalues = result["eigenvalues"].to(torch.float64)
        reconstructed = eigenvectors @ torch.diag(eigenvalues) @ eigenvectors.T
        assert int(result["count"]) == int(rows.shape[0])
        assert torch.allclose(reconstructed, direct, atol=2e-4, rtol=2e-4)
        assert 0.0 < float(result["variance_retained"]) <= 1.0 + 1e-6


def test_word_embedding_forward_matches_original_bert_forward(monkeypatch):
    model = _tiny_adapter(monkeypatch).eval()
    tokens = torch.randint(1, 32, (4, 7))
    attention = torch.ones_like(tokens)
    attention[1, 5:] = 0
    attention[3, 4:] = 0
    packed = torch.stack((tokens, attention), dim=1)
    content = content_token_mask(attention)
    assert not bool(content[0, 0])
    assert not bool(content[0, 6])
    assert bool(content[0, 1:6].all())
    with torch.no_grad():
        expected = model(packed)
        embeddings, mask = model.encode_word_embeddings(packed, max_length=9)
        actual = model.forward_word_embeddings(embeddings, mask)
    assert torch.allclose(actual, expected, atol=1e-5, rtol=1e-5)


def test_ggeur_adapter_initializes_generates_and_keeps_uploads_statistical(
    monkeypatch, tmp_path
):
    torch.manual_seed(1)
    model = _tiny_adapter(monkeypatch)
    samples, sequence = 12, 6
    tokens = torch.randint(1, 32, (samples, sequence))
    attention = torch.ones_like(tokens)
    attention[::2, 4:] = 0
    packed = torch.stack((tokens, attention), dim=1)
    labels = torch.arange(samples) % 2
    dataset = torch.utils.data.TensorDataset(packed, labels)

    class _Defense:
        name = "ggeur"

    users = [
        UserBase(
            device=torch.device("cpu"),
            id=client_id,
            dataset_name="cola",
            train_data=dataset,
            test_data=dataset,
            model=model,
            batch_size=2,
            learning_rate=0.01,
            local_epochs=1,
            eval_batch_size=4,
            defense_controller=_Defense(),
            federated_method="fedsgd",
            method_config={"seed": 42},
        )
        for client_id in (0, 1)
    ]
    adapter = GGEURAdapter(
        {
            "name": "ggeur",
            "ggeur": {
                "rank": 2,
                "views_per_record": 1,
                "eigenvalue_power": 0.5,
                "replacement_policy": "augment",
                "max_length": 8,
            },
        },
        seed=42,
    )
    adapter.initialize(users, model, tmp_path)
    assert adapter.max_sequence_length == sequence
    assert adapter.dimension == sequence * model.hidden_size
    global_path = tmp_path / "ggeur" / "global_geometry.pt"
    assert global_path.exists()
    assert (tmp_path / "ggeur" / "statistics_manifest.json").exists()
    stats = torch.load(
        tmp_path / "ggeur" / "client_0_stats.pt", weights_only=True
    )
    for group in stats["classes"].values():
        assert set(group) == {"count", "mean", "covariance_factor"}
    receipt = json.loads(
        (tmp_path / "ggeur" / "client_0_receipt.json").read_text()
    )
    assert receipt["rank"] == 2
    assert receipt["available_classes"] == [0, 1]

    batch = next(iter(users[0].www_trainloader))
    images, batch_labels = batch[0], batch[1]
    generated, generated_mask = adapter.generate_view(
        users[0].model, images, batch_labels, users[0].id
    )
    assert torch.isfinite(generated).all()
    assert torch.equal(generated_mask, images[:, 1])
    logits = users[0].model.forward_word_embeddings(
        generated, generated_mask
    )
    assert logits.shape == (images.shape[0], 3)
    assert torch.isfinite(logits).all()

    adapter.center_source = "global_class"
    adapter.mixing_mode = "fixed"
    adapter.center_mix = 1.0
    adapter._generation_factor = (
        lambda class_id, device: torch.zeros(
            (adapter.rank, adapter.dimension),
            device=device,
            dtype=torch.float32,
        )
    )
    centered, centered_mask = adapter.generate_view(
        users[0].model,
        images,
        torch.zeros(images.shape[0], dtype=torch.long),
        users[0].id,
    )
    base_embeddings, base_mask = users[0].model.encode_word_embeddings(
        images, max_length=adapter.max_sequence_length
    )
    content = content_token_mask(base_mask)
    mean = adapter.global_geometry["classes"][0]["mean"].to(
        device=base_embeddings.device, dtype=base_embeddings.dtype
    ).reshape(adapter.max_sequence_length, adapter.hidden_size)
    expected = base_embeddings.clone()
    expected[content] = mean.unsqueeze(0).expand_as(base_embeddings)[content]
    assert torch.allclose(centered, expected, atol=1e-6, rtol=1e-5)


def test_ggeur_new_options_validate_and_accept_cofed_name():
    base = {"rank": 4, "center_source": "global_class", "mixing_mode": "risk"}
    validate_ggeur_adapter(
        {"name": "ggeur", "ggeur": base},
        model_type="bert_adapter",
        architecture="bert",
    )
    validate_ggeur_adapter(
        {"name": "ggeur_cofed", "ggeur": base},
        model_type="bert_adapter",
        architecture="bert",
    )
    adapter = GGEURAdapter(
        {"name": "ggeur", "ggeur": base}, seed=42
    )
    risk = torch.tensor([0.2, 0.8])
    mixing = adapter._mixing_for_batch(
        torch.zeros(2, dtype=torch.long), risk, torch.device("cpu")
    )
    assert torch.allclose(mixing, risk)
    assert adapter.requires_risk
    scaled = GGEURAdapter(
        {
            "name": "ggeur",
            "ggeur": {**base, "risk_scale": 0.25},
        },
        seed=42,
    )
    assert torch.allclose(
        scaled._mixing_for_batch(
            torch.zeros(2, dtype=torch.long), risk, torch.device("cpu")
        ),
        risk * 0.25,
    )
    with pytest.raises(ValueError):
        validate_ggeur_adapter(
            {"name": "ggeur", "ggeur": {"center_source": "bad"}},
            model_type="bert_adapter",
            architecture="bert",
        )


@pytest.mark.parametrize("depth", [1, 12])
def test_cls_generated_gradient_and_audit_input(monkeypatch, depth):
    torch.manual_seed(42)
    model = _tiny_adapter(monkeypatch, depth).train()
    batch = torch.tensor([[[1, 2, 3], [1, 1, 1]]])
    x, mask = model.encode_word_embeddings(batch)
    assert x.shape == (1, 1, 8)
    reps, count = model.get_projres_representations(batch, "final_adapter.down.weight")
    torch.testing.assert_close(reps, x[:, 0])
    assert count == 1
    torch.testing.assert_close(model.forward_word_embeddings(x, mask), model(batch))
    model.forward_word_embeddings(x + 0.01, mask).sum().backward()
    grads = [p.grad for n, p in model.named_parameters() if n.endswith("adapter.up.weight")]
    assert len(grads) == depth
    assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in grads)
