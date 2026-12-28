"""GGEUR-style geometry-guided augmentation for BERT Adapter.

The paper generates class-conditional samples in a frozen encoder's final
embedding space and trains an MLP.  To keep the repository's BERT Adapter
trainable, this adaptation moves the geometry space to the frozen BERT word
embedding layer.  Generated token embeddings are still fed through the full
BERT encoder, so Adapter and classifier updates remain unchanged.

Only local class counts, means and covariance factors are uploaded.  The
server follows Ma et al. (CVPR 2025) Eq. (4) and keeps a truncated spectral
factor of the global class covariance for generation.
"""

from __future__ import annotations

import json
import logging
import math
from collections import defaultdict
from pathlib import Path

import torch

from privacy_defenses.global_geometry import digest


logger = logging.getLogger(__name__)

DEFAULTS = {
    "rank": 32,
    "views_per_record": 1,
    "eigenvalue_power": 0.5,
    "replacement_policy": "augment",
    "max_length": 128,
    "center_source": "source",
    "mixing_mode": "fixed",
    "center_mix": 0.0,
    "risk_tail_fraction": 1.0,
    "risk_score": "signed_loss_gap",
    "risk_scale": 1.0,
}


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        integer = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if integer <= 0 or str(value).strip() != str(integer):
        raise ValueError(f"{name} must be a positive integer.")
    return integer


def validate_ggeur_options(
    options: dict,
    *,
    model_type: str | None = None,
    architecture: str | None = None,
) -> None:
    if not isinstance(options, dict):
        raise ValueError("defense.ggeur must be a mapping.")
    if model_type is not None and str(model_type).lower() != "bert_adapter":
        raise ValueError("GGEUR currently supports BERT Adapter only.")
    if architecture is not None and str(architecture).lower() != "bert":
        raise ValueError("GGEUR currently supports the BERT architecture only.")
    _positive_int(options.get("rank", DEFAULTS["rank"]), "ggeur.rank")
    _positive_int(
        options.get("views_per_record", DEFAULTS["views_per_record"]),
        "ggeur.views_per_record",
    )
    _positive_int(options.get("max_length", DEFAULTS["max_length"]), "ggeur.max_length")
    power = float(options.get("eigenvalue_power", DEFAULTS["eigenvalue_power"]))
    if not math.isfinite(power) or power <= 0:
        raise ValueError("ggeur.eigenvalue_power must be finite and positive.")
    policy = str(
        options.get("replacement_policy", DEFAULTS["replacement_policy"])
    ).lower()
    if policy not in {"augment", "replace"}:
        raise ValueError("ggeur.replacement_policy must be augment or replace.")
    center_source = str(
        options.get("center_source", DEFAULTS["center_source"])
    ).lower()
    if center_source not in {"source", "global_class"}:
        raise ValueError("ggeur.center_source must be source or global_class.")
    mixing_mode = str(
        options.get("mixing_mode", DEFAULTS["mixing_mode"])
    ).lower()
    if mixing_mode not in {"fixed", "risk"}:
        raise ValueError("ggeur.mixing_mode must be fixed or risk.")
    center_mix = float(options.get("center_mix", DEFAULTS["center_mix"]))
    if not math.isfinite(center_mix) or not 0 <= center_mix <= 1:
        raise ValueError("ggeur.center_mix must be in [0, 1].")
    risk_tail = float(
        options.get("risk_tail_fraction", DEFAULTS["risk_tail_fraction"])
    )
    if not math.isfinite(risk_tail) or not 0 < risk_tail <= 1:
        raise ValueError("ggeur.risk_tail_fraction must be in (0, 1].")
    risk_score = str(
        options.get("risk_score", DEFAULTS["risk_score"])
    ).lower()
    if risk_score not in {"signed_loss_gap", "absolute_loss_gap"}:
        raise ValueError(
            "ggeur.risk_score must be signed_loss_gap or absolute_loss_gap."
        )
    risk_scale = float(options.get("risk_scale", DEFAULTS["risk_scale"]))
    if not math.isfinite(risk_scale) or not 0 <= risk_scale <= 1:
        raise ValueError("ggeur.risk_scale must be in [0, 1].")


def validate_ggeur_adapter(
    defense: dict,
    *,
    model_type: str | None = None,
    architecture: str | None = None,
) -> None:
    if str(defense.get("name", "none")).lower() not in {"ggeur", "ggeur_cofed"}:
        return
    validate_ggeur_options(
        defense.get("ggeur", {}), model_type=model_type, architecture=architecture
    )


def content_token_mask(attention_mask: torch.Tensor) -> torch.Tensor:
    """Exclude BERT [CLS], the final active [SEP], and padding positions."""
    mask = attention_mask.bool().clone()
    if mask.shape[1] == 0:
        return mask
    mask[:, 0] = False
    lengths = attention_mask.long().sum(dim=1).clamp_min(1)
    last = (lengths - 1).clamp_min(0)
    rows = torch.arange(mask.shape[0], device=mask.device)
    mask[rows, last] = False
    return mask


def local_class_moments(codes: torch.Tensor, labels: torch.Tensor) -> dict:
    """Return per-class n, mean and spectral covariance factor (divisor n)."""
    if codes.ndim != 2 or labels.ndim != 1 or codes.shape[0] != labels.shape[0]:
        raise ValueError("codes must be [n, D] and labels [n].")
    if codes.shape[0] == 0:
        raise ValueError("GGEUR requires at least one local sample.")
    codes = codes.detach().cpu().to(torch.float64)
    labels = labels.detach().cpu().long()
    classes: dict[int, dict] = {}
    for class_id in sorted(int(value) for value in labels.unique().tolist()):
        rows = codes[labels == class_id]
        count = int(rows.shape[0])
        if count == 0:
            continue
        mean = rows.mean(dim=0)
        centered = rows - mean
        factor = (centered.T / math.sqrt(count)).to(torch.float32)
        classes[class_id] = {
            "count": count,
            "mean": mean,
            "covariance_factor": factor,
        }
    return classes


def aggregate_class_geometry(
    client_stats: dict,
    class_id: int,
    rank: int,
    device: torch.device,
) -> dict:
    """Aggregate local moments with Eq. (4), preserving the mean-difference term."""
    groups = [
        (int(client_id), stats["classes"][class_id])
        for client_id, stats in sorted(client_stats.items())
        if class_id in stats["classes"]
    ]
    if not groups:
        raise ValueError(f"No client contributes class {class_id}.")
    total = sum(int(group["count"]) for _, group in groups)
    if total <= 0:
        raise ValueError("Global class count must be positive.")
    dimension = int(groups[0][1]["covariance_factor"].shape[0])
    global_mean = (
        torch.stack(
            [
                int(group["count"]) * group["mean"].to(torch.float64)
                for _, group in groups
            ]
        ).sum(dim=0)
        / float(total)
    )
    columns = sum(int(group["count"]) + 1 for _, group in groups)
    # B satisfies B B^T = Eq. (4).  The +1 columns are the between-client
    # mean-difference terms; local covariance factors are count-weighted.
    B = torch.zeros((dimension, columns), dtype=torch.float32)
    column = 0
    for _, group in groups:
        count = int(group["count"])
        factor = group["covariance_factor"].to(torch.float32)
        if factor.ndim != 2 or factor.shape != (dimension, count):
            raise ValueError("Invalid local covariance factor shape.")
        scale = math.sqrt(count / total)
        B[:, column : column + count] = factor * scale
        B[:, column + count] = (
            (group["mean"].to(torch.float64) - global_mean) * scale
        ).to(torch.float32)
        column += count + 1
    B_device = B.to(device=device, dtype=torch.float64)
    del B
    G = B_device.T @ B_device
    trace = float(G.trace().item())
    if not math.isfinite(trace) or trace <= 0:
        raise ValueError("Global class covariance has non-positive trace.")
    eigenvalues, eigenvectors = torch.linalg.eigh(G)
    order = torch.argsort(eigenvalues, descending=True)
    ordered = eigenvalues[order]
    numerical_rank = int(
        (ordered > max(float(ordered[0]) * 1e-10, 1e-18)).sum().item()
    )
    used = min(int(rank), columns)
    gamma = ordered[:used]
    V = eigenvectors[:, order[:used]]
    keep = gamma > max(float(gamma[0]) * 1e-12, 1e-18)
    gamma = gamma[keep]
    V = V[:, keep]
    if gamma.numel() == 0:
        raise ValueError("Global class covariance has no positive directions.")
    U = B_device @ V
    U = U / torch.sqrt(gamma).unsqueeze(0)
    result = {
        "count": int(total),
        "mean": global_mean.cpu(),
        "eigenvalues": gamma.cpu(),
        "eigenvectors": U.to(torch.float32).cpu(),
        "used_rank": int(gamma.numel()),
        "numerical_rank": numerical_rank,
        "covariance_columns": int(columns),
        "variance_retained": float(gamma.sum().item() / trace),
        "trace": trace,
        "client_counts": {
            int(client_id): int(group["count"]) for client_id, group in groups
        },
        "aggregation": (
            "count_weighted_within_client_covariance_plus_"
            "between_client_mean_covariance"
        ),
    }
    del B_device, G, eigenvalues, eigenvectors, ordered, U
    return result


class GGEURAdapter:
    """BERT Adapter implementation of the GGEUR token-embedding migration."""

    def __init__(self, config: dict, seed: int):
        self.config = dict(config or {})
        raw_options = self.config.get("ggeur", {})
        if raw_options is None:
            raw_options = {}
        if not isinstance(raw_options, dict):
            raise ValueError("defense.ggeur must be a mapping.")
        self.options = {**DEFAULTS, **raw_options}
        validate_ggeur_options(self.options)
        self.seed = int(seed)
        self.rank = int(self.options["rank"])
        self.views_per_record = int(self.options["views_per_record"])
        self.eigenvalue_power = float(self.options["eigenvalue_power"])
        self.replacement_policy = str(
            self.options["replacement_policy"]
        ).lower()
        self.max_length = int(self.options["max_length"])
        self.center_source = str(self.options["center_source"]).lower()
        self.mixing_mode = str(self.options["mixing_mode"]).lower()
        self.center_mix = float(self.options["center_mix"])
        self.risk_tail_fraction = float(self.options["risk_tail_fraction"])
        self.risk_score = str(self.options["risk_score"]).lower()
        self.risk_scale = float(self.options["risk_scale"])
        self.requires_risk = (
            self.center_source == "global_class" and self.mixing_mode == "risk"
        )
        self.directory: Path | None = None
        self.global_geometry: dict | None = None
        self.cls_mode = False
        self.max_sequence_length: int | None = None
        self.hidden_size: int | None = None
        self.dimension: int | None = None
        self.device: torch.device | None = None
        self.generators: dict[int, torch.Generator] = {}
        self._factor_cache: dict[tuple[int, str], torch.Tensor] = {}
        self.batch_count = 0
        self.client_batches: dict[int, int] = defaultdict(int)
        self.generated_views = 0
        self._loss_totals: dict[str, float] = defaultdict(float)
        self._loss_counts: dict[str, int] = defaultdict(int)
        self.timings = None
        self._initialized = False

    def ranking_scores(self, scores: torch.Tensor) -> torch.Tensor:
        return scores.abs() if self.risk_score == "absolute_loss_gap" else scores

    def _mixing_for_batch(
        self,
        labels: torch.Tensor,
        risk: torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        batch = int(labels.numel())
        if self.center_source == "source":
            return torch.zeros(batch, device=device, dtype=torch.float32)
        if self.mixing_mode == "fixed":
            return torch.full(
                (batch,), self.center_mix, device=device, dtype=torch.float32
            )
        if risk is None:
            return torch.zeros(batch, device=device, dtype=torch.float32)
        if risk.numel() != batch:
            raise ValueError("GGEUR mixing weights do not match the input batch.")
        return (
            risk.detach().to(device=device, dtype=torch.float32)
            * self.risk_scale
        ).clamp(0.0, 1.0)

    def initialize(self, users, shared_model, directory) -> None:
        if self._initialized:
            raise RuntimeError("GGEUR geometry is initialized exactly once.")
        validate_ggeur_options(
            self.options,
            model_type=getattr(shared_model, "model_type", None),
            architecture=getattr(shared_model, "architecture", None),
        )
        for method in ("encode_word_embeddings", "forward_word_embeddings"):
            if not hasattr(shared_model, method):
                raise ValueError(
                    f"GGEUR requires model method {method}."
                )
        self.directory = Path(directory) / "ggeur"
        self.directory.mkdir(exist_ok=False)
        self.device = shared_model.device
        hidden_size = int(
            getattr(shared_model, "hidden_size", 0)
            or getattr(shared_model.backbone.config, "hidden_size", 0)
        )
        if hidden_size <= 0:
            raise ValueError("Could not determine the Transformer hidden size.")
        self.hidden_size = hidden_size
        ordered_users = sorted(users, key=lambda user: int(user.id))
        if len({int(user.id) for user in ordered_users}) != len(ordered_users):
            raise ValueError("GGEUR requires unique client IDs.")

        max_observed = 1
        for user in ordered_users:
            for images, _labels, _indices in user.iter_www_statistics_batches():
                lengths = images[:, 1].long().sum(dim=1)
                if lengths.numel():
                    max_observed = max(max_observed, int(lengths.max().item()))
        if max_observed > self.max_length:
            raise ValueError(
                f"ggeur.max_length={self.max_length} is smaller than the "
                f"observed sequence length {max_observed}."
            )
        if max_observed < 3:
            raise ValueError("GGEUR requires at least one content token per sequence.")
        self.cls_mode = bool(getattr(shared_model, "cls_depth", 0))
        self.max_sequence_length = 1 if self.cls_mode else max_observed
        dimension = self.max_sequence_length * hidden_size
        self.dimension = dimension

        client_stats: dict[int, dict] = {}
        manifest: list[dict] = []
        for user in ordered_users:
            client_id = int(user.id)
            sample_count = int(user.train_samples)
            codes = torch.empty((sample_count, dimension), dtype=torch.float32)
            labels_by_index = torch.full(
                (sample_count,), -1, dtype=torch.long
            )
            seen = torch.zeros(sample_count, dtype=torch.bool)
            for images, labels, indices in user.iter_www_statistics_batches():
                with torch.no_grad():
                    word_embeddings, attention_mask = (
                        shared_model.encode_word_embeddings(
                            images, max_length=self.max_sequence_length
                        )
                    )
                    content = attention_mask.bool() if self.cls_mode else content_token_mask(attention_mask)
                    flat = (
                        word_embeddings * content.unsqueeze(-1)
                    ).reshape(images.shape[0], dimension)
                local_indices = indices.detach().cpu().long()
                if local_indices.min().item() < 0 or local_indices.max().item() >= sample_count:
                    raise ValueError("Statistics batch contains an invalid local index.")
                if bool(seen[local_indices].any()):
                    raise ValueError("Statistics batches overlap for one client.")
                codes[local_indices] = flat.detach().cpu().to(torch.float32)
                labels_by_index[local_indices] = labels.detach().cpu().long()
                seen[local_indices] = True
            if not bool(seen.all()):
                raise ValueError(
                    f"Statistics batches did not cover client {client_id} completely."
                )
            classes = local_class_moments(codes, labels_by_index)
            stats = {
                "schema_version": 1,
                "implementation": "ggeur_cls_adapter_v1" if self.cls_mode else "ggeur_bert_adapter_v1",
                "representation": "bert_cls_before_final_adapter" if self.cls_mode else "bert_word_embeddings_content_tokens",
                "max_sequence_length": self.max_sequence_length,
                "hidden_size": hidden_size,
                "dimension": dimension,
                "class_ids": sorted(classes),
                "classes": classes,
            }
            path = self.directory / f"client_{client_id}_stats.pt"
            torch.save(stats, path)
            client_stats[client_id] = stats
            manifest.append(
                {
                    "client_id": client_id,
                    "stats_file": path.name,
                    "sha256": digest(path),
                    "classes": sorted(classes),
                    "class_counts": {
                        str(class_id): int(group["count"])
                        for class_id, group in classes.items()
                    },
                }
            )
            del codes, labels_by_index, seen
            logger.info(
                "GGEUR local moments | client=%d | samples=%d | classes=%s",
                client_id,
                sample_count,
                sorted(classes),
            )

        class_ids = sorted(
            {int(class_id) for stats in client_stats.values() for class_id in stats["classes"]}
        )
        global_classes: dict[int, dict] = {}
        for class_id in class_ids:
            global_classes[class_id] = aggregate_class_geometry(
                client_stats, class_id, self.rank, self.device
            )
            logger.info(
                "GGEUR global geometry | class=%d | count=%d | rank=%d | "
                "variance_retained=%.4f",
                class_id,
                global_classes[class_id]["count"],
                global_classes[class_id]["used_rank"],
                global_classes[class_id]["variance_retained"],
            )
        global_state = {
            "schema_version": 1,
            "implementation": "ggeur_cls_adapter_v1" if self.cls_mode else "ggeur_bert_adapter_v1",
            "representation": "bert_cls_before_final_adapter" if self.cls_mode else "bert_word_embeddings_content_tokens",
            "max_sequence_length": self.max_sequence_length,
            "hidden_size": hidden_size,
            "dimension": dimension,
            "rank": self.rank,
            "eigenvalue_power": self.eigenvalue_power,
            "classes": global_classes,
            "aggregation": (
                "count_weighted_within_client_covariance_plus_"
                "between_client_mean_covariance"
            ),
            "statistics_protected_by_dp": False,
            "local_statistics_retained": True,
            "statistics_source": "original_training_partition_only",
            "computed_before_training_round": 1,
            "refresh": "never",
        }
        global_path = self.directory / "global_geometry.pt"
        torch.save(global_state, global_path)
        global_sha = digest(global_path)
        self.global_geometry = global_state
        for client_id in sorted(client_stats):
            receipt = {
                "client": client_id,
                "artifact": global_path.name,
                "sha256": global_sha,
                "available_classes": sorted(global_classes),
                "rank": self.rank,
                "received_before_training_round": 1,
            }
            with (self.directory / f"client_{client_id}_receipt.json").open(
                "x", encoding="utf-8"
            ) as handle:
                json.dump(receipt, handle, indent=2)
        manifest_document = {
            "schema_version": 1,
            "implementation": "ggeur_cls_adapter_v1" if self.cls_mode else "ggeur_bert_adapter_v1",
            "global_geometry": {
                "file": global_path.name,
                "sha256": global_sha,
                "rank": self.rank,
                "eigenvalue_power": self.eigenvalue_power,
                "classes": sorted(global_classes),
            },
            "clients": manifest,
        }
        with (self.directory / "statistics_manifest.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(manifest_document, handle, indent=2)
        self.generators = {
            client_id: torch.Generator().manual_seed(
                self.seed + 1000003 * client_id + 9173
            )
            for client_id in sorted(client_stats)
        }
        del client_stats
        self._initialized = True
        self.write_summary("initialized")

    def _generation_factor(self, class_id: int, device: torch.device) -> torch.Tensor:
        if self.global_geometry is None:
            raise RuntimeError("GGEUR geometry has not been initialized.")
        key = (int(class_id), str(device))
        cached = self._factor_cache.get(key)
        if cached is not None:
            return cached
        group = self.global_geometry["classes"].get(int(class_id))
        if group is None:
            raise ValueError(f"GGEUR has no geometry for class {class_id}.")
        eigenvalues = group["eigenvalues"].to(
            device=device, dtype=torch.float32
        ).clamp_min(0.0)
        eigenvectors = group["eigenvectors"].to(
            device=device, dtype=torch.float32
        )
        scale = eigenvalues ** self.eigenvalue_power
        # [rank, D]; multiplying by [n, rank] avoids transposing per sample.
        factor = (eigenvectors * scale.unsqueeze(0)).T.contiguous()
        self._factor_cache[key] = factor
        return factor

    def generate_view(
        self,
        model,
        images: torch.Tensor,
        labels: torch.Tensor,
        client_id: int,
        risk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._initialized or self.global_geometry is None:
            raise RuntimeError("GGEUR geometry has not been initialized.")
        client_id = int(client_id)
        generator = self.generators.get(client_id)
        if generator is None:
            raise ValueError(f"Unknown GGEUR client {client_id}.")
        length = int(self.max_sequence_length)
        hidden = int(self.hidden_size)
        word_embeddings, attention_mask = model.encode_word_embeddings(
            images, max_length=length
        )
        if word_embeddings.shape[0] != labels.numel():
            raise ValueError("GGEUR labels do not match the input batch.")
        content = attention_mask.bool() if self.cls_mode else content_token_mask(attention_mask)
        noise = torch.zeros_like(word_embeddings)
        labels_cpu = labels.detach().cpu().long()
        for class_id in sorted(
            int(value) for value in labels_cpu.unique().tolist()
        ):
            index = torch.nonzero(
                labels_cpu == class_id, as_tuple=False
            ).flatten()
            factor = self._generation_factor(class_id, word_embeddings.device)
            epsilon = torch.randn(
                (index.numel(), factor.shape[0]),
                generator=generator,
                device="cpu",
                dtype=torch.float32,
            ).to(device=word_embeddings.device)
            sample_noise = (epsilon @ factor).reshape(
                index.numel(), length, hidden
            )
            noise[index.to(word_embeddings.device)] = sample_noise
        mixing = self._mixing_for_batch(labels, risk, word_embeddings.device)
        if self.center_source == "global_class" and bool((mixing > 0).any()):
            batch = int(word_embeddings.shape[0])
            dimension = length * hidden
            base_flat = word_embeddings.reshape(batch, dimension)
            content_flat = (
                content.unsqueeze(-1)
                .expand(batch, length, hidden)
                .reshape(batch, dimension)
            )
            mixed_flat = base_flat.clone()
            for class_id in sorted(
                int(value) for value in labels_cpu.unique().tolist()
            ):
                group = self.global_geometry["classes"].get(class_id)
                if group is None:
                    raise ValueError(f"GGEUR has no geometry for class {class_id}.")
                mean = group["mean"].to(
                    device=word_embeddings.device, dtype=torch.float32
                )
                if mean.numel() != dimension:
                    raise ValueError("GGEUR global mean dimension mismatch.")
                index = torch.nonzero(
                    labels_cpu == class_id, as_tuple=False
                ).flatten()
                ratio = mixing[index.to(mixing.device)].unsqueeze(1)
                device_index = index.to(word_embeddings.device)
                candidate = (
                    (1.0 - ratio) * base_flat[device_index]
                    + ratio * mean.unsqueeze(0)
                )
                mixed_flat[device_index] = torch.where(
                    content_flat[device_index],
                    candidate,
                    mixed_flat[device_index],
                )
            base_embeddings = mixed_flat.reshape(batch, length, hidden)
        else:
            base_embeddings = word_embeddings
        generated = base_embeddings.clone()
        generated[content] = generated[content] + noise[content]
        if not torch.isfinite(generated).all():
            raise ValueError("GGEUR generated non-finite word embeddings.")
        return generated, attention_mask

    def record_optimized_batch(
        self,
        client_id: int,
        original_loss: float | None,
        generated_losses: list[float],
    ) -> None:
        self.batch_count += 1
        self.client_batches[int(client_id)] += 1
        if original_loss is not None:
            self._loss_totals["original_ce_loss"] += float(original_loss)
            self._loss_counts["original_ce_loss"] += 1
        for loss in generated_losses:
            self._loss_totals["generated_ce_loss"] += float(loss)
            self._loss_counts["generated_ce_loss"] += 1
        self.generated_views += len(generated_losses)

    def _geometry_summary(self) -> dict:
        if self.global_geometry is None:
            return {}
        return {
            str(class_id): {
                "count": int(group["count"]),
                "used_rank": int(group["used_rank"]),
                "numerical_rank": int(group["numerical_rank"]),
                "covariance_columns": int(group["covariance_columns"]),
                "variance_retained": float(group["variance_retained"]),
                "trace": float(group["trace"]),
            }
            for class_id, group in sorted(self.global_geometry["classes"].items())
        }

    def summary(self) -> dict:
        averages = {
            key: self._loss_totals[key] / max(1, self._loss_counts[key])
            for key in sorted(self._loss_totals)
        }
        return {
            "implementation": "ggeur_cls_adapter_v1" if self.cls_mode else "ggeur_bert_adapter_v1",
            "options": {
                "rank": self.rank,
                "views_per_record": self.views_per_record,
                "eigenvalue_power": self.eigenvalue_power,
                "replacement_policy": self.replacement_policy,
                "max_length": self.max_length,
                "center_source": self.center_source,
                "mixing_mode": self.mixing_mode,
                "center_mix": self.center_mix,
                "risk_tail_fraction": self.risk_tail_fraction,
                "risk_score": self.risk_score,
                "risk_scale": self.risk_scale,
            },
            "representation": "bert_cls_before_final_adapter" if self.cls_mode else "bert_word_embeddings_content_tokens",
            "max_sequence_length": self.max_sequence_length,
            "hidden_size": self.hidden_size,
            "dimension": self.dimension,
            "global_geometry": self._geometry_summary(),
            "shared_geometry": True,
            "statistics_protected_by_dp": False,
            "local_statistics_retained": True,
            "batch_count": int(self.batch_count),
            "generated_views": int(self.generated_views),
            "losses": averages,
        }

    def write_summary(self, status: str) -> None:
        if self.directory is None:
            return
        document = self.summary()
        document["status"] = str(status)
        with (self.directory / "summary.json").open(
            "w", encoding="utf-8"
        ) as handle:
            json.dump(document, handle, indent=2, allow_nan=False)

    def close(self, status: str) -> None:
        self.write_summary(status)
