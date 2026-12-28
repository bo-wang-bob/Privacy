from __future__ import annotations

import csv
import logging
import os
import random
import json
import math
import statistics

import torch
from torch.utils.data import DataLoader

from aggregator.base_aggregator import BaseAggregator
from aggregator.fedavg_aggregator import normalize_client_weights
from context.context import Context
from privacy_attacks.auditor import MembershipAuditor
from privacy_attacks.projres_integrated import run_integrated_projres
from privacy_defenses import (
    FEDMIA_BASELINE_DEFENSES,
    DefenseController,
    attach_hamp_output_transform,
)
from privacy_defenses.cofedmid import reserve_validation, validate_cofedmid
from users.user import UserBase
from utils.privacy_accounting import planned_private_probe_steps
from utils.result_formatting import format_run_summary
from utils.federated_protocol import resolve_membership_protocol, update_membership_attacks, validate_local_optimizer
from utils.performance import timed_torch_save, StageTimings, measure_stage, timed_stage, validate_performance_config

logger = logging.getLogger(__name__)


def _is_evaluation_round(
    round_index: int, total_rounds: int, eval_interval: int
) -> bool:
    """Schedule evaluation by completed, one-based communication rounds."""
    completed_round = round_index + 1
    return completed_round % eval_interval == 0 or completed_round == total_rounds


def _resolve_projres_evaluation_rounds(
    config: dict, total_rounds: int
) -> tuple[int, ...]:
    """Resolve backward-compatible single-round or periodic ProjRes schedules."""
    if total_rounds <= 0:
        raise ValueError("num_global_iters must be positive.")
    configured_interval = config.get("evaluation_interval")
    has_explicit_round = "evaluation_round" in config
    if configured_interval is not None:
        if has_explicit_round:
            raise ValueError(
                "Configure only one of projres.evaluation_interval and "
                "projres.evaluation_round."
            )
        if isinstance(configured_interval, bool):
            raise ValueError(
                "projres.evaluation_interval must be a positive integer."
            )
        try:
            interval = int(configured_interval)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "projres.evaluation_interval must be a positive integer."
            ) from error
        if interval <= 0 or str(configured_interval).strip() != str(interval):
            raise ValueError(
                "projres.evaluation_interval must be a positive integer."
            )
        rounds = list(range(interval, total_rounds + 1, interval))
        if not rounds or rounds[-1] != total_rounds:
            rounds.append(total_rounds)
        return tuple(rounds)

    configured_round = config.get("evaluation_round", "last")
    if str(configured_round).lower() == "last":
        evaluation_round = total_rounds
    else:
        evaluation_round = int(configured_round)
    if not 1 <= evaluation_round <= total_rounds:
        raise ValueError(
            "projres.evaluation_round must be 'last' or a communication "
            "round in [1, num_global_iters]."
        )
    return (evaluation_round,)


def _scheduled_learning_rate(
    initial_learning_rate: float,
    decay: float,
    round_index: int,
    decay_interval: int = 1,
) -> float:
    """Return the LR for a zero-based communication round.

    Round zero (the first training round) uses the configured initial learning
    rate.  The rate is reduced only after each complete ``decay_interval``
    block; a decay of one disables scheduling.
    """
    if initial_learning_rate <= 0:
        raise ValueError("initial_learning_rate must be positive.")
    if not 0 < decay <= 1:
        raise ValueError("learning_rate_decay must be in (0, 1].")
    if round_index < 0:
        raise ValueError("round_index must be non-negative.")
    if decay_interval <= 0:
        raise ValueError("learning_rate_decay_interval must be positive.")
    decay_steps = round_index // decay_interval
    return initial_learning_rate * decay**decay_steps


def _matthews_correlation(confusion: torch.Tensor) -> float:
    """Compute multiclass MCC from a true-label by predicted-label matrix."""
    if confusion.ndim != 2 or confusion.shape[0] != confusion.shape[1]:
        raise ValueError("confusion must be a square matrix.")
    if confusion.numel() == 0 or torch.any(confusion < 0):
        raise ValueError("confusion must be non-empty and non-negative.")
    matrix = confusion.detach().cpu().to(torch.float64)
    samples = float(matrix.sum())
    if samples <= 0:
        raise ValueError("confusion must contain at least one sample.")
    true_totals = matrix.sum(dim=1)
    predicted_totals = matrix.sum(dim=0)
    correct = float(torch.trace(matrix))
    covariance = correct * samples - float(
        torch.dot(true_totals, predicted_totals)
    )
    predicted_variance = samples**2 - float(
        torch.dot(predicted_totals, predicted_totals)
    )
    true_variance = samples**2 - float(torch.dot(true_totals, true_totals))
    denominator = math.sqrt(max(predicted_variance * true_variance, 0.0))
    return covariance / denominator if denominator > 0 else 0.0


def _format_selected_clients(selected_ids: list[int], total_users: int) -> str:
    if sorted(selected_ids) == list(range(total_users)):
        return f"all({total_users})"
    return "[" + ",".join(str(user_id) for user_id in selected_ids) + "]"


def _format_round_progress(
    round_index: int,
    total_rounds: int,
    loss: float,
    accuracy: float,
    selected_ids: list[int],
    total_users: int,
    audit_snapshots: int,
    learning_rate: float | None = None,
    mcc: float | None = None,
) -> str:
    selected = _format_selected_clients(selected_ids, total_users)
    learning_rate_text = (
        "" if learning_rate is None else f" | lr={learning_rate:.6g}"
    )
    metric_text = (
        f"accuracy={100.0 * accuracy:.2f}%"
        if mcc is None
        else f"mcc={mcc:.4f} | accuracy={100.0 * accuracy:.2f}%"
    )
    return (
        f"Progress | round={round_index + 1}/{total_rounds} | loss={loss:.4f} | "
        f"{metric_text}{learning_rate_text} | selected={selected} | "
        f"audit_snapshots={audit_snapshots}"
    )


class ServerBase:
    """Federated prompt-tuning server with pluggable methods and privacy audits."""

    def __init__(
        self,
        device,
        dataset_name,
        train_sets,
        test_sets,
        class_names,
        model,
        batch_size,
        learning_rate,
        num_glob_iters,
        local_epochs,
        total_users,
        results_dir: str,
        user_per_round: int,
        aggregator: BaseAggregator,
        learning_rate_decay: float = 1.0,
        learning_rate_decay_interval: int = 1,
        model_load_path=None,
        save_models: bool = False,
        collate_fn=None,
        eval_interval: int = 5,
        eval_batch_size: int = 64,
        audit_config: dict | None = None,
        projres_config: dict | None = None,
        defense_config: dict | None = None,
        method_config: dict | None = None,
        client_gradient_observer=None,
        performance_config: dict | None = None,
    ):
        if total_users <= 1:
            raise ValueError("total_users must be greater than one.")
        if not 1 <= user_per_round <= total_users:
            raise ValueError("user_per_round must be in [1, total_users].")
        if num_glob_iters <= 0 or eval_interval <= 0:
            raise ValueError("Training rounds and eval_interval must be positive.")
        if learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if not 0 < learning_rate_decay <= 1:
            raise ValueError("learning_rate_decay must be in (0, 1].")
        if learning_rate_decay_interval <= 0:
            raise ValueError("learning_rate_decay_interval must be positive.")
        self.device = device
        self.performance_config = validate_performance_config({"performance": dict(performance_config or {})})
        self.timings = StageTimings(
            device, enabled=self.performance_config["enabled"],
            cuda_events=self.performance_config["cuda_events"],
        )
        self.dataset_name = dataset_name
        self.primary_metric_name = (
            "mcc" if str(dataset_name).lower() == "cola" else "accuracy"
        )
        self.num_classes = len(class_names)
        self.model = model
        self.total_users_num = total_users
        self.num_glob_iters = num_glob_iters
        self.user_per_round = user_per_round
        self.aggregator = aggregator
        self.federated_method = aggregator.name
        self.method_config = dict(method_config or {})
        validate_local_optimizer(self.method_config, self.federated_method,
                                 (defense_config or {}).get("name", "none"))
        if client_gradient_observer is not None and not callable(
            client_gradient_observer
        ):
            raise TypeError("client_gradient_observer must be callable.")
        self.client_gradient_observer = client_gradient_observer
        self.results_dir = results_dir
        self.save_models_enabled = save_models
        self.eval_interval = eval_interval
        self.initial_learning_rate = float(learning_rate)
        self.learning_rate_decay = float(learning_rate_decay)
        self.learning_rate_decay_interval = int(learning_rate_decay_interval)
        self.current_learning_rate = float(learning_rate)
        self.audit_config = dict(audit_config or {"enabled": True})
        resolve_membership_protocol(self.audit_config, self.federated_method)
        self.audit_config.setdefault("total_rounds", num_glob_iters)
        self.projres_config = dict(projres_config or {"enabled": False})
        self.unified_exact_batch_projres = (
            "projres"
            in set(
                update_membership_attacks(self.audit_config)
            )
        )
        if self.unified_exact_batch_projres:
            if not bool(self.projres_config.get("enabled", True)):
                raise ValueError(
                    "Exact-batch audit includes projres but projres.enabled is "
                    "false."
                )
            self.audit_config["exact_batch_projres"] = {
                key: value
                for key, value in self.projres_config.items()
                if key
                in {
                    "attacked_parameter",
                    "decision_mode",
                    "threshold",
                    "token_reduction",
                }
            }
        self.batch_size = int(batch_size)
        self.eval_batch_size = int(eval_batch_size)
        self.local_epochs = int(local_epochs)
        if self.federated_method == "fedsgd" and self.local_epochs != 1:
            raise ValueError(
                "FedSGD uses exactly one mini-batch per client and requires "
                "local_epochs=1."
            )
        if self.federated_method == "fedsgd":
            client_optimizer = str(
                self.method_config.get("client_optimizer", "sgd")
            ).lower()
            momentum = float(self.method_config.get("momentum", 0.0))
            weight_decay = float(self.method_config.get("weight_decay", 0.0))
            max_grad_norm = float(self.method_config.get("max_grad_norm", 0.0))
            if (
                client_optimizer != "sgd"
                or momentum != 0.0
                or weight_decay != 0.0
                or max_grad_norm != 0.0
            ):
                raise ValueError(
                    "True-gradient FedSGD requires vanilla SGD semantics: "
                    "client_optimizer=sgd and momentum=weight_decay="
                    "max_grad_norm=0. Use an explicit gradient defense for "
                    "clipping or perturbation."
                )
        self.projres_evaluation_rounds = _resolve_projres_evaluation_rounds(
            self.projres_config, self.num_glob_iters
        )
        self.projres_evaluation_round = self.projres_evaluation_rounds[-1]
        self._projres_series_entries: list[dict] = []
        self.defense_config = defense_config or {"name": "none"}
        if self.defense_config.get("name") == "risk_synthesis":
            from privacy_defenses.risk_synthesis import validate_risk_synthesis
            validate_risk_synthesis({
                "defense": self.defense_config, "model_type": getattr(model, "model_type", ""),
                "clip_adapter": {"variant": getattr(model, "adapter_variant", "")},
                "aggregator": self.federated_method, "sample_users": user_per_round,
                "code_poison": {"enabled": "codepoison" in self.audit_config.get("attacks", [])},
            })
        validate_cofedmid(self.defense_config, total_users, user_per_round)
        defense_name = str(self.defense_config.get("name", "none")).lower()
        if defense_name in {"ggeur", "ggeur_cofed"}:
            from privacy_defenses.ggeur_adapter import validate_ggeur_adapter

            validate_ggeur_adapter(
                self.defense_config,
                model_type=getattr(model, "model_type", None),
                architecture=getattr(model, "architecture", None),
            )
        if defense_name == "ggeur_cofed":
            validate_cofedmid(
                {**self.defense_config, "name": "cofedmid"},
                total_users,
                user_per_round,
            )
        if self.federated_method == "fedsgd" and str(
            self.defense_config.get("name", "none")
        ).lower() in {
            "mist",
            "perturb",
            "sparse",
        }:
            raise ValueError(
                "True-gradient FedSGD cannot use a defense that rewrites a "
                "post-step model delta; the defense must operate on the "
                "uploaded gradient itself."
            )
        self.target_client_id = int(self.audit_config.get("target_client_id", 0))
        self.ensure_target = bool(self.audit_config.get("enabled", True)) and bool(
            self.audit_config.get("ensure_target_participation", True)
        )
        os.makedirs(results_dir, exist_ok=True)
        self.metrics_path = os.path.join(results_dir, "training_metrics.csv")
        with measure_stage(self, "outputs.write"), open(self.metrics_path, "w", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                (
                    "round",
                    "loss",
                    "accuracy",
                    "mcc",
                    "samples",
                    "learning_rate",
                )
            )
        self.training_metrics: list[dict[str, float | int | None]] = []

        self.ctx = Context(
            users_num=total_users,
            model=model,
            class_names=class_names,
            learning_rate=learning_rate,
            results_dir=results_dir,
        )
        code_poison_config = {
            "weight": float(self.audit_config.get("codepoison_weight", 1.0)),
            "synthetic_mean": float(self.audit_config.get("synthetic_mean", 0.0)),
            "synthetic_std": float(self.audit_config.get("synthetic_std", 0.1)),
        }
        defense_seeded_config = dict(self.defense_config)
        defense_seeded_config.setdefault("seed", int(self.audit_config.get("seed", 42)))
        self.defense = DefenseController(
            config=defense_seeded_config,
            device=device,
            total_users=total_users,
            num_classes=len(class_names),
            total_rounds=num_glob_iters,
        )
        self.defense.federated_method = self.federated_method
        self.defense.method_config = self.method_config
        validation_fraction = float(
            self.defense_config.get("cofedmid_validation_fraction", 0)
        )
        test_sets, defense_validation, validation_manifest = reserve_validation(
            test_sets, validation_fraction, self.defense.seed
        )
        self.defense_validation_manifest = validation_manifest
        if validation_manifest is not None:
            manifest_path = os.path.join(results_dir, "defense_validation_split.json")
            with measure_stage(self, "outputs.write"), open(manifest_path, "w", encoding="utf-8") as handle:
                json.dump(validation_manifest, handle, indent=2)
        if self.defense.cofedmid is not None:
            self.defense.cofedmid.validation_manifest = validation_manifest
            if defense_validation is not None:
                self.defense.cofedmid.validation_loader = DataLoader(
                    defense_validation, batch_size=eval_batch_size,
                    shuffle=False, collate_fn=collate_fn,
                )
        if self.defense.name == "local_client_dp" and (
            self.federated_method != "fedsgd"
            or self.user_per_round != self.total_users_num
        ):
            raise ValueError(
                "Local client-DP currently requires full-participation, "
                "one-batch FedSGD."
            )
        if (
            self.defense.name in FEDMIA_BASELINE_DEFENSES
            and self.federated_method not in {"fedavg", "promptfl"}
        ):
            raise ValueError(
                "FedMIA baseline defenses require a shared global FedAvg or "
                "PromptFL model and are standalone comparisons."
            )
        if self.defense.name == "hamp":
            attach_hamp_output_transform(
                model,
                float(self.defense_config.get("hamp_output_temperature", 4.0)),
            )
        for user_id in range(total_users):
            user = UserBase(
                device=device,
                id=user_id,
                dataset_name=dataset_name,
                train_data=train_sets[user_id],
                test_data=test_sets[user_id],
                model=model,
                batch_size=batch_size,
                eval_batch_size=eval_batch_size,
                learning_rate=learning_rate,
                local_epochs=local_epochs,
                collate_fn=collate_fn,
                code_poison_config=code_poison_config,
                defense_controller=self.defense,
                federated_method=self.federated_method,
                method_config=self.method_config,
            )
            self.ctx.users.append(user)
            user.defense_validation_split_sha256 = (
                None if validation_manifest is None else validation_manifest["split_sha256"]
            )
            if self.defense.name == "hamp":
                attach_hamp_output_transform(
                    user.model,
                    float(self.defense_config.get("hamp_output_temperature", 4.0)),
                )
            self.ctx.samples_num.append(user.train_samples)
        self.defense.samples_num = list(self.ctx.samples_num)

        if model_load_path:
            state = torch.load(model_load_path, map_location=device)
            self.model.load_state_dict(state, strict=False)
            for user in self.ctx.users:
                user.set_parameters(state)

        self.defense.initialize_www_feature_statistics(self.ctx.users)
        if self.defense.synthesis is not None:
            self.defense.synthesis.timings = self.timings
            with self.timings.measure("setup.synthesis_geometry"):
                self.defense.synthesis.initialize(self.ctx.users, self.model, self.results_dir)
        if self.defense.ggeur is not None:
            self.defense.ggeur.timings = self.timings
            with self.timings.measure("setup.ggeur_geometry"):
                self.defense.ggeur.initialize(
                    self.ctx.users, self.model, self.results_dir
                )

        self.auditor = MembershipAuditor(
            model=model,
            users=self.ctx.users,
            target_client_id=self.target_client_id,
            device=device,
            results_dir=results_dir,
            collate_fn=collate_fn,
            config=self.audit_config,
            defense_config=self.defense_config,
            federated_method=self.federated_method,
            num_classes=self.num_classes,
        )
        self.auditor.timings = self.timings
        self.defense.timings = self.timings
        if self.defense.www_privacy is not None:
            self.defense.www_privacy.timings = self.timings
        self.required_audit_client_ids = (
            list(self.auditor.audit_client_ids) if self.ensure_target else []
        )
        if len(self.required_audit_client_ids) > self.user_per_round:
            raise ValueError(
                "ensure_target_participation requires sample_users to be at "
                "least the number of audited clients."
            )
        self.code_poison_enabled = (
            self.auditor.enabled and "codepoison" in self.auditor.attacks
        )
        self.private_probe_steps = planned_private_probe_steps(self.audit_config)
        target_user = self.ctx.users[self.target_client_id]
        local_steps_per_probe = (
            1
            if self.federated_method == "fedsgd"
            else target_user.local_epochs * len(target_user.trainloader)
        )
        self.defense.additional_private_steps = (
            self.private_probe_steps * local_steps_per_probe
        )
        self.defense.configure_record_dp(self.ctx.users)
        self.defense.configure_local_client_dp(self.ctx.users)
        if self.defense.www_privacy is not None:
            if user_per_round < 2:
                raise ValueError("WWW requires at least two selected clients per round.")
            self.defense.www_privacy.configure(
                self.ctx.users, self.defense.additional_private_steps,
            )
        if self.defense.name == "local_client_dp":
            logger.info(
                "Local client-DP calibrated | epsilon=%s | delta=%g | "
                "steps=%d | max_update_norm=%g | noise_multiplier=%g | "
                "noise_std_per_coordinate=%g",
                self.defense.config.get("target_epsilon"),
                self.defense._local_client_dp_delta(),
                max(self.defense.local_client_dp_planned_steps.values()),
                self.defense._local_client_dp_max_norm(),
                self.defense.local_client_dp_noise_multiplier,
                self.defense.local_client_dp_noise_multiplier
                * self.defense._local_client_dp_max_norm(),
            )

    @staticmethod
    def _clone_state(state: dict[str, torch.Tensor], cpu: bool = False):
        return {
            name: tensor.detach().cpu().clone() if cpu else tensor.detach().clone()
            for name, tensor in state.items()
        }

    def _sample_users(self) -> list[int]:
        if not self.ensure_target or self.user_per_round == self.total_users_num:
            return sorted(
                random.sample(range(self.total_users_num), self.user_per_round)
            )
        required = set(self.required_audit_client_ids)
        others = [
            user_id
            for user_id in range(self.total_users_num)
            if user_id not in required
        ]
        selected = random.sample(
            others, self.user_per_round - len(self.required_audit_client_ids)
        )
        return sorted([*self.required_audit_client_ids, *selected])

    @torch.no_grad()
    def _evaluate_shared_model(self):
        """Evaluate one global Transformer over the unchanged client loaders."""
        evaluation_state = self.ctx.new_model_state.get(0, self.ctx.base_model_state[0])
        restore_state = {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
            if parameter.requires_grad
        }
        was_training = self.model.training
        total_loss = torch.zeros((), device=self.device, dtype=torch.float64)
        total_correct = torch.zeros((), device=self.device, dtype=torch.long)
        confusion = (torch.zeros((self.num_classes, self.num_classes), device=self.device,
                                 dtype=torch.long) if self.primary_metric_name == "mcc" else None)
        total_samples = 0
        try:
            self.model.load_state_dict(evaluation_state, strict=False)
            self.model.eval()
            # Keeping each loader and its batch boundaries preserves sampling,
            # padding, evaluation partitions, and any deterministic transforms.
            for user in self.ctx.users:
                for images, labels in user.testloader:
                    labels = labels.to(self.device)
                    logits = self.model(images.to(self.device))
                    predictions = logits.argmax(dim=1)
                    total_loss.add_(torch.nn.functional.cross_entropy(logits, labels, reduction="sum").double())
                    total_correct.add_((predictions == labels).sum())
                    total_samples += labels.numel()
                    if confusion is not None:
                        confusion.add_(torch.bincount(
                            labels.long() * self.num_classes + predictions,
                            minlength=self.num_classes * self.num_classes,
                        ).reshape(self.num_classes, self.num_classes))
        finally:
            self.model.load_state_dict(restore_state, strict=False)
            self.model.train(was_training)
        return (float(total_loss.cpu()), int(total_correct.cpu()), total_samples,
                confusion.cpu() if confusion is not None else None)

    def _evaluate_clients(self):
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        total_confusion = (
            torch.zeros((self.num_classes, self.num_classes), dtype=torch.long)
            if self.primary_metric_name == "mcc"
            else None
        )
        for user in self.ctx.users:
            local_state = (
                self._clone_state(user.get_parameters())
                if self.defense.name == "www"
                or bool(getattr(user.model, "client_scoped_lora", False))
                or bool(
                    getattr(user.model, "client_scoped_parameters", False)
                )
                else None
            )
            evaluation_state = self.ctx.new_model_state.get(
                0, self.ctx.base_model_state[0]
            )
            try:
                user.set_parameters(evaluation_state)
                if total_confusion is None:
                    loss, correct, samples = user.evaluate()
                else:
                    loss, correct, samples, confusion = (
                        user.evaluate_with_confusion()
                    )
                    if confusion.shape != total_confusion.shape:
                        raise ValueError(
                            "Evaluation confusion matrix does not match the "
                            "configured number of classes."
                        )
                    total_confusion += confusion
            finally:
                if local_state is not None:
                    user.set_parameters(local_state)
            total_loss += loss
            total_correct += correct
            total_samples += samples
        return total_loss, total_correct, total_samples, total_confusion

    @timed_stage("evaluation")
    def _evaluate(
        self,
        round_index: int,
        selected_ids: list[int],
        learning_rate: float,
    ) -> None:
        use_shared = (
            self.performance_config["evaluation_backend"] == "shared"
            and str(getattr(self.model, "model_type", "")) in {
                "bert_adapter", "bert_lora", "gpt2_adapter",
            }
        )
        total_loss, total_correct, total_samples, total_confusion = (
            self._evaluate_shared_model() if use_shared else self._evaluate_clients()
        )
        mcc = (
            _matthews_correlation(total_confusion)
            if total_confusion is not None
            else None
        )
        metrics = {
            "round": int(round_index + 1),
            "loss": total_loss / max(total_samples, 1),
            "accuracy": total_correct / max(total_samples, 1),
            "mcc": mcc,
            "samples": int(total_samples),
            "learning_rate": float(learning_rate),
        }
        self.training_metrics.append(metrics)
        with measure_stage(self, "outputs.write"), open(self.metrics_path, "a", newline="", encoding="utf-8") as file:
            csv.writer(file).writerow(
                (
                    metrics["round"],
                    metrics["loss"],
                    metrics["accuracy"],
                    "" if metrics["mcc"] is None else metrics["mcc"],
                    metrics["samples"],
                    metrics["learning_rate"],
                )
            )
        logger.info(
            "%s",
            _format_round_progress(
                round_index=round_index,
                total_rounds=self.num_glob_iters,
                loss=float(metrics["loss"]),
                accuracy=float(metrics["accuracy"]),
                selected_ids=selected_ids,
                total_users=self.total_users_num,
                audit_snapshots=len(self.auditor.observations),
                learning_rate=float(metrics["learning_rate"]),
                mcc=None if metrics["mcc"] is None else float(metrics["mcc"]),
            ),
        )

    def _validate_training_health(
        self,
        initial_state: dict[str, torch.Tensor],
        final_state: dict[str, torch.Tensor],
    ) -> dict:
        """Persist and enforce inexpensive training-degeneracy checks."""
        enabled = bool(self.audit_config.get("training_health_check", True))
        minimum_update = float(
            self.audit_config.get("min_trainable_update_norm", 1e-12)
        )
        stagnant_tolerance = float(
            self.audit_config.get("max_stagnant_loss_range", 1e-8)
        )
        uniform_tolerance = float(
            self.audit_config.get("uniform_loss_tolerance", 1e-4)
        )
        if minimum_update < 0 or stagnant_tolerance < 0 or uniform_tolerance < 0:
            raise ValueError("Training health tolerances must be non-negative.")

        squared_delta = 0.0
        finite_state = True
        compared = 0
        for name, initial in initial_state.items():
            if name not in final_state:
                continue
            final = final_state[name]
            finite_state = finite_state and bool(torch.isfinite(final).all())
            difference = (
                final.detach().to(torch.float64).cpu()
                - initial.to(torch.float64).cpu()
            )
            squared_delta += float(
                difference.square().sum()
            )
            compared += final.numel()
        update_norm = math.sqrt(squared_delta)
        losses = [float(item["loss"]) for item in self.training_metrics]
        primary_metric_name = getattr(
            self, "primary_metric_name", "accuracy"
        )
        primary_values = [
            float(item[primary_metric_name])
            for item in self.training_metrics
            if item.get(primary_metric_name) is not None
        ]
        finite_metrics = (
            bool(losses)
            and len(primary_values) == len(losses)
            and all(math.isfinite(value) for value in (*losses, *primary_values))
        )
        loss_range = max(losses) - min(losses) if losses else None
        uniform_loss = math.log(max(self.num_classes, 1))
        uniform_stagnation = bool(
            len(losses) >= 2
            and loss_range is not None
            and loss_range <= stagnant_tolerance
            and abs(statistics.fmean(losses) - uniform_loss) <= uniform_tolerance
        )
        reasons = []
        if not finite_state or not finite_metrics:
            reasons.append("non_finite_state_or_metrics")
        if compared == 0 or update_norm <= minimum_update:
            reasons.append("trainable_parameters_did_not_move")
        if uniform_stagnation:
            reasons.append("loss_stagnated_at_uniform_classifier_baseline")
        health = {
            "enabled": enabled,
            "passed": not reasons,
            "reasons": reasons,
            "trainable_update_norm": update_norm,
            "minimum_trainable_update_norm": minimum_update,
            "finite_state": finite_state,
            "finite_metrics": finite_metrics,
            "evaluation_count": len(losses),
            "initial_loss": losses[0] if losses else None,
            "final_loss": losses[-1] if losses else None,
            "loss_range": loss_range,
            "uniform_classifier_loss": uniform_loss,
            "primary_metric": primary_metric_name,
            "initial_primary_metric": (
                primary_values[0] if primary_values else None
            ),
            "final_primary_metric": (
                primary_values[-1] if primary_values else None
            ),
            "best_primary_metric": max(primary_values) if primary_values else None,
        }
        with measure_stage(self, "outputs.write"), open(
            os.path.join(self.results_dir, "training_health.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(health, file, indent=2, allow_nan=False)
        if enabled and reasons:
            raise RuntimeError(
                "Training health check failed: " + ", ".join(reasons)
            )
        return health

    def _save_round(self, round_index: int) -> None:
        if not self.save_models_enabled:
            return
        path = os.path.join(self.results_dir, "saved_models")
        os.makedirs(path, exist_ok=True)
        state = self.ctx.new_model_state.get(0, self.ctx.base_model_state[0])
        timed_torch_save(self,
            self._clone_state(state, cpu=True),
            os.path.join(path, f"global_round_{round_index}.pt"),
        )

    def train(self) -> list[dict]:
        status = "failed"
        failure = None
        try:
            with self.timings.measure("run"):
                self.defense.start_www_gradient_diagnostics(self.results_dir)
                summaries = self._train()
            status = "completed"
            return summaries
        except BaseException as error:
            failure = f'{type(error).__name__}: {error}'
            raise
        finally:
            try:
                try:
                    self.defense.finish_www_gradient_diagnostics(status)
                finally:
                    self.timings.save(
                        os.path.join(self.results_dir, "performance_summary.json"), status=status,
                    )
            except Exception as error:
                if failure is None:
                    status = 'failed'
                    failure = f'{type(error).__name__}: {error}'
                    raise
                logger.exception('Final diagnostics failed; preserving original training exception.')
            finally:
                if self.defense.synthesis is not None:
                    self.defense.synthesis.cleanup_statistics(
                        audit_succeeded=not bool(self.auditor.errors), terminal_status=status, failure=failure)

    def _train(self) -> list[dict]:
        self.ctx.set_base_model_state(
            self._clone_state(self.ctx.users[0].get_parameters())
        )
        initial_target_state = self._clone_state(
            self.ctx.get_base_model_state(), cpu=True
        )

        # Record the true pretrained/random-head baseline before any client
        # performs a local update.  Auditing still starts only after training
        # rounds, so this does not add a round-zero attack observation.
        self._evaluate(
            round_index=-1,
            selected_ids=list(range(self.total_users_num)),
            learning_rate=self.initial_learning_rate,
        )

        previous_selected_ids: set[int] = set()
        previous_aggregation_weights: dict[int, float] = {}
        for round_index in range(self.num_glob_iters):
            if round_index > 0:
                self.ctx.continue_to_next_round()
            self.ctx.glob_iter = round_index
            self.current_learning_rate = _scheduled_learning_rate(
                self.initial_learning_rate,
                self.learning_rate_decay,
                round_index,
                self.learning_rate_decay_interval,
            )
            self.ctx.learning_rate = self.current_learning_rate
            for user in self.ctx.users:
                user.learning_rate = self.current_learning_rate
            selected_ids = self._sample_users()
            self.ctx.user_selected = selected_ids
            self.defense.prepare_round(selected_ids, round_index)
            logger.debug("Round %s selected clients: %s", round_index, selected_ids)

            if str(getattr(self.model, "model_type", "")).lower() in {
                "bert_adapter",
                "bert_lora",
                "gpt2_adapter",
                "resnet18",
            }:
                # Every synchronous client starts from the same global state.
                # Sharing this immutable snapshot avoids redundant copies for
                # large Transformer Adapters and full ResNet18 parameters.
                shared_base_state = self._clone_state(
                    self.ctx.get_base_model_state()
                )
                base_states = {
                    user_id: shared_base_state for user_id in selected_ids
                }
            else:
                base_states = {
                    user_id: self._clone_state(self.ctx.get_base_model_state())
                    for user_id in selected_ids
                }
            base_state = base_states.get(
                self.target_client_id,
                self._clone_state(self.ctx.get_base_model_state()),
            )
            for user_id in selected_ids:
                user = self.ctx.users[user_id]
                if user_id in previous_selected_ids:
                    self.defense.prepare_client_training(
                        user=user,
                        global_state=self.ctx.get_base_model_state(),
                        own_weight=previous_aggregation_weights[user_id],
                        source_round=round_index - 1,
                    )
                user.set_parameters(self.ctx.get_base_model_state())
                use_code_poison = (
                    self.code_poison_enabled and user_id == self.target_client_id
                )
                with self.timings.measure("train.client_update"):
                    user.train(
                        code_poison=use_code_poison,
                        round_index=round_index,
                    )
                if self.federated_method == "fedsgd":
                    if (
                        user.last_update_sample_count <= 0
                        and self.defense.name != "record_dp"
                    ):
                        raise RuntimeError(
                            f"FedSGD client {user_id} did not consume a mini-batch."
                        )
                    self.ctx.update_sample_counts[user_id] = (
                        user.record_dp_expected_batch_size
                        if self.defense.name == "record_dp"
                        else user.last_update_sample_count
                    )
                    if (
                        user.last_update_gradients is None
                        or user.last_gradient_capture_count != 1
                    ):
                        raise RuntimeError(
                            "FedSGD requires exactly one captured client gradient; "
                            f"client={user_id}, captures="
                            f"{user.last_gradient_capture_count}."
                        )
                    self.ctx.client_gradients[user_id] = self._clone_state(
                        user.last_update_gradients
                    )
                    if (
                        self.client_gradient_observer is not None
                        and self.defense.name not in {
                            "cofedmid", "ggeur_cofed"
                        }
                    ):
                        self.client_gradient_observer(
                            round_index=round_index,
                            client_id=user_id,
                            gradients=self.ctx.client_gradients[user_id],
                            sample_count=user.last_update_sample_count,
                            learning_rate=self.current_learning_rate,
                        )
                self.ctx.set_updated_model_state(
                    user_id, self._clone_state(user.get_parameters())
                )

            upload_weights = None
            if self.defense.name in {"cofedmid", "ggeur_cofed"}:
                counts = (
                    {i: 1 for i in selected_ids}
                    if self.aggregator.aggregation_weighting == "uniform"
                    else (
                        self.ctx.update_sample_counts if self.federated_method == "fedsgd"
                        else {i: self.ctx.samples_num[i] for i in selected_ids}
                    )
                )
                upload_weights = normalize_client_weights(selected_ids, counts)
            self.defense.after_local_training(
                users=self.ctx.users,
                base_state=base_state,
                updated_states=self.ctx.updated_model_state,
                selected_ids=selected_ids,
                round_index=round_index,
                client_gradients=self.ctx.client_gradients,
                aggregation_weights=upload_weights,
                learning_rate=self.current_learning_rate,
            )
            if (
                self.defense.name in {"cofedmid", "ggeur_cofed"}
                and self.federated_method == "fedsgd"
                and self.client_gradient_observer is not None
            ):
                for user_id in selected_ids:
                    self.client_gradient_observer(
                        round_index=round_index, client_id=user_id,
                        gradients=self.ctx.client_gradients[user_id],
                        sample_count=self.ctx.users[user_id].last_update_sample_count,
                        learning_rate=self.current_learning_rate,
                    )

            if str(getattr(self.model, "model_type", "")).lower() in {
                "clip_lora",
                "bert_lora",
            }:
                for user_id in selected_ids:
                    self.ctx.users[user_id].set_parameters(
                        self.ctx.updated_model_state[user_id]
                    )

            projres_payload = None
            if (
                not self.unified_exact_batch_projres
                and bool(self.projres_config.get("enabled", False))
                and round_index + 1 in self.projres_evaluation_rounds
            ):
                projres_client_ids = list(self.auditor.audit_client_ids)
                missing_clients = sorted(
                    set(projres_client_ids) - set(selected_ids)
                )
                if missing_clients:
                    raise ValueError(
                        "ProjRes evaluation round did not include audited clients: "
                        f"{missing_clients}. Enable ensure_target_participation or "
                        "increase sample_users."
                    )
                completed_round = round_index + 1
                periodic_projres = len(self.projres_evaluation_rounds) > 1
                if periodic_projres:
                    projres_output_path = os.path.join(
                        self.results_dir,
                        "privacy_audit",
                        "projres_rounds",
                        f"round_{completed_round:04d}.json",
                    )
                else:
                    projres_output_path = os.path.join(
                        self.results_dir,
                        "privacy_audit",
                        "projres_strict.json",
                    )
                projres_payload = run_integrated_projres(
                    model=self.model,
                    users=self.ctx.users,
                    device=self.device,
                    base_states=base_states,
                    updated_states=self.ctx.updated_model_state,
                    client_gradients=self.ctx.client_gradients,
                    learning_rate=self.current_learning_rate,
                    batch_size=self.batch_size,
                    eval_batch_size=self.eval_batch_size,
                    local_epochs=self.local_epochs,
                    federated_method=self.federated_method,
                    round_index=round_index,
                    seed=int(self.audit_config.get("seed", 42)),
                    dataset_name=self.dataset_name,
                    client_ids=projres_client_ids,
                    config=self.projres_config,
                    output_path=projres_output_path,
                )
                if periodic_projres:
                    privacy_audit_dir = os.path.join(
                        self.results_dir, "privacy_audit"
                    )
                    os.makedirs(privacy_audit_dir, exist_ok=True)
                    with measure_stage(self, "outputs.write"), open(
                        os.path.join(privacy_audit_dir, "projres_strict.json"),
                        "w",
                        encoding="utf-8",
                    ) as file:
                        json.dump(projres_payload, file, indent=2, sort_keys=True)
                        file.write("\n")
                    self._projres_series_entries.append(
                        {
                            "communication_round": completed_round,
                            "path": os.path.relpath(
                                projres_output_path, privacy_audit_dir
                            ),
                        }
                    )
                    with measure_stage(self, "outputs.write"), open(
                        os.path.join(privacy_audit_dir, "projres_series.json"),
                        "w",
                        encoding="utf-8",
                    ) as file:
                        json.dump(
                            {
                                "experiment": "periodic_integrated_projres",
                                "evaluation_interval": int(
                                    self.projres_config["evaluation_interval"]
                                ),
                                "scheduled_rounds": list(
                                    self.projres_evaluation_rounds
                                ),
                                "completed_rounds": [
                                    item["communication_round"]
                                    for item in self._projres_series_entries
                                ],
                                "round_results": self._projres_series_entries,
                                "latest_result": "projres_strict.json",
                            },
                            file,
                            indent=2,
                            sort_keys=True,
                        )
                        file.write("\n")

            with self.timings.measure("train.aggregation"):
                self.aggregator.aggregate(self.ctx)
            protocol_client_states = self.ctx.updated_model_state
            if self.federated_method == "fedsgd":
                protocol_client_states = {
                    user_id: {
                        name: base_states[user_id][name].detach()
                        - self.current_learning_rate
                        * self.ctx.client_gradients[user_id][name].detach().to(
                            device=base_states[user_id][name].device,
                            dtype=base_states[user_id][name].dtype,
                        )
                        for name in self.ctx.trainable_param_names
                    }
                    for user_id in selected_ids
                }
            www_analyzed = self.defense.analyze_www_completed_round(
                users=self.ctx.users,
                global_state=self.ctx.new_model_state[0],
                updated_states=protocol_client_states,
                aggregation_weights=self.ctx.aggregation_weights,
                selected_ids=selected_ids,
                round_index=round_index,
            )
            if www_analyzed:
                self.defense.save_www_round_metrics(self.results_dir)
            previous_selected_ids = set(selected_ids)
            previous_aggregation_weights = dict(self.ctx.aggregation_weights)
            unified_projres_payload = self.auditor.observe_round(
                round_index=round_index,
                base_state=base_state,
                updated_states=self.ctx.updated_model_state,
                selected_ids=selected_ids,
                base_states=base_states,
                protocol_messages=self.ctx.protocol_messages,
                released_states=self.ctx.new_model_state,
                aggregation_weights=self.ctx.aggregation_weights,
                learning_rate=self.current_learning_rate,
            )
            if unified_projres_payload is not None:
                projres_payload = unified_projres_payload
            if www_analyzed and projres_payload is not None:
                self.defense.record_www_projres_relationship(
                    projres_payload=projres_payload,
                    output_dir=os.path.join(
                        self.results_dir, "privacy_audit"
                    ),
                    round_index=round_index,
                )
            self.timings.flush()
            self._save_round(round_index + 1)
            if _is_evaluation_round(
                round_index, self.num_glob_iters, self.eval_interval
            ):
                self._evaluate(
                    round_index,
                    selected_ids,
                    learning_rate=self.current_learning_rate,
                )

        final_state = self.ctx.new_model_state[0]
        training_health = self._validate_training_health(
            initial_target_state, final_state
        )
        self.model.load_state_dict(final_state, strict=False)
        timed_torch_save(self,
            self._clone_state(final_state, cpu=True),
            os.path.join(
                self.results_dir,
                str(
                    getattr(
                        self.model,
                        "trainable_state_filename",
                        "final_prompt.pt",
                    )
                ),
            ),
        )
        defense_summary = self.defense.save_summary(self.results_dir)
        method_summary = {
            "federated_method": self.federated_method,
            "model_type": str(getattr(self.model, "model_type", "prompt")),
            "configuration": self.method_config,
            "training_health": training_health,
            "state_scope": "shared_global",
            "optimization": {
                "initial_learning_rate": self.initial_learning_rate,
                "learning_rate_decay": self.learning_rate_decay,
                "learning_rate_decay_interval": self.learning_rate_decay_interval,
                "final_round_learning_rate": self.current_learning_rate,
            },
        }
        if self.federated_method == "promptfl":
            method_summary["paper_alignment"] = (
                "CoOp-style shared soft text prompt with sample-weighted FedAvg"
            )
        if self.federated_method == "fedsgd":
            method_summary["gradient_protocol"] = {
                "client_upload": "trainable_parameter_gradients",
                "server_update": "base_minus_learning_rate_times_aggregated_gradient",
                "aggregation_weighting": str(
                    getattr(self.aggregator, "aggregation_weighting", "uniform")
                ),
                "local_batches_per_client_round": 1,
            }
        if self.federated_method == "fedavg":
            method_summary["model_update_protocol"] = {
                "client_upload": "post_local_training_minus_round_base",
                "server_update": "weighted_mean_of_client_trainable_parameters",
                "aggregation_weighting": self.aggregator.aggregation_weighting,
                "local_epochs": self.local_epochs,
                "optimizer_state": "reset_each_client_round",
                "local_training_samples_per_client": list(self.ctx.samples_num),
                "gradient_attack_update": "negative_model_delta_divided_by_round_learning_rate",
                "gradient_attack_interpretation": "cumulative_update_proxy_not_single_batch_gradient",
                "membership_definition": "target_client_original_training_set",
            }
        if str(getattr(self.model, "model_type", "")).lower() in {
            "clip_lora",
            "bert_lora",
        }:
            model_type = str(getattr(self.model, "model_type", "")).lower()
            method_summary["lora"] = {
                "trainable_scope": (
                    "attention_lora_A_and_lora_B_only"
                    if model_type == "clip_lora"
                    else "attention_lora_A_and_lora_B_and_classification_head"
                ),
                "client_storage": "independent_peft_parameters_on_cpu",
                "shared_backbone": "CLIP" if model_type == "clip_lora" else "BERT",
                "aggregation": str(
                    f"factor_wise_{self.federated_method}"
                ),
                "aggregation_weighting": str(
                    getattr(self.aggregator, "aggregation_weighting", "uniform")
                ),
                "frozen_backbone": True,
            }
        if str(getattr(self.model, "model_type", "")).lower() == "resnet18":
            method_summary["resnet18"] = {
                "architecture": "cifar_resnet18_groupnorm32",
                "trainable_scope": "full_model",
                "client_upload": "post_local_epoch_model_state",
                "data_augmentation": False,
                "local_training_samples_per_client": list(self.ctx.samples_num),
                "paper_alignment": "FedMIA_ResNet18_CIFAR100",
            }
        if str(getattr(self.model, "model_type", "")).lower() in {
            "bert_adapter",
            "gpt2_adapter",
        }:
            method_summary["transformer_adapter"] = {
                "architecture": str(self.model.architecture),
                "adapter_layers": int(self.model.num_adapter_layers),
                "down_projection_ratio": int(self.model.reduction),
                "trainable_scope": "all_block_adapters_and_classification_head",
                "client_storage": "independent_peft_parameters_on_cpu",
                "shared_frozen_backbone": True,
                "aggregation": f"{self.aggregator.aggregation_weighting}_{self.federated_method}",
            }
        with measure_stage(self, "outputs.write"), open(
            os.path.join(self.results_dir, "federated_method_summary.json"),
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(method_summary, file, indent=2, allow_nan=False)
        privacy_accounting = defense_summary.get("privacy_accounting")
        self.auditor.record_dp_accounting = (
            privacy_accounting
            if isinstance(privacy_accounting, dict)
            and privacy_accounting.get("privacy_unit") == "record"
            else None
        )
        summaries = self.auditor.finalize(self.model, final_state)
        logger.info("\n%s", format_run_summary(
            model=str(getattr(self.model, "model_type", "prompt")),
            dataset=self.dataset_name, method=self.federated_method,
            metrics=self.training_metrics[-1] if self.training_metrics else {},
            total_rounds=self.num_glob_iters, defense=defense_summary,
            attacks=summaries, results_dir=self.results_dir,
            audit_enabled=bool(self.audit_config.get("enabled", True)),
            audit_errors=getattr(self.auditor, "errors", {}),
        ))
        return summaries
