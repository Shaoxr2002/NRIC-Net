"""NRIC-Net training lifecycle layered on the official ChangeMamba engine."""

import os
import sys
import time
from collections.abc import Mapping

import torch
import torch.optim as optim
from tqdm import tqdm

from changedetection.checkpoints import (
    format_checkpoint_load_report,
    load_model_weights,
    save_training_checkpoint,
)
from changedetection.configs.config import get_config
from changedetection.engine.base import BaseTrainer
from changedetection.logging_utils import format_log_block, is_interactive_stream
from changedetection.tasks.metadata import get_task_runtime_spec


def build_adamw_optimizer(parameters, learning_rate, weight_decay):
    """Build the optimizer used by the official ChangeMamba trainers.

    Keeping this primitive here lets architecture-specific trainers reuse the
    exact same AdamW construction without inheriting the dense-pixel BDA data
    contract from :class:`BaseTrainer`.
    """
    return optim.AdamW(
        parameters,
        lr=float(learning_rate),
        weight_decay=float(weight_decay),
    )


def fp32_optimizer_step(optimizer, loss, before_step=None):
    """Run a full-precision update; the caller clears gradients before forward.

    ``before_step`` is an observation hook only; it must not mutate gradients.
    """
    loss.backward()
    observation = before_step() if before_step is not None else None
    optimizer.step()
    return observation


class NRICEngine(BaseTrainer):
    """NRIC-Net iteration/checkpoint lifecycle layered on ChangeMamba.

    The shared :mod:`changedetection.engine.base` module remains an unmodified
    copy of the official ChangeMamba engine.  Only NRIC-Net trainers inherit
    this extension.
    """
    task_name = None
    log_interval = 10
    eval_interval = 500
    best_checkpoint_name = "best_model.pth"
    latest_checkpoint_name = "latest.pth"
    save_iteration_checkpoints = False

    def __init__(self, args):
        self.args = args
        self.rank = 0
        use_cuda = bool(getattr(args, "cuda", True))
        self.device = torch.device(
            "cuda" if use_cuda and torch.cuda.is_available() else "cpu"
        )
        self.config = self.load_config(args)
        self.use_progress_bar = is_interactive_stream(sys.stderr)
        self.runtime_spec = get_task_runtime_spec(self.task_name)
        if self.runtime_spec is not None:
            self.eval_interval = self.runtime_spec.eval_interval
        self.model_checkpoint_path = self._resolve_model_checkpoint_path()
        self.resume_training_path = self._resolve_resume_training_path()
        if self.model_checkpoint_path is not None and self.resume_training_path is not None:
            raise ValueError(
                "Both model checkpoint loading and training resume were requested. "
                "Use --model_checkpoint_path for weight-only initialization or --resume_training_path for full "
                "training resume."
            )
        self.start_iteration = int(getattr(args, "start_iter", 0) or 0)
        self.current_iteration = self.start_iteration
        self.best_score = None
        self.best_record = None
        self.last_eval_results = None

        self.train_loader = self.build_train_loader()
        self.total_iterations = self._resolve_total_iterations()
        self.eval_loaders = self.build_eval_loaders()
        self.model = self.build_model(self.config).to(self.device)
        if self.model_checkpoint_path is not None:
            load_info = load_model_weights(self.model, self.model_checkpoint_path)
            self.emit_log(format_checkpoint_load_report(load_info, title="INIT Model"))
            self.after_model_checkpoint_load()
        self.optimizer = self.build_optimizer()
        self.scheduler = self.build_scheduler()

        self.model_save_path = str(self._resolve_model_save_path())
        os.makedirs(self.model_save_path, exist_ok=True)

        if self.resume_training_path is not None:
            self._resume_from_checkpoint()

    def unwrap_model(self):
        return self.model

    def close(self):
        return None

    def load_config(self, args):
        """Load the task configuration.

        Tasks with a different configuration source can override this hook;
        the default remains the official ChangeMamba ``get_config`` path.
        """
        return get_config(args)

    def after_model_checkpoint_load(self):
        """Validate or reset task-specific state after weight-only loading."""
        return None

    def _resolve_total_iterations(self):
        requested_iterations = int(getattr(self.args, "max_iters", 0) or 0)
        if requested_iterations > 0:
            return requested_iterations
        total_iterations = len(self.train_loader)
        if total_iterations <= 0:
            raise ValueError("The training DataLoader must contain at least one batch.")
        return total_iterations

    def build_optimizer(self):
        return build_adamw_optimizer(
            self.model.parameters(),
            learning_rate=self.args.learning_rate,
            weight_decay=self.args.weight_decay,
        )

    def on_data_epoch_start(self, epoch):
        """Notify samplers, and then the task, that a data epoch is starting."""
        sampler = getattr(self.train_loader, "sampler", None)
        if sampler is not None and hasattr(sampler, "set_epoch"):
            sampler.set_epoch(epoch)

    def evaluation_due(self, iteration, total_iterations):
        """Return whether the official interval-based validation is due."""
        del total_iterations
        return bool(self.eval_loaders and self.eval_interval > 0 and iteration % self.eval_interval == 0)

    def on_training_start(self, total_iterations):
        del total_iterations

    def on_training_end(self, total_iterations):
        del total_iterations

    def before_optimizer_step(self, iteration, total_iterations, step_output):
        """Observe gradients after backward and before the unmodified FP32 step.

        This hook must not scale, clip, or otherwise mutate gradients.  Its
        return value is forwarded to the post-step hooks.
        """
        del iteration, total_iterations, step_output
        return None

    def after_optimizer_step(
        self,
        iteration=None,
        total_iterations=None,
        step_output=None,
        observation=None,
    ):
        del iteration, total_iterations, step_output, observation
        if self.scheduler is not None:
            self.scheduler.step()

    def after_train_step(self, iteration, total_iterations, step_output, observation):
        del iteration, total_iterations, step_output, observation

    def periodic_iteration(self, iteration, total_iterations):
        """Task hook for iteration-based side effects such as model snapshots."""
        del iteration, total_iterations

    def before_evaluation(self, iteration, total_iterations):
        del iteration, total_iterations

    def after_evaluation(self, iteration, total_iterations, eval_results, score, is_best):
        del iteration, total_iterations, eval_results, score, is_best

    def pending_evaluation_iteration(self):
        """Return a completed iteration whose validation must be recovered.

        A task may persist this value in a pre-evaluation checkpoint.  The
        shared loop then completes that validation transaction before it
        consumes another training batch.  Returning ``None`` keeps the
        standard ChangeMamba behavior.
        """
        return None

    def after_evaluation_cycle(self, iteration, total_iterations, eval_results):
        """Run after evaluation artifacts and checkpoints have been saved."""
        del iteration, total_iterations, eval_results

    def checkpoint_extra_state(self, iteration, total_iterations):
        del iteration, total_iterations
        return {}

    def restore_extra_state(self, extra_state):
        del extra_state

    @staticmethod
    def _materialize_log_items(value):
        """Move tensor logs to Python only when an actual log line is due."""
        if torch.is_tensor(value):
            value = value.detach()
            if value.numel() == 1:
                return value.item()
            return value.cpu().tolist()
        if isinstance(value, Mapping):
            return {
                key: NRICEngine._materialize_log_items(item)
                for key, item in value.items()
            }
        if isinstance(value, tuple):
            return tuple(
                NRICEngine._materialize_log_items(item) for item in value
            )
        if isinstance(value, list):
            return [
                NRICEngine._materialize_log_items(item) for item in value
            ]
        return value

    def _materialize_train_log_items(self, values):
        return self._materialize_log_items(values)

    def save_checkpoint(self, filename, iteration, best_score, best_record, extra_state=None):
        checkpoint_path = os.path.join(self.model_save_path, filename)
        temporary_path = f"{checkpoint_path}.tmp"
        task_extra_state = self.checkpoint_extra_state(iteration, self.total_iterations)
        if task_extra_state is None:
            task_extra_state = {}
        if not isinstance(task_extra_state, Mapping):
            raise TypeError("checkpoint_extra_state() must return a mapping or None.")
        merged_extra_state = dict(task_extra_state)
        if extra_state is not None:
            if not isinstance(extra_state, Mapping):
                raise TypeError("extra_state must be a mapping or None.")
            merged_extra_state.update(extra_state)
        try:
            save_training_checkpoint(
                temporary_path,
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                iteration=iteration,
                best_score=best_score,
                best_record=best_record,
                task_name=self.task_name,
                config=self.config,
                args=self.args,
                extra_state=merged_extra_state,
            )
            os.replace(temporary_path, checkpoint_path)
        except BaseException:
            if os.path.isfile(temporary_path):
                os.remove(temporary_path)
            raise
        return checkpoint_path

    def _run_evaluation(self, iteration, total_iterations):
        """Execute one complete validation/checkpoint transaction."""
        self.before_evaluation(iteration, total_iterations)
        eval_results = {}
        self.model.eval()
        try:
            for split_name, loader in self.eval_loaders.items():
                eval_results[split_name] = self.evaluate_loader(split_name, loader)
                self.emit_log(
                    self.format_eval_result(
                        split_name,
                        iteration,
                        total_iterations,
                        eval_results[split_name],
                    )
                )

            score = self.selection_metric(eval_results)
            is_best = self.best_score is None or score > self.best_score
            self.last_eval_results = eval_results
            if is_best:
                best_checkpoint_path = os.path.join(
                    self.model_save_path, self.best_checkpoint_name
                )
                self.best_score = score
                self.best_record = {
                    "iteration": iteration,
                    "score": score,
                    "results": eval_results,
                    "checkpoint_path": best_checkpoint_path,
                }

            self.after_evaluation(
                iteration,
                total_iterations,
                eval_results,
                score,
                is_best,
            )
            if is_best:
                self.save_checkpoint(
                    self.best_checkpoint_name,
                    iteration,
                    self.best_score,
                    self.best_record,
                    extra_state={"last_eval_results": eval_results},
                )
            self.save_checkpoint(
                self.latest_checkpoint_name,
                iteration,
                self.best_score,
                self.best_record,
                extra_state={"last_eval_results": eval_results},
            )
            if self.save_iteration_checkpoints:
                self.save_checkpoint(
                    f"iter_{iteration}.pth",
                    iteration,
                    self.best_score,
                    self.best_record,
                    extra_state={"last_eval_results": eval_results},
                )
        finally:
            self.model.train()

        self.after_evaluation_cycle(iteration, total_iterations, eval_results)
        return eval_results

    def _recover_pending_evaluation(self, total_iterations):
        pending_iteration = self.pending_evaluation_iteration()
        if pending_iteration is None:
            return False
        pending_iteration = int(pending_iteration)
        if pending_iteration != int(self.start_iteration):
            raise RuntimeError(
                "Pending validation iteration must equal the resumed completed "
                f"iteration: {pending_iteration} != {self.start_iteration}."
            )
        if pending_iteration < 0 or pending_iteration > total_iterations:
            raise RuntimeError(
                f"Pending validation iteration {pending_iteration} is outside "
                f"the configured training budget 0..{total_iterations}."
            )
        if not self.evaluation_due(pending_iteration, total_iterations):
            raise RuntimeError(
                f"Checkpoint requests validation at iteration {pending_iteration}, "
                "but that iteration is not a configured validation point."
            )
        if not self.eval_loaders:
            raise RuntimeError(
                "Checkpoint requests pending validation, but no evaluation "
                "loader is configured."
            )
        self.emit_log(
            f"Recovering pending validation at completed iteration "
            f"{pending_iteration}/{total_iterations} before training resumes."
        )
        self.current_iteration = pending_iteration
        self._run_evaluation(pending_iteration, total_iterations)
        return True

    def training(self):
        if self.device.type == "cuda":
            torch.cuda.empty_cache()

        total_iterations = self.total_iterations
        if self.start_iteration > total_iterations:
            raise ValueError(
                f"Resume iteration {self.start_iteration} exceeds the configured "
                f"training budget {total_iterations}."
            )

        self.on_training_start(total_iterations)
        self._recover_pending_evaluation(total_iterations)

        if self.start_iteration >= total_iterations:
            self.emit_log(
                f"Training is already complete at iteration {self.start_iteration}/{total_iterations}."
            )
            self.on_training_end(total_iterations)
            if self.best_record is not None:
                self.emit_log(self.format_best_result(self.best_record))
            return

        steps_per_data_epoch = len(self.train_loader)
        if steps_per_data_epoch <= 0:
            raise ValueError("The training DataLoader must contain at least one batch.")

        self.model.train()
        progress = None
        if self.use_progress_bar:
            progress = tqdm(
                total=total_iterations,
                initial=min(self.start_iteration, total_iterations),
                dynamic_ncols=True,
                leave=False,
            )

        applied_offset = int(
            getattr(self.train_loader, "nric_iteration_offset", 0) or 0
        )
        if applied_offset:
            if applied_offset != self.start_iteration:
                raise RuntimeError(
                    "DataLoader resume offset does not match checkpoint iteration: "
                    f"{applied_offset} != {self.start_iteration}"
                )
            data_epoch, batch_offset = 0, 0
        else:
            data_epoch, batch_offset = divmod(
                self.start_iteration, steps_per_data_epoch
            )
        while self.current_iteration < total_iterations:
            self.on_data_epoch_start(data_epoch)
            data_iterator = iter(self.train_loader)

            # Resume directly at the current data epoch and discard at most
            # one epoch's prefix, instead of replaying every completed update.
            for _ in range(batch_offset):
                try:
                    next(data_iterator)
                except StopIteration as exc:  # pragma: no cover - defensive loader contract
                    raise RuntimeError(
                        "The training DataLoader ended before its reported length."
                    ) from exc

            for batch_index, batch in enumerate(data_iterator, start=batch_offset):
                iteration = self.current_iteration + 1
                if iteration > total_iterations:
                    break

                self.current_iteration = iteration
                self.optimizer.zero_grad(set_to_none=True)
                step_output = self.train_step(batch)
                if progress is not None:
                    progress.update(1)
                if step_output is None:
                    continue

                loss = step_output["loss"]
                observation = fp32_optimizer_step(
                    self.optimizer,
                    loss,
                    before_step=lambda: self.before_optimizer_step(
                        iteration,
                        total_iterations,
                        step_output,
                    ),
                )
                self.after_optimizer_step(
                    iteration,
                    total_iterations,
                    step_output,
                    observation,
                )
                self.after_train_step(iteration, total_iterations, step_output, observation)

                if self.log_interval > 0 and iteration % self.log_interval == 0:
                    log_items = self._materialize_train_log_items(
                        step_output.get("log_items", {})
                    )
                    self.emit_log(self.format_train_log(iteration, total_iterations, log_items))

                self.periodic_iteration(iteration, total_iterations)

                if self.evaluation_due(iteration, total_iterations):
                    self._run_evaluation(iteration, total_iterations)

            data_epoch += 1
            batch_offset = 0

        if progress is not None:
            progress.close()
        self.on_training_end(total_iterations)
        if self.best_record is not None:
            self.emit_log(self.format_best_result(self.best_record))
        else:
            self.emit_log("Training finished without producing an evaluated best checkpoint.")


__all__ = [
    "NRICEngine",
    "build_adamw_optimizer",
    "fp32_optimizer_step",
]
