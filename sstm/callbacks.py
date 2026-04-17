from types import SimpleNamespace
import numpy as np
import lightning as L
from lightning.pytorch.callbacks import EarlyStopping


class WarmupAwareEarlyStopping(EarlyStopping):
    """EarlyStopping que ignora as épocas de warmup do SAE.

    Durante o warmup (epoch < sae_warmup_epochs) a métrica monitorada
    reflete apenas o sae_loss, não o objetivo principal. Resetar o
    contador após o warmup evita paradas prematuras.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._warmup_done = False

    def on_validation_end(self, trainer, pl_module):
        warmup_epochs = getattr(pl_module, "sae_warmup_epochs", 0)
        in_warmup = pl_module.current_epoch < warmup_epochs

        if in_warmup:
            return  # não avalia early stop durante warmup

        if not self._warmup_done and warmup_epochs > 0:
            # primeira época após warmup: reseta estado acumulado
            self.wait_count = 0
            self.stopped_epoch = 0
            self.best_score = None
            self._warmup_done = True

        super().on_validation_end(trainer, pl_module)


class PrintMetrics(L.Callback):
    """Imprime todos os losses e métricas ao final de cada época."""

    def on_train_epoch_end(self, trainer, pl_module):
        metrics = trainer.callback_metrics
        epoch = pl_module.current_epoch
        parts = [f"Epoch {epoch:4d}"]
        for key in ("train_loss", "train_kl_loss", "train_rl_loss",
                    "train_label_loss", "train_sae_loss", "train_acc",
                    "val_loss", "val_kl_loss", "val_rl_loss",
                    "val_label_loss", "val_sae_loss", "val_acc", "val_align_loss", "train_align_loss"):
            if key in metrics:
                parts.append(f"{key}={metrics[key]:.4f}")
        print("  |  ".join(parts))

class BetaCallBack(L.Callback):
    """Lightning callback to print the beta parameter of the NTM model at the end of each epoch."""
    
    def on_train_epoch_end(self, trainer, pl_module):
        if not hasattr(pl_module, "delta_model"):
            return
        
        model = pl_module.delta_model
        if not hasattr(model, "eta_bn_prop"):
            return
        
        beta = model.eta_bn_prop
        if beta > 0:
                beta -= 1.0 / float(0.75 * trainer.max_epochs)
                if beta < 0:
                    beta = 0.0
        model.eta_bn_prop = beta                    
        #print(f"Epoch {pl_module.current_epoch}: eta_bn_prop = {beta}")


class SAETopicCorrelationCallback(L.Callback):
    """Correlação de Pearson entre neurônios SAE e distribuições de tópicos.

    Ao final de cada `every_n_epochs` épocas de validação, imprime a matriz de
    correlação e loga o valor médio da correlação máxima por neurônio.
    """

    def __init__(self, every_n_epochs: int = 10, top_k: int = 3, dirpath: str = "topics"):
        self.every_n_epochs = max(1, every_n_epochs)
        self.top_k = top_k
        self.dirpath = dirpath

    def _save_correlation(self, corr, activation_freq, epoch: int, filename: str):
        import json, os
        dead_threshold = 0.0
        data = {
            "epoch": epoch,
            "mean_max_abs_corr": float(np.abs(corr).max(axis=1).mean()),
            "dead_neuron_count": int((activation_freq == dead_threshold).sum()),
            "neurons": {},
        }
        for neuron_idx in range(corr.shape[0]):
            top_topics = np.argsort(np.abs(corr[neuron_idx]))[::-1][: self.top_k]
            data["neurons"][str(neuron_idx)] = {
                "activation_freq": round(float(activation_freq[neuron_idx]), 4),
                "top_topics": {
                    f"topic_{t}": round(float(corr[neuron_idx, t]), 4)
                    for t in top_topics
                },
            }
        os.makedirs(self.dirpath, exist_ok=True)
        path = os.path.join(self.dirpath, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"SAE-topic correlation saved to {path}")
        return data["mean_max_abs_corr"]

    def on_validation_epoch_end(self, trainer, pl_module):
        if not getattr(pl_module, "use_sae", False):
            return
        if (pl_module.current_epoch + 1) % self.every_n_epochs != 0:
            pl_module._sae_acts_buf.clear()
            pl_module._theta_buf.clear()
            return

        corr, freq = pl_module.compute_sae_topic_correlation()
        if corr is None:
            return

        epoch = pl_module.current_epoch
        mean_max_corr = self._save_correlation(corr, freq, epoch, f"sae_corr_epoch_{epoch:04d}.json")
        pl_module.log("val_sae_topic_max_corr", mean_max_corr, prog_bar=False)

    def on_train_end(self, trainer, pl_module):
        if not getattr(pl_module, "use_sae", False):
            return
        corr, freq = pl_module.compute_sae_topic_correlation()
        if corr is None:
            return
        self._save_correlation(corr, freq, pl_module.current_epoch, "sae_corr_final.json")


class ExperimentSummaryCallback(L.Callback):
    """Saves a JSON with hyperparameters + all train/val/test metrics after testing.

    Output: {dirpath}/experiment_summary.json
    """

    def __init__(self, dirpath: str = "results", filename: str = "experiment_summary"):
        self.dirpath = dirpath
        self.filename = filename

    def on_test_end(self, trainer, pl_module):
        import json, os, time

        metrics = {
            k: round(float(v), 6)
            for k, v in trainer.callback_metrics.items()
        }

        dead_count = None
        if getattr(pl_module, "use_sae", False):
            sae = pl_module.sae
            dead_count = int(
                (sae.steps_since_activation > sae.dead_neuron_threshold_steps).sum()
            )

        summary = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "hparams": dict(pl_module.hparams),
            "metrics": metrics,
            "sae_dead_neurons": dead_count,
        }

        os.makedirs(self.dirpath, exist_ok=True)
        path = os.path.join(self.dirpath, f"{self.filename}.json")
        with open(path, "w") as f:
            json.dump(summary, f, indent=2, default=str)
        print(f"\nExperiment summary saved to {path}")


class SaveFinalCheckpoint(L.Callback):
    """Salva o checkpoint completo ao final do treino.

    Permite recarregar o modelo depois com:
        model = PrefModule.load_from_checkpoint(path)
    """

    def __init__(self, dirpath: str = "checkpoints", filename: str = "final"):
        self.dirpath = dirpath
        self.filename = filename

    def on_train_end(self, trainer, pl_module):
        import os
        os.makedirs(self.dirpath, exist_ok=True)
        path = os.path.join(self.dirpath, f"{self.filename}.ckpt")
        trainer.save_checkpoint(path)
        print(f"\nFinal checkpoint saved to: {path}")


class PrintNTMTopics(L.Callback):
    """Saves NTM topics to a JSON file every N epochs.

    Output path: {dirpath}/topics_epoch_{epoch:04d}.json
    Final topics are also saved as topics_final.json at the end of training.
    """

    def __init__(self, vocab, n_pos: int = 10, n_neg: int = 5, sparsity_threshold: float = 1e-5,
                 every_n_epochs: int = 5, print_bg: bool = False, dirpath: str = "topics"):
        self.vocab = vocab
        self.n_pos = n_pos
        self.n_neg = n_neg
        self.sparsity_threshold = sparsity_threshold
        self.every_n_epochs = max(1, every_n_epochs)
        self.print_bg = print_bg
        self.dirpath = dirpath

    def _collect_topics(self, model) -> dict:
        if not hasattr(model, "get_topics"):
            return {}
        data = {"epoch": model.current_epoch}
        topics = model.get_topics(k=self.n_pos)
        if topics is not None:
            data["topics"] = {str(k): v for k, v in topics.items()}
        by_label = model.get_topics_by_label(k=self.n_pos)
        if by_label is not None:
            data["topics_by_label"] = by_label
        by_pc = model.get_topics_by_pc(k=self.n_pos)
        if by_pc is not None:
            data["topics_by_sae_feature"] = {str(k): v for k, v in by_pc.items()}
        return data

    def _save(self, data: dict, filename: str):
        import json, os
        os.makedirs(self.dirpath, exist_ok=True)
        path = os.path.join(self.dirpath, filename)
        with open(path, "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"Topics saved to {path}")

    def on_train_epoch_end(self, trainer, pl_module):
        if (int(pl_module.current_epoch) + 1) % self.every_n_epochs != 0:
            return
        if not hasattr(pl_module, "vocab"):
            pl_module.vocab = self.vocab
            if pl_module.add_neuro_words:
                for i in range(pl_module.sae_M):
                    pl_module.vocab.append(f"neuro_{i}")
        data = self._collect_topics(pl_module)
        self._save(data, f"topics_epoch_{pl_module.current_epoch:04d}.json")

    def on_train_end(self, trainer, pl_module):
        if not hasattr(pl_module, "vocab"):
            pl_module.vocab = self.vocab
        data = self._collect_topics(pl_module)
        self._save(data, "topics_final.json")


