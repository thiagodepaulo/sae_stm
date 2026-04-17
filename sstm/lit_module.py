import argparse
from collections import defaultdict
from configs import DatasetConfig
import numpy as np
import torch
from torch.utils.data import DataLoader
import lightning as L
from my_dataset import create_torch_dataset
from my_dataset import load_vocab
from ntm import Encoder
from ntm import Decoder
import torch.nn as nn
from mlp import MLP
from sae import SparseAutoencoder

class PrefModule(L.LightningModule):

    def __init__(self,
                 input_size,
                 n_components,
                 emb_size,
                 output_size,
                 hidden_sizes,
                 activation='softplus',
                 dropout=0.2,
                 label_size=0,
                 model_type="prodLDA",
                 learning_priors=True,
                 lr = 1e-3,
                 scheduler=None,
                 sae_M=34,
                 sae_K=4,
                 add_neuro_words=False,
                 sae_warmup_epochs=0,
                 sae_warmup_lr=1e-4,
                 encoder_input_mode='concat',
                 lbda_label=100.0,
                 lbda_sae=1.0,
                 lbda_align=0.0,
                 kl_annealing_epochs=50,
                 use_sae = True,
                 mlp_hidden_sizes=None,
                 mlp_dropout=None,
                 ):
        super().__init__()
        self.n_components = n_components
        self.emb_size =  emb_size
        self.output_size = output_size
        self.hidden_sizes = hidden_sizes
        self.activation = activation
        self.dropout = dropout
        self.label_size = label_size
        self.model_type = model_type
        self.learning_priors = learning_priors
        self.lr = lr
        self.scheduler = scheduler
        self.sae_M = sae_M
        self.sae_K = sae_K
        self.sae_warmup_epochs = sae_warmup_epochs
        self.sae_warmup_lr = sae_warmup_lr
        self.add_neuro_words = add_neuro_words
        self.encoder_input_mode = encoder_input_mode
        self.lbda_label = lbda_label
        self.lbda_sae = lbda_sae
        self.lbda_align = lbda_align
        self.kl_annealing_epochs = kl_annealing_epochs
        
        self.use_sae = use_sae
        self.mlp_hidden_sizes = mlp_hidden_sizes if mlp_hidden_sizes is not None else hidden_sizes
        self.mlp_dropout = mlp_dropout if mlp_dropout is not None else dropout

        _valid_modes = ('diff', 'diff_mean', 'concat')
        if encoder_input_mode not in _valid_modes:
            raise ValueError(f"encoder_input_mode must be one of {_valid_modes}, got '{encoder_input_mode}'")

        # 'diff' usa apenas (x_a - x_b) → emb_size
        # 'diff_mean' e 'concat' usam dois vetores concatenados → 2 * emb_size
        enc_emb_size = emb_size if encoder_input_mode == 'diff' else 2 * emb_size

        self.input_size = input_size + (self.sae_M if self.add_neuro_words else 0)

        self.lbda_stm = 1

        _pc_size = sae_M if use_sae else 0

        self.sae = SparseAutoencoder(2 * self.emb_size, sae_M, sae_K, prefix_lengths=[8, sae_M])

        self.encoder = Encoder(
            self.input_size,
            enc_emb_size,
            self.output_size,
            self.hidden_sizes,
            activation=self.activation,
            dropout=self.dropout,
            label_size=0,
            n_prior_covars=_pc_size,
            )
        self.decoder = Decoder(
            self.input_size,
            n_components=self.n_components,
            model_type=self.model_type,
            hidden_sizes=self.hidden_sizes,
            activation=self.activation,
            dropout=self.dropout,
            learn_priors=self.learning_priors,
            label_size=self.label_size,
            n_prior_covars=_pc_size,
            )
        
        self.mlp = MLP(
            input_dim=self.n_components,
            hidden_dims=self.mlp_hidden_sizes,
            output_dim=self.label_size,
            dropout=self.mlp_dropout,
            activation="gelu"
        )

        self.criterion = nn.BCEWithLogitsLoss()

        self._sae_acts_buf: list = []
        self._theta_buf: list = []

        self.save_hyperparameters()
                    
    
    def forward(self, batch, labels=None):
        x_stm = batch['x_stm']

        if self.use_sae:
            x_sae = batch['x_sae']
            recon, info = self.sae(x_sae)
            pc_act = info['pc_activations']
            __, topk_idx = torch.topk(pc_act, self.sae_K, dim=1)
            PC = torch.zeros_like(pc_act).scatter_(1, topk_idx, 1.0)
        else:
            PC = None
            info = {}
            recon = None

        posterior_mu, posterior_log_sigma = self.encoder(None, x_stm, labels=None, PC=PC)
        out = self.decoder(posterior_mu, posterior_log_sigma, PC=PC)

        if self.use_sae:
            out.update(info)
            out['recon_sae'] = recon
            out['pc_activations'] = info['pc_activations']
        return out
    
    def calculate_stm_loss(self, x_bow, word_dists, prior_mean, prior_variance, posterior_mean, posterior_variance, posterior_log_variance, theta=None):
        
        var_division = torch.sum(posterior_variance / prior_variance, dim=1)
        diff = posterior_mean - prior_mean
        diff_term = torch.sum(diff * diff / prior_variance, dim=1)
        logvar_det_division = prior_variance.log().sum(dim=-1) - posterior_log_variance.sum(dim=1)
        KL = 0.5 * (var_division + diff_term - self.n_components + logvar_det_division)        
        RL = -torch.sum(x_bow * torch.log(word_dists + 1e-10), dim=1)
                
        return KL, RL    
    
    def on_train_start(self):
        """Inicializa o SAE com estatísticas dos dados (input_bias = mediana)."""
        if not self.use_sae:
            return
        loader = self.trainer.train_dataloader
        samples = []
        for batch in loader:
            x_a = batch['response_a_emb'].to(self.device)
            x_b = batch['response_b_emb'].to(self.device)
            samples.append(torch.cat((x_a - x_b, x_b - x_a), dim=1))
            if len(samples) >= 8:
                break
        data_sample = torch.cat(samples, dim=0)
        self.sae._init_weights(data_sample)

    def _is_warmup(self) -> bool:
        return self.sae_warmup_epochs > 0 and self.current_epoch < self.sae_warmup_epochs

    def _kl_weight(self) -> float:
        """Cresce linearmente de 0 → 1 ao longo de kl_annealing_epochs após o warmup."""
        if self.kl_annealing_epochs <= 0:
            return 1.0
        epoch_after_warmup = self.current_epoch - self.sae_warmup_epochs
        return float(min(epoch_after_warmup / self.kl_annealing_epochs, 1.0))

    def _step(self, batch, split):
        x_a = batch['response_a_emb']
        x_b = batch['response_b_emb']
        batch_size = x_a.shape[0]

        if self.use_sae:
            x_sae = torch.cat((x_a - x_b, x_b - x_a), dim=1)
            batch['x_sae'] = x_sae

            if self._is_warmup():
                recon, info = self.sae(x_sae)
                loss = self.sae.compute_loss(x_sae, recon, info)
                self.log(f"{split}_sae_loss", loss.item(), prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)
                self.log(f"{split}_loss", loss.item(), prog_bar=True, on_epoch=True, on_step=False, batch_size=batch_size)
                return loss

        if self.encoder_input_mode == 'diff':
            x_stm = x_a - x_b
        elif self.encoder_input_mode == 'diff_mean':
            x_stm = torch.cat((x_a - x_b, (x_a + x_b) / 2), dim=1)
        else:  # concat
            x_stm = torch.cat((x_a, x_b), dim=1)
        batch['x_stm'] = x_stm

        out = self(batch)

        cat_bow = torch.clamp(batch['response_a_bow'] - batch['response_b_bow'], min=0)
        if self.add_neuro_words and self.use_sae:
            pc_act = out['pc_activations']
            topk_vals, topk_idx = torch.topk(pc_act, self.sae_K, dim=1)
            pc_act = torch.zeros_like(pc_act).scatter_(1, topk_idx, topk_vals)
            bow_sum  = cat_bow.sum(dim=1, keepdim=True).clamp(min=1)
            neur_sum = pc_act.sum(dim=1, keepdim=True).clamp(min=1e-8)
            pc_act_scaled = pc_act * (bow_sum / neur_sum)
            diff_bow = torch.cat((cat_bow, pc_act_scaled), dim=1)
        else:
            diff_bow = cat_bow

        (kl_loss, rl_loss) = self.calculate_stm_loss(
            diff_bow,
            word_dists=out['word_dist'],
            prior_mean=out['prior_mean'],
            prior_variance=out['prior_variance'],
            posterior_mean=out['posterior_mu'],
            posterior_variance=out['posterior_sigma'],
            posterior_log_variance=out['posterior_log_sigma'],
            theta=out['theta']
        )

        sae_loss = self.sae.compute_loss(x_sae, out['recon_sae'], out) * self.lbda_sae if self.use_sae else 0.0

        # alignment loss (JSD) — alinha prior_covar_weights(PC) com theta
        if self.use_sae and self.lbda_align > 0.0:
            p = out['theta'].detach()
            q = nn.functional.softmax(
                self.decoder.prior_covar_weights(out['pc_activations']), dim=1
            )
            m = 0.5 * (p + q)
            align_loss = 0.5 * (
                nn.functional.kl_div(m.log(), p, reduction='batchmean') +
                nn.functional.kl_div(m.log(), q, reduction='batchmean')
            )
        else:
            align_loss = torch.tensor(0.0, device=self.device)

        # label loss — usa MLP sobre theta para maior capacidade
        target_labels = batch["label"].float().unsqueeze(1)
        estimated_labels = self.mlp(out['theta'])
        label_loss = self.criterion(estimated_labels, target_labels)
        preds = (torch.sigmoid(estimated_labels) > 0.5).long().squeeze(-1)
        acc = (preds == target_labels.squeeze(-1)).float().mean()

        kl_w = self._kl_weight()
        loss = (self.lbda_stm * (kl_w * kl_loss.mean() + rl_loss.mean())
                + self.lbda_label * label_loss
                + sae_loss
                + self.lbda_align * align_loss)

        log = {
            'kl_loss': kl_loss.mean().item(),
            'rl_loss': rl_loss.mean().item(),
            'loss': loss.item(),
            'label_loss': label_loss.mean().item(),
            'sae_loss': sae_loss.mean().item() if hasattr(sae_loss, 'mean') else float(sae_loss),
            'align_loss': align_loss.item(),
            'acc': acc.item()
        }

        if split == "val" and self.use_sae:
            self._sae_acts_buf.append(out['pc_activations'].detach().cpu())
            self._theta_buf.append(out['theta'].detach().cpu())

        self._log_split(split, log, batch_size)
                
        return loss
    
    
    def training_step(self, batch):
        return self._step(batch, split="train")

    def validation_step(self, batch):
        return self._step(batch, split="val")

    def test_step(self, batch, batch_idx=0, dataloader_idx=0):
        return self._step(batch, split="test")
    
    def on_before_optimizer_step(self, optimizer):
        self.sae._adjust_decoder_grad()
        clip_grad = getattr(self.sae, "clip_grad", None)
        if clip_grad:
            torch.nn.utils.clip_grad_norm_(self.sae.parameters(), clip_grad)
            
    def optimizer_step(self, epoch, batch_idx, optimizer, optimizer_closure=None):
        optimizer.step(closure=optimizer_closure)
        self.sae._normalize_decoder()
    
    def _log_split(self, split, log, batch_size):
        self.log(f"{split}_kl_loss", log['kl_loss'], prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_rl_loss", log['rl_loss'], prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_loss", log['loss'], prog_bar=True, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_label_loss", log['label_loss'], prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_sae_loss", log['sae_loss'], prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_acc", log['acc'], prog_bar=True, on_epoch=True, on_step=False, batch_size=batch_size)
        self.log(f"{split}_align_loss", log['align_loss'], prog_bar=False, on_epoch=True, on_step=False, batch_size=batch_size)

    def configure_optimizers(self):
        if self.sae_warmup_epochs > 0:
            sae_params = list(self.sae.parameters())
            other_params = [p for n, p in self.named_parameters() if not n.startswith('sae.')]
            opt = torch.optim.AdamW([
                {"params": sae_params,   "lr": self.sae_warmup_lr},
                {"params": other_params, "lr": self.lr},
            ])
            main_lr = self.lr
            warmup_lr = self.sae_warmup_lr
            warmup_epochs = self.sae_warmup_epochs

            def sae_lambda(epoch: int) -> float:
                return 1.0 if epoch < warmup_epochs else main_lr / warmup_lr

            def rest_lambda(epoch: int) -> float:
                return 0.0 if epoch < warmup_epochs else 1.0

            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=[sae_lambda, rest_lambda])
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "epoch"}}

        opt = torch.optim.AdamW(
            self.parameters(),
            lr=self.lr,
        )

        sched_name = str(self.scheduler).lower()
        if sched_name == "none":
            return opt
        
        if sched_name == "cosine":
            # Uses total training steps from Trainer (works well with Lightning)
            # Optionally do warmup manually via LambdaLR.
            total_steps = self.trainer.estimated_stepping_batches

            warmup_steps = getattr(self.hparams, "warmup_steps", -1)
            if warmup_steps < 0:
                warmup_steps = int(0.05 * total_steps)  # 5% warmup
            self.hparams.warmup_steps = warmup_steps
            def lr_lambda(step: int):
                if self.hparams.warmup_steps > 0 and step < self.hparams.warmup_steps:
                    return float(step) / float(max(1, self.hparams.warmup_steps))
                progress = (step - self.hparams.warmup_steps) / float(max(1, total_steps - self.hparams.warmup_steps))
                progress = min(max(progress, 0.0), 1.0)
                # cosine from 1 -> min_lr/lr
                cos = 0.5 * (1.0 + torch.cos(torch.tensor(progress * 3.1415926535))).item()
                min_ratio = float(self.hparams.min_lr) / float(self.hparams.learning_rate)
                return min_ratio + (1.0 - min_ratio) * cos

            sch = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=lr_lambda)
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

        if sched_name == "onecycle":
            max_lr = float(self.hparams.max_lr) if self.hparams.max_lr is not None else float(self.hparams.learning_rate)
            sch = torch.optim.lr_scheduler.OneCycleLR(
                opt,
                max_lr=max_lr,
                total_steps=self.trainer.estimated_stepping_batches,
            )
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "interval": "step"}}

        if sched_name == "reduce_on_plateau":
            sch = torch.optim.lr_scheduler.ReduceLROnPlateau(
                opt,
                mode="min",
                factor=float(self.hparams.plateau_factor),
                patience=int(self.hparams.plateau_patience),
            )
            return {"optimizer": opt, "lr_scheduler": {"scheduler": sch, "monitor": "val_loss"}}

        raise ValueError(f"Unknown scheduler: {self.hparams.scheduler}")
    
    def get_topics(self, k=10):
        if not hasattr(self, "vocab"):
            return None
        component_dists = self.decoder.topic_word_matrix
        if component_dists is None:
            return None
        topics = defaultdict(list)
        for i in range(self.n_components):
            _, idxs = torch.topk(component_dists[i], k)
            component_words = [self.vocab[idx] for idx in idxs.cpu().numpy()]
            topics[i] = component_words
        return topics

    def get_topics_by_label(self, k=10):
        """Top-k palavras por rótulo via distribuição de palavras ponderada pelos pesos do MLP."""
        if not hasattr(self, "vocab") or self.decoder.topic_word_matrix is None:
            return None

        # Produto de todas as camadas lineares do MLP → (1, n_components)
        W = None
        for module in self.mlp.net:
            if isinstance(module, nn.Linear):
                W = module.weight.detach() if W is None else module.weight.detach() @ W
        if W is None:
            return None
        scores = W[0]  # (n_components,) — score de cada tópico para label=1

        beta = self.decoder.topic_word_matrix.detach()  # (n_components, vocab_size)

        # Distribui o peso dos tópicos por rótulo e projeta nas palavras
        pos_w = torch.softmax(scores.clamp(min=0), dim=0)   # pesos dos tópicos → label=1
        neg_w = torch.softmax((-scores).clamp(min=0), dim=0)  # pesos dos tópicos → label=0

        word_scores_1 = pos_w @ beta   # (vocab_size,)
        word_scores_0 = neg_w @ beta   # (vocab_size,)

        _, idx1 = torch.topk(word_scores_1, k)
        _, idx0 = torch.topk(word_scores_0, k)

        return {
            "label_1": [self.vocab[i] for i in idx1.cpu().numpy()],
            "label_0": [self.vocab[i] for i in idx0.cpu().numpy()],
        }

    def get_topics_by_pc(self, k=10, top_features=5):
        """Top-k palavras por feature SAE via distribuição de tópicos induzida pelo prior.

        Para cada feature SAE selecionada, aplica prior_covar_weights a um vetor
        one-hot dessa feature e normaliza via softmax — reproduzindo a mesma
        normalização usada no alignment loss (JSD).
        """
        if not hasattr(self, "vocab") or self.decoder.topic_word_matrix is None:
            return None
        if self.decoder.n_prior_covars == 0:
            return None

        W = self.decoder.prior_covar_weights.weight.detach()  # (n_components, sae_M)
        beta = self.decoder.topic_word_matrix.detach()         # (n_components, vocab_size)

        # Seleciona as top_features com maior influência média sobre os tópicos
        feature_influence = W.abs().mean(dim=0)  # (sae_M,)
        _, top_feat_idxs = torch.topk(feature_influence, top_features)

        result = {}
        for fi in top_feat_idxs.cpu().numpy():
            one_hot = torch.zeros(W.shape[1], device=W.device)
            one_hot[fi] = 1.0
            topic_scores = W @ one_hot                          # (n_components,)
            feat_w = torch.softmax(topic_scores, dim=0)         # distribuição sobre tópicos
            word_scores = feat_w @ beta                         # (vocab_size,)
            _, widxs = torch.topk(word_scores, k)
            result[int(fi)] = [self.vocab[i] for i in widxs.cpu().numpy()]
        return result

    def compute_sae_topic_correlation(self):
        """Correlação de Pearson entre ativações SAE e distribuições de tópicos.

        Retorna (corr, activation_freq) onde:
          corr: (sae_M, n_components) — correlação de Pearson
          activation_freq: (sae_M,) — fração de amostras em que cada neurônio disparou
        Limpa os buffers ao final.
        """
        if not self._sae_acts_buf:
            return None, None
        acts = torch.cat(self._sae_acts_buf, dim=0).numpy()   # (N, sae_M)
        theta = torch.cat(self._theta_buf, dim=0).numpy()      # (N, n_components)
        self._sae_acts_buf.clear()
        self._theta_buf.clear()

        combined = np.concatenate([acts.T, theta.T], axis=0)
        corr_full = np.corrcoef(combined)
        M = self.sae_M
        corr = corr_full[:M, M:]                               # (sae_M, n_components)
        activation_freq = (acts != 0).mean(axis=0)             # (sae_M,)
        return corr, activation_freq


class PrefDataModule(L.LightningDataModule):
    
    def __init__(self, dts_config: DatasetConfig, batch_size=32, num_workers=2):
        super().__init__()
        self.dts_config = dts_config
        self.batch_size = batch_size
        self.num_workers = num_workers

    def setup(self, stage: str):
        dts = create_torch_dataset(self.dts_config)
        self.train_dataset = dts['train']
        self.test_seen_dataset = dts['test']
        self.val_dataset = None
        if 'dev' in dts.keys():
            self.val_dataset = dts['dev']        
        self.test_unseen_dataset = None
        if 'test_unseen' in dts.keys():
            self.test_unseen_dataset = dts['test_unseen']             
        
        self.dts_config.vocab = load_vocab(self.dts_config)
        print(f"Loaded vocab with {len(self.dts_config.vocab)} tokens for NTM model")
        
        self.dts_config.vocab_size = len(self.dts_config.vocab)

        if hasattr(dts['train'], 'n_features'):
            self.dts_config.n_features = dts['train'].n_features
            self.dts_config.feature_columns = dts['train'].feature_columns
    
    def train_dataloader(self):
        return DataLoader(self.train_dataset, batch_size=self.batch_size, shuffle=True, num_workers=self.num_workers)
    
    def val_dataloader(self):
        if self.val_dataset is None:
            return DataLoader(self.test_seen_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
        return DataLoader(self.val_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)
    
    def test_dataloader(self):
        test_loaders = [DataLoader(self.test_seen_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers)]
        if self.test_unseen_dataset is not None:
            test_loaders.append(DataLoader(self.test_unseen_dataset, batch_size=self.batch_size, shuffle=False, num_workers=self.num_workers))
        return test_loaders
        
