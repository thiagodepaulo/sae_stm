import sys
import argparse
from torch.utils.data import Dataset, DataLoader
import lightning as L
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import TensorBoardLogger
import time

from utils import load_config, load_dataset_config
from configs import TrainerConfig, NTMConfig
from lit_module import PrefDataModule, PrefModule
from callbacks import PrintNTMTopics, PrintMetrics, WarmupAwareEarlyStopping, SAETopicCorrelationCallback, SaveFinalCheckpoint, ExperimentSummaryCallback
    
def main(args):
    parser = argparse.ArgumentParser(description="Train a model")        
    parser.add_argument("--dts_config", type=str, default='./data_configs.yaml', help="Dataset Config file name")
    parser.add_argument("--exp_config", type=str, default='./exp_configs.yaml', help="YAML config file")
    args = parser.parse_args()                        
            
    config_dict = load_config(args.exp_config)
    trainer_config = TrainerConfig(**config_dict["trainer"])   
    model_config = NTMConfig(**config_dict["ntm"] )

    if trainer_config.seed is not None:
        L.seed_everything(trainer_config.seed, workers=True)
    
    dts_config = load_dataset_config(args.dts_config, trainer_config.dts_name)
    print(f"Loaded dataset config for {trainer_config.dts_name}: {dts_config}")    
    
    logger = TensorBoardLogger(
        save_dir=trainer_config.log_dir,
        name=f"{trainer_config.exp_name}_{trainer_config.model_name}_{trainer_config.dts_name}",
        version=f"{trainer_config.exp_version}_{int(time.time())}"
    )
        
    data_module = PrefDataModule(dts_config)    
    data_module.setup('fit')  # Ensure datasets are loaded before creating the model, in case vocab is needed for NTM            
    
    # Set vocab size in model config after loading dataset
    model_config.vocab_size = dts_config.vocab_size  
    print(f"Model vocab size set to {model_config.vocab_size} based on dataset config")
    
    model = PrefModule(
        model_config.vocab_size, 
        model_config.n_topics, 
        model_config.n_context_emb, 
        model_config.output_size, 
        model_config.hidden_sizes, 
        activation=model_config.activation, 
        dropout=model_config.dropout, 
        label_size=model_config.n_labels,
        model_type=model_config.model_type,
        learning_priors=model_config.learning_priors,
        lr = trainer_config.learning_rate,
        scheduler=trainer_config.scheduler,
        sae_M=model_config.sae_M,
        sae_K=model_config.sae_K,
        sae_warmup_epochs=model_config.sae_warmup_epochs,
        sae_warmup_lr=model_config.sae_warmup_lr,
        encoder_input_mode=model_config.encoder_input_mode,
        lbda_label=model_config.lbda_label,
        lbda_sae=model_config.lbda_sae,
        lbda_align=model_config.lbda_align,
        kl_annealing_epochs=model_config.kl_annealing_epochs,
        add_neuro_words=False,
        use_sae=model_config.use_sae,
        mlp_hidden_sizes=model_config.mlp_hidden_sizes,
        mlp_dropout=model_config.mlp_dropout,
    )
        
    callbacks = create_callbacks(trainer_config, vocab=dts_config.vocab)
    
    trainer = L.Trainer(
        max_epochs=trainer_config.max_epochs,
        logger=logger,
        callbacks=callbacks
    ) 
    trainer.fit(model, datamodule=data_module)
        
    trainer.test(model, datamodule=data_module)


def create_callbacks(trainer_config, vocab=None):
    results_dir = f"results/{trainer_config.exp_name}_{trainer_config.dts_name}"
    callbacks = [
        PrintMetrics(),
        SaveFinalCheckpoint(
            dirpath=getattr(trainer_config, "checkpoint_dir", "checkpoints"),
            filename=f"{trainer_config.exp_name}_{trainer_config.dts_name}_final",
        ),
        ExperimentSummaryCallback(dirpath=results_dir),
    ]
    if trainer_config.model_name == 'ntm' and trainer_config.print_topics and vocab is not None:
        print(f"Adding PrintNTMTopics callback with vocab size {len(vocab)} and print frequency {trainer_config.print_topics_every_n_epochs} epochs")
        callbacks.append(PrintNTMTopics(vocab=vocab, every_n_epochs=trainer_config.print_topics_every_n_epochs, dirpath=results_dir))

    if getattr(trainer_config, "sae_topic_corr", True):
        callbacks.append(SAETopicCorrelationCallback(
            every_n_epochs=getattr(trainer_config, "sae_topic_corr_every_n_epochs", 10),
            top_k=getattr(trainer_config, "sae_topic_corr_top_k", 3),
            dirpath=results_dir,
        ))

    if trainer_config.early_stopping:
        print(f"Adding EarlyStopping callback monitoring {trainer_config.early_stopping_metric} with patience {trainer_config.patience} and mode {trainer_config.early_stopping_mode}")
        early_stop = WarmupAwareEarlyStopping(
            monitor=trainer_config.early_stopping_metric,
            patience=trainer_config.patience,
            mode=trainer_config.early_stopping_mode,
        )    
        callbacks.append(early_stop)
    
    if trainer_config.checkpoint:
        print(f"Adding ModelCheckpoint callback monitoring {trainer_config.checkpoint_monitor} with mode {trainer_config.checkpoint_mode} and save_top_k {trainer_config.checkpoint_save_top_k}")
        checkpoint_callback = ModelCheckpoint(
            dirpath=trainer_config.checkpoint_dir,
            filename=trainer_config.checkpoint_filename,
            monitor=trainer_config.checkpoint_monitor,
            mode=trainer_config.checkpoint_mode,
            save_top_k=trainer_config.checkpoint_save_top_k,
        )
        callbacks.append(checkpoint_callback)
    
    return callbacks


if __name__ == "__main__":
    main(sys.argv[1:])
