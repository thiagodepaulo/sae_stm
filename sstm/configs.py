from typing import Optional, Tuple
from pydantic import BaseModel


class TrainerConfig(BaseModel):
    # Train time
    max_epochs: int = 100
    max_steps: Optional[int] = None
    sampler: Optional[str] = None
    batch_size: int = 32
    seed: Optional[int] = 42
    
    scheduler: str = "none"
    
    num_workers: int = 2
    
    lbd: float = 1e-2
    

    # Optimizer
    optimizer: str = "Adam"  # [Adam, RMSprop, SGD]
    learning_rate: float #= 1e-3
    cyclic_lr: bool = False
    weight_decay: float = 0.0
    
    betas: Tuple[float, float]
    eps: float = 1e-8
    
    warmup_steps: Optional[int] = -1  # if -1, will use 5% of total steps
    min_lr: Optional[float] = 1e-6
    
    log_dir: str = "lightning_logs"
    exp_name: str = "exp"
    exp_version: int = 0
    model_name: str = "ntm"
    dts_name: str = "psoup"
    
    print_topics: Optional[bool] = True
    print_topics_every_n_epochs: Optional[int] = 2
    
    early_stopping: Optional[bool] = False
    patience: Optional[int] = 5
    early_stopping_metric: Optional[str] = "val_loss"
    early_stopping_mode: Optional[str] = "min"  # "min" for loss, "max" for accuracy 
    
    checkpoint: Optional[bool] = False
    checkpoint_monitor: Optional[str] = "val_loss"
    checkpoint_mode: Optional[str] = "min"  # "min" for loss, "max" for accuracy
    checkpoint_save_top_k: Optional[int] = 1
    checkpoint_dir: Optional[str] = "checkpoints/"
    checkpoint_filename: Optional[str] = "best"   
    
    
class NTMConfig(BaseModel):    
    vocab_size: Optional[int] = None
    n_topics: int
    n_context_emb: Optional[int] = None
    output_size: int
    hidden_sizes: Tuple[int, ...] = (100,100)
    activation: str = "softplus"
    dropout: float = 0.2
    n_labels: int = -1
    model_type: str = "prodLDA"
    learning_priors: bool = True
    
    sae_M: int
    sae_K: int
    sae_warmup_epochs: int = 0
    sae_warmup_lr: float = 1e-4
    encoder_input_mode: str = 'concat'
    lbda_label: float = 100.0
    lbda_sae: float = 1.0
    lbda_align: float = 0.0
    kl_annealing_epochs: int = 50
    use_sae: bool = True
    mlp_hidden_sizes: Optional[Tuple[int, ...]] = None
    mlp_dropout: Optional[float] = None
        
    @property
    def arch(self):
        return "Neural Topic Model"
    

    
    
class SplitFiles(BaseModel):
    df_file: Optional[str] = None
    text_file: Optional[str] = None
    emb_file: Optional[str] = None
    bow_file: Optional[str] = None

class DatasetConfig(BaseModel):
    
    dts_name: str
    dts_path: Optional[str] = None
        
    train: SplitFiles
    dev: Optional[SplitFiles] = None
    test: Optional[SplitFiles] = None    
    test_unseen: Optional[SplitFiles] = None    
    
    prefix_columns: Optional[list[str]] = None
    
    vocab_file: Optional[str] = None    
    
    has_bow: bool = True
    has_emb: bool = True
    
    vocab: Optional[dict] = None
    vocab_size: Optional[int] = None
    n_features: Optional[int] = None
    feature_columns: Optional[list[str]] = None
    
    @property
    def arch(self):
        return "Dataset config"    
