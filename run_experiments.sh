#!/usr/bin/env bash
# run_experiments.sh — executa experimentos variando parâmetros do modelo
#
# Uso:
#   bash run_experiments.sh               # todos os experimentos
#   bash run_experiments.sh --dry-run     # apenas imprime os comandos, sem executar
#
# Os resultados ficam em lightning_logs/<exp_name>_ntm_<dts>/
# Cada run gera um subdiretório com version único baseado no timestamp.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAIN_SCRIPT="$SCRIPT_DIR/sstm/train.py"
BASE_CONFIG="$SCRIPT_DIR/exp_configs.yaml"
TMP_DIR="$SCRIPT_DIR/.exp_configs_tmp"
LOG_DIR="$SCRIPT_DIR/exp_logs"
DTS_CONFIG="$SCRIPT_DIR/data_configs.yaml"

DRY_RUN=false
if [[ "${1:-}" == "--dry-run" ]]; then
    DRY_RUN=true
    echo "[dry-run] nenhum experimento será executado"
fi

mkdir -p "$TMP_DIR" "$LOG_DIR"

# ---------------------------------------------------------------------------
# Parâmetros a variar
# ---------------------------------------------------------------------------
DATASETS=(prism community_alignment) # prism community_alignment 
USE_SAE_VALUES=(true false)
N_TOPICS_VALUES=(20 50)    #50 
ENCODER_MODES=(diff_mean ) 

# Parâmetros fixos (sobrescrevem o base config)
MAX_EPOCHS=250
EARLY_STOPPING=false
PATIENCE=30
EARLY_STOPPING_METRIC=val_acc
EARLY_STOPPING_MODE=max

# ---------------------------------------------------------------------------
# Gerador de config temporário (Python inline)
# ---------------------------------------------------------------------------
make_config() {
    local dts="$1"
    local use_sae="$2"
    local n_topics="$3"
    local enc_mode="$4"
    local out_file="$5"

    python3 - <<PYEOF
import yaml, copy

with open("$BASE_CONFIG") as f:
    cfg = yaml.safe_load(f)

print("xxx3_"+"$dts"+"__sae_$use_sae"+"__t"+str($n_topics)+"__"+ "$enc_mode")
# trainer overrides
cfg["trainer"]["dts_name"]               = "$dts"
cfg["trainer"]["max_epochs"]             = $MAX_EPOCHS
cfg["trainer"]["early_stopping"]         = $( [[ "$EARLY_STOPPING" == "true" ]] && echo "True" || echo "False" )
cfg["trainer"]["patience"]               = $PATIENCE
cfg["trainer"]["early_stopping_metric"]  = "$EARLY_STOPPING_METRIC"
cfg["trainer"]["early_stopping_mode"]    = "$EARLY_STOPPING_MODE"
cfg["trainer"]["exp_name"]               = "xxx3_"+"$dts"+"__sae_$use_sae"+"__t"+str($n_topics)+"__"+ "$enc_mode"

# ntm overrides
cfg["ntm"]["use_sae"]            = $( [[ "$use_sae" == "true" ]] && echo "True" || echo "False" )
cfg["ntm"]["n_topics"]           = $n_topics
cfg["ntm"]["output_size"]        = $n_topics
cfg["ntm"]["encoder_input_mode"] = "$enc_mode"

with open("$out_file", "w") as f:
    yaml.dump(cfg, f, allow_unicode=True, sort_keys=False)
PYEOF
}

# ---------------------------------------------------------------------------
# Loop de experimentos
# ---------------------------------------------------------------------------
RUN=0
TOTAL=$(( ${#DATASETS[@]} * ${#USE_SAE_VALUES[@]} * ${#N_TOPICS_VALUES[@]} * ${#ENCODER_MODES[@]} ))

echo "========================================"
echo "Total de experimentos: $TOTAL"
echo "========================================"

for dts in "${DATASETS[@]}"; do
for use_sae in "${USE_SAE_VALUES[@]}"; do
for n_topics in "${N_TOPICS_VALUES[@]}"; do
for enc_mode in "${ENCODER_MODES[@]}"; do
    RUN=$(( RUN + 1 ))
    EXP_TAG="xxx3_${dts}__sae${use_sae}__t${n_topics}__${enc_mode}"
    CFG_FILE="$TMP_DIR/${EXP_TAG}.yaml"
    LOG_FILE="$LOG_DIR/${EXP_TAG}.log"

    echo ""
    echo "[$RUN/$TOTAL] $EXP_TAG"

    make_config "$dts" "$use_sae" "$n_topics" "$enc_mode" "$CFG_FILE"

    CMD="python3 $TRAIN_SCRIPT --exp_config $CFG_FILE --dts_config $DTS_CONFIG"

    if $DRY_RUN; then
        echo "  CMD: $CMD"
        echo "  LOG: $LOG_FILE"
    else
        echo "  log → $LOG_FILE"
        $CMD 2>&1 | tee "$LOG_FILE"
        echo "  [$RUN/$TOTAL] concluído: $EXP_TAG"
    fi

done
done
done
done

echo ""
echo "========================================"
echo "Todos os experimentos concluídos."
echo "Logs em: $LOG_DIR/"
echo "========================================"
