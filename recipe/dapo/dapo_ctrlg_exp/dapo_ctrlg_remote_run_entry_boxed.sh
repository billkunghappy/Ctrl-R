#!/usr/bin/env bash
set -x

# Usage: ./dapo_ctrlg_remote_run_v2.sh <config_name>
# Example: ./dapo_ctrlg_remote_run_v2.sh dapo_ctrlg_v3

# Check if config name is provided
if [[ -z "$1" ]]; then
    echo "ERROR: No configuration specified!"
    echo ""
    echo "Usage: $0 <config_name>"
    echo ""
    echo "Available configurations:"
    SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
    ls -1 "${SCRIPT_DIR}/../config/experiments/"*.conf 2>/dev/null | sed 's/.*\//  /' | sed 's/\.conf$//' || echo "  No configuration files found"
    echo ""
    echo "Examples:"
    echo "  $0 dapo_ctrlg_v2"
    echo "  $0 dapo_ctrlg_v3"
    echo "  $0 dapo_ctrlg_debug"
    echo ""
    echo "To see detailed configuration info, run: ${SCRIPT_DIR}/list_configs.sh"
    exit 1
fi

CONFIG_NAME="$1"


export GPUS="4,5,6,7"
export NUM_GPU=$(echo $GPUS | awk -F',' '{print NF}')
echo "Number of GPUs: $NUM_GPU"

export NCCL_IGNORE_DISABLED_P2P=1
export MKL_SERVICE_FORCE_INTEL=1
export WANDB_API_KEY="${WANDB_API_KEY:?Set WANDB_API_KEY in your environment}"
export PROJECT_NAME='verl'

CURRENT_TIME=$(date +"%Y-%m-%d_%H:%M:%S")

# ########################## Load Path Configuration ##########################
# Load path configuration from file
PATH_CONFIG_FILE="recipe/dapo/config/path_config.conf"
if [[ -f "$PATH_CONFIG_FILE" ]]; then
    echo "Loading path configuration from: $PATH_CONFIG_FILE"
    source "$PATH_CONFIG_FILE"
    echo "Path configuration loaded:"
    echo "  HOME: $HOME"
    echo "  DATADIR: $DATADIR"
    echo "  CHECKPOINTS_DIR: $CHECKPOINTS_DIR"
else
    echo "WARNING: Path config file not found: $PATH_CONFIG_FILE"
    echo "Using default paths..."
    # If following the setup.sh, you can just set HOME, DATADIR as below
    export HOME="." # no slash at the end
    export DATADIR="./data/dapo_aime_boxed_V1"
    export CHECKPOINTS_DIR="checkpoints" # no slash at the end
    export REPLAY_ROLLOUT_INIT_FILE=""
fi

# Export the loaded variables
export HOME
export DATADIR
export CHECKPOINTS_DIR
export REPLAY_ROLLOUT_INIT_FILE

# ########################## Customize for experiment ##########################
# Load experiment configuration from file
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CONFIG_FILE="${SCRIPT_DIR}/../config/experiments/${CONFIG_NAME}.conf"

# Function to load config file
load_config() {
    if [[ -f "$CONFIG_FILE" ]]; then
        echo "Loading configuration from: $CONFIG_FILE"
        source "$CONFIG_FILE"
        echo "Configuration loaded successfully:"
        echo "  EXPERIMENT_BASE_NAME: $EXPERIMENT_BASE_NAME"
        echo "  MODEL_PATH: $MODEL_PATH"
        echo "  EXP_R: $EXP_R"
        echo "  ctrlg_variant: $ctrlg_variant"
        echo "  REPLAY: $REPLAY"
        echo "  DEBUG: $DEBUG"
    else
        echo "ERROR: Config file not found: $CONFIG_FILE"
        echo "Available configurations:"
        ls -1 "${SCRIPT_DIR}/../config/experiments/"*.conf 2>/dev/null | sed 's/.*\//  /' | sed 's/\.conf$//' || echo "  No configuration files found"
        echo ""
        echo "Usage: $0 [config_name]"
        echo "Example: $0 dapo_ctrlg_v3"
        exit 1
    fi
}

# Load the configuration
load_config

# Export variables with timestamp
export EXPERIMENT_NAME="${EXPERIMENT_BASE_NAME}"
export MODEL_PATH="${MODEL_PATH}"
export REWARD_FUNC_NAME="${REWARD_FUNC_NAME}"
export EXP_R="${EXP_R}"
export B_EXP_R="${B_EXP_R}"
export ctrlg_variant="${ctrlg_variant}"
export ctrlg_dict_name="${ctrlg_dict_name}"
export ctrlg_reasoning_type_list="${ctrlg_reasoning_type_list}"
export mix_constraint_types="${mix_constraint_types}"
export REPLAY="${REPLAY}"

# ########################## Customize for experiment END ##########################
export MODEL_DIR="${CHECKPOINTS_DIR}/${PROJECT_NAME}/${EXPERIMENT_NAME}"

export logits_processors="[\"ctrlg_custom:${ctrlg_variant}\"]"


# export DATASET="gsm8k"
# export DATASET="dapo"


# v1: Self-Verified, Ratio: 0.01
# v2: Self-Verified, Ratio: 0.09, Change rollout top-k from 20 to -1, val top-p to 0.7, val top-k to 20. Change back to using dapo_aime_boxed
# v3: Self-Verified, Ratio: 0.03, exp_r from 0.125 to 0.25
# v4: Continuation from v3, load from global_step_60. Use new online postproc ideas. Ratio: 0.03

# ctrlg-v1: use the previously trained Qwen3-8B-Base model from Dapo Baseline V4 step 60 as the starting point. Use ctrl-g for exploration with exp_r=0.5, b_exp_r=1. Mix reasoning modules set to False
# ctrlg-v2: mix reasoning modules set to True, exp_r=0.5, b_exp_r=1, remove Reflection and Diviede and Conquer from the reasoning types
# ctrlg-v3: exp_r=0.75, response_length = 1024 * 10, use custom reward function that gives +0.5 bonus for using the keywords in the solution
# ctrlg-v4: only use backtracking


# Paths
# export MODEL_PATH="Qwen/Qwen3-8B-Base"

export TRAIN_FILE="${DATADIR}/train.parquet"
export TEST_FILE="${DATADIR}/test.parquet"

# Algorithm settings
export ADV_ESTIMATOR=grpo
export USE_KL_IN_REWARD=False
export KL_COEF=0.0
export USE_KL_LOSS=False
export KL_LOSS_COEF=0.0

export CLIP_RATIO_LOW=0.2
export CLIP_RATIO_HIGH=0.28

# Length settings
export MAX_PROMPT_LENGTH=$((${MAX_PROMPT_LENGTH:-1024 * 1}))
# export MAX_RESPONSE_LENGTH=$((1024 * 20))
export MAX_RESPONSE_LENGTH=$((${MAX_RESPONSE_LENGTH:-1024 * 10}))
export ENABLE_OVERLONG_BUFFER=${ENABLE_OVERLONG_BUFFER:-False}
export OVERLONG_BUFFER_LEN=$((${OVERLONG_BUFFER_LEN:-1024*2}))
export OVERLONG_PENALTY_FACTOR=${OVERLONG_PENALTY_FACTOR:-1.0}

export LOSS_AGG_MODE=${LOSS_AGG_MODE:-"token-mean"}

# Filter groups settings
export EPOCHS=$((${EPOCHS:-3}))
export ENABLE_FILTER_GROUPS=${ENABLE_FILTER_GROUPS:-True}
export FILTER_GROUPS_METRIC=${FILTER_GROUPS_METRIC:-acc}
export MAX_NUM_GEN_BATCHES=$((${MAX_NUM_GEN_BATCHES:-10}))
# export TRAIN_PROMPT_BSZ=512
export TRAIN_PROMPT_BSZ=$((${TRAIN_PROMPT_BSZ:-512}))
export GEN_PROMPT_BSZ=$((${GEN_PROMPT_BSZ:-TRAIN_PROMPT_BSZ * 2}))
export N_RESP_PER_PROMPT=$((${N_RESP_PER_PROMPT:-16}))
export TRAIN_PROMPT_MINI_BSZ=$((${TRAIN_PROMPT_MINI_BSZ:-32}))

# Debug settings
if [[ "$DEBUG" == "True" ]]; then
    echo "Debug mode is ON"
    export TRAIN_PROMPT_BSZ=8
    export GEN_PROMPT_BSZ=$((TRAIN_PROMPT_BSZ * 2))
    export N_RESP_PER_PROMPT=8
    export TRAIN_PROMPT_MINI_BSZ=4
    export MAX_RESPONSE_LENGTH=$((1024 * 2))
    export ENABLE_OVERLONG_BUFFER=False
    export OVERLONG_BUFFER_LEN=$((256))
    export ENABLE_FILTER_GROUPS=False # Disable it for fast debugging
fi


# ########################
# # for test purpose
# ########################
# export TRAIN_PROMPT_BSZ=4
# export GEN_PROMPT_BSZ=$((TRAIN_PROMPT_BSZ * 3))
# export N_RESP_PER_PROMPT=4
# # export TRAIN_PROMPT_MINI_BSZ=32
# export TRAIN_PROMPT_MINI_BSZ=2


# Algorithm parameters
export TEMPERATURE=${TEMPERATURE:-1.0}
export TOP_P=${TOP_P:-1.0}
export TOP_K=$((${TOP_K:--1})) # 0 for HF rollout, -1 for vLLM rollout
export VAL_TOP_P=${VAL_TOP_P:-0.7}
export VAL_TOP_K=$((${VAL_TOP_K:-20})) # 0 for HF rollout, -1 for vLLM rollout

# Performance Related Parameters
# export SP_SIZE=8
export SP_SIZE=$((${SP_SIZE:-1}))
export USE_DYNAMIC_BSZ=True
export ACTOR_PPO_MAX_TOKEN_LEN=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * 1))
export INFER_PPO_MAX_TOKEN_LEN=$(((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH) * 1))
export OFFLOAD=True
export GEN_TP=$((${GEN_TP:-1}))
# export GEN_TP=2


# Training settings
# export NUM_GPUS_PER_NODE=8
export NUM_GPUS_PER_NODE=$NUM_GPU
# export NNODES=${NNODES:-16}
export NNODES=$((${NNODES:-1}))
 

# Original settings
# actor_rollout_ref.actor.use_kl_loss=${USE_KL_LOSS} \
# actor_rollout_ref.actor.kl_loss_coef=${KL_LOSS_COEF} \

export NCCL_ASYNC_ERROR_HANDLING=1
export NCCL_TIMEOUT=12000      # buy time for legitimate stragglers
export TORCH_NCCL_TRACE_BUFFER_SIZE=$((16*1024*1024))  # to capture stacks if it still happens

## Commented out options
# data.gen_batch_size=${GEN_PROMPT_BSZ} \


# Rollout Correction
# Construct the ctrlg args
export TOKEN_IS=${TOKEN_IS:-"token"} # IS weights: "token", "sequence", or null
export IS_THRES=${IS_THRES:-2.0} # 1.5 to 5 for token, 2.0 to 10 for sequence
export IS_BATCH_NORM=${IS_BATCH_NORM:-"False"}
export BYPASS_MODE=${BYPASS_MODE:-"False"}

ROLLOUT_IS_ARGS="algorithm.rollout_correction.rollout_is=${TOKEN_IS} \
algorithm.rollout_correction.rollout_is_threshold=${IS_THRES} \
algorithm.rollout_correction.rollout_is_batch_normalize=${IS_BATCH_NORM} \
algorithm.rollout_correction.bypass_mode=${BYPASS_MODE}"

CUDA_VISIBLE_DEVICES=$GPUS python3 -m recipe.dapo.main_dapo \
    data.train_files="${TRAIN_FILE}" \
    data.val_files="${TEST_FILE}" \
    data.prompt_key=prompt \
    data.truncation='left' \
    data.max_prompt_length=${MAX_PROMPT_LENGTH} \
    data.max_response_length=${MAX_RESPONSE_LENGTH} \
    data.train_batch_size=${TRAIN_PROMPT_BSZ} \
    actor_rollout_ref.rollout.n=${N_RESP_PER_PROMPT} \
    algorithm.adv_estimator=${ADV_ESTIMATOR} \
    algorithm.use_kl_in_reward=${USE_KL_IN_REWARD} \
    algorithm.kl_ctrl.kl_coef=${KL_COEF} \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.clip_ratio_low=${CLIP_RATIO_LOW} \
    actor_rollout_ref.actor.clip_ratio_high=${CLIP_RATIO_HIGH} \
    actor_rollout_ref.actor.clip_ratio_c=10.0 \
    algorithm.filter_groups.enable=${ENABLE_FILTER_GROUPS} \
    algorithm.filter_groups.fast_regen=True \
    algorithm.filter_groups.max_num_gen_batches=${MAX_NUM_GEN_BATCHES} \
    algorithm.filter_groups.metric=${FILTER_GROUPS_METRIC} \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.actor.use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.ref.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=${USE_DYNAMIC_BSZ} \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=${ACTOR_PPO_MAX_TOKEN_LEN} \
    actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=${INFER_PPO_MAX_TOKEN_LEN} \
    actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=${INFER_PPO_MAX_TOKEN_LEN} \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.optim.lr_warmup_steps=0 \
    actor_rollout_ref.actor.ppo_mini_batch_size=${TRAIN_PROMPT_MINI_BSZ} \
    actor_rollout_ref.actor.fsdp_config.param_offload=${OFFLOAD} \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=${OFFLOAD} \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.actor.grad_clip=1.0 \
    actor_rollout_ref.actor.loss_agg_mode=${LOSS_AGG_MODE} \
    actor_rollout_ref.actor.ulysses_sequence_parallel_size=${SP_SIZE} \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.60 \
    actor_rollout_ref.rollout.tensor_model_parallel_size=${GEN_TP} \
    actor_rollout_ref.rollout.enable_chunked_prefill=True \
    actor_rollout_ref.rollout.max_num_batched_tokens=$((MAX_PROMPT_LENGTH + MAX_RESPONSE_LENGTH)) \
    actor_rollout_ref.rollout.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.top_p=${TOP_P} \
    actor_rollout_ref.rollout.top_k="${TOP_K}" \
    actor_rollout_ref.rollout.val_kwargs.temperature=${TEMPERATURE} \
    actor_rollout_ref.rollout.val_kwargs.top_p=${VAL_TOP_P} \
    actor_rollout_ref.rollout.val_kwargs.top_k=${VAL_TOP_K} \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.rollout.val_kwargs.n=1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.ref.fsdp_config.param_offload=${OFFLOAD} \
    actor_rollout_ref.ref.ulysses_sequence_parallel_size=${SP_SIZE} \
    actor_rollout_ref.actor.fsdp_config.fsdp_size=-1 \
    actor_rollout_ref.rollout.custom_rollout_flag="ctrlg" \
    actor_rollout_ref.rollout.custom_rollout_args.exp_r=$EXP_R \
    actor_rollout_ref.rollout.custom_rollout_args.batch_exp_r=$B_EXP_R \
    actor_rollout_ref.rollout.custom_rollout_args.ctrlg_reasoning_type_list=${ctrlg_reasoning_type_list} \
    actor_rollout_ref.rollout.custom_rollout_args.mix_constraint_types="${mix_constraint_types}" \
    actor_rollout_ref.rollout.custom_rollout_args.replay_rollout=${REPLAY} \
    actor_rollout_ref.rollout.custom_rollout_args.replay_rollout_dir="${HOME}/replay_rollout/${PROJECT_NAME}/${EXPERIMENT_NAME}" \
    actor_rollout_ref.rollout.custom_rollout_args.replay_rollout_init_file=${REPLAY_ROLLOUT_INIT_FILE} \
    actor_rollout_ref.rollout.custom_rollout_args.max_replay_num_per_constraint=16 \
    actor_rollout_ref.rollout.engine_kwargs.vllm.logits_processors=${logits_processors} \
    actor_rollout_ref.rollout.calculate_log_probs=True \
    actor_rollout_ref.rollout.engine_kwargs.vllm.logprobs_mode="processed_logprobs" \
    reward_model.reward_manager=dapo \
    reward_model.overlong_buffer.enable=${ENABLE_OVERLONG_BUFFER} \
    reward_model.overlong_buffer.len=${OVERLONG_BUFFER_LEN} \
    reward_model.overlong_buffer.penalty_factor=${OVERLONG_PENALTY_FACTOR} \
    reward_model.overlong_buffer.log=True \
    trainer.logger='["console","wandb"]' \
    trainer.project_name="${PROJECT_NAME}" \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=${NUM_GPUS_PER_NODE} \
    trainer.nnodes="${NNODES}" \
    trainer.val_before_train=False \
    trainer.test_freq=5 \
    trainer.save_freq=2 \
    trainer.total_epochs=${EPOCHS} \
    trainer.validation_data_dir="${HOME}/validation_output/${PROJECT_NAME}/${EXPERIMENT_NAME}" \
    trainer.rollout_data_dir="${HOME}/rollout_output/${PROJECT_NAME}/${EXPERIMENT_NAME}" \
    trainer.default_local_dir=${MODEL_DIR} \
    custom_reward_function.path="./recipe/dapo/config/custom_reward/math_ctrlg.py" \
    custom_reward_function.name=${REWARD_FUNC_NAME} \
    custom_reward_function.reward_kwargs.ctrlg_dict_name=${ctrlg_dict_name} \
    custom_reward_function.reward_kwargs.ctrlg_reasoning_type_list=${ctrlg_reasoning_type_list} \
    ${ROLLOUT_IS_ARGS} \
    ${ADD_ARG_STR} \
    trainer.resume_mode=auto
