#!/usr/bin/env bash
set -euo pipefail

# Standard 8-GPU Qwen2.5-7B-Instruct WebShop training script (GRPO + OSCP).
# Matches the main-table configuration reported in the OSCP paper.
# Note: Parallel WebShop Lucene workers + FSDP checkpointing benefit from high host RAM (>=768GB recommended).

MODEL_PATH="${MODEL_PATH:-Qwen/Qwen2.5-7B-Instruct}"
DATA_DIR="${DATA_DIR:-./datasets/webshop/text}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./outputs/oscp_webshop_qwen25_7b}"
SEED="${SEED:-0}"
DATA_SEED="${DATA_SEED:-$((SEED + 1))}"
RUN_NAME="${RUN_NAME:-oscp_s${SEED}}"

export VLLM_ATTENTION_BACKEND="${VLLM_ATTENTION_BACKEND:-FLASH_ATTN}"
export RAY_memory_monitor_refresh_ms=0

if [ ! -f "${DATA_DIR}/train.parquet" ] || [ ! -f "${DATA_DIR}/test.parquet" ]; then
    python3 -m examples.data_preprocess.prepare \
        --mode text --train_data_size 16 --val_data_size 256 \
        --local_dir "$(dirname "${DATA_DIR}")"
fi

python3 -u -m verl.trainer.main_ppo \
    algorithm.adv_estimator=grpo \
    data.train_files="${DATA_DIR}/train.parquet" \
    data.val_files="${DATA_DIR}/test.parquet" \
    data.train_batch_size=16 \
    data.val_batch_size=128 \
    data.max_prompt_length=4096 \
    data.max_response_length=512 \
    data.filter_overlong_prompts=True \
    data.truncation=error \
    data.return_raw_chat=True \
    +data.seed="${DATA_SEED}" \
    actor_rollout_ref.model.path="${MODEL_PATH}" \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ppo_mini_batch_size=64 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=8 \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.fsdp_config.param_offload=False \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=False \
    actor_rollout_ref.actor.use_invalid_action_penalty=True \
    actor_rollout_ref.actor.invalid_action_penalty_coef=0.1 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.6 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.max_num_batched_tokens=8192 \
    actor_rollout_ref.rollout.max_num_seqs=1024 \
    actor_rollout_ref.rollout.enforce_eager=False \
    actor_rollout_ref.rollout.free_cache_engine=False \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.4 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=16 \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    algorithm.norm_adv_by_std_in_grpo=True \
    env.env_name=Webshop \
    env.seed="${SEED}" \
    env.max_steps=15 \
    env.rollout.n=8 \
    env.resources_per_worker.num_cpus=0.1 \
    actor_rollout_ref.actor.paw.enabled=False \
    env.record_oscp_state=True \
    oscp.enable=True \
    oscp.targets=oscp_trace \
    oscp.coef=0.01 \
    oscp.seed="${SEED}" \
    oscp.max_prefix_len=8192 \
    oscp.max_target_len=1024 \
    oscp.max_samples_per_update=128 \
    oscp.micro_batch_size_per_gpu=8 \
    oscp.target_only_logits=True \
    trainer.critic_warmup=0 \
    trainer.logger='[console]' \
    trainer.project_name=oscp_webshop \
    trainer.experiment_name="${RUN_NAME}" \
    trainer.n_gpus_per_node=8 \
    trainer.nnodes=1 \
    trainer.save_freq=40 \
    trainer.test_freq=10 \
    trainer.total_epochs=160 \
    trainer.val_before_train=False \
    trainer.default_local_dir="${OUTPUT_ROOT}/${RUN_NAME}/checkpoints" \
    trainer.max_actor_ckpt_to_keep=2 \
    trainer.resume_mode=disable \
    oscp_records.dir="${OUTPUT_ROOT}/${RUN_NAME}/records" \
    oscp_records.final_eval=True \
    oscp_records.final_eval_splits='[test_goals_0_499]' \
    "$@"
