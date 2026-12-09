<div align="center">
  <h2>OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents</h2>
  <p>
    <a href="https://zyy182.github.io/OSCP/"><img src="https://img.shields.io/badge/Project-Page-blue.svg?logo=googlechrome&logoColor=white" alt="Project Page"/></a>
    <a href="https://arxiv.org/abs/2612.13675"><img src="https://img.shields.io/badge/arXiv-2612.13675-b31b1b.svg?logo=arxiv&logoColor=white" alt="arXiv"/></a>
    <a href="https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld"><img src="https://img.shields.io/badge/HF-OSCP%20ALFWorld%207B-yellow.svg?logo=huggingface&logoColor=white" alt="HF ALFWorld"/></a>
    <a href="https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-WebShop"><img src="https://img.shields.io/badge/HF-OSCP%20WebShop%207B-yellow.svg?logo=huggingface&logoColor=white" alt="HF WebShop"/></a>
    <a href="./LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg" alt="License"/></a>
  </p>
  <p>
    <a href="https://github.com/zyy182"><strong>Yaoyin Zhang</strong></a><sup>1,2</sup>,
    <a href="https://scholar.google.com/citations?user=0V-5VnkAAAAJ"><strong>Chongjun Tu</strong></a><sup>2</sup>,
    <a href="https://scholar.google.com/citations?user=PwKIzPAAAAAJ"><strong>Zhibo Wang</strong></a><sup>1,†</sup>,
    <a href="https://wchengad.github.io/"><strong>Wei Cheng</strong></a><sup>1,†</sup>,<br>
    <a href="https://thulishuang.github.io/"><strong>Shuang Li</strong></a><sup>1</sup>,
    <a href="https://difanzou.github.io/"><strong>Difan Zou</strong></a><sup>3,‡</sup>,
    <a href="https://www.skicyyu.org/"><strong>Gang Yu</strong></a><sup>1,‡</sup>
  </p>
  <p>
    <sup>1</sup>StepFun &nbsp;&nbsp; <sup>2</sup>Fudan University &nbsp;&nbsp; <sup>3</sup>University of Hong Kong<br>
    <sup>†</sup>Project leads &nbsp;&nbsp; <sup>‡</sup>Corresponding authors
  </p>
</div>

<div align="center">
  <a href="./assets/framework.png">
    <img src="./assets/framework.png" alt="Overview of OSCP" width="850">
  </a>
</div>

<p align="center"><em>Overview of OSCP (Ordered State-Change Prediction) built on GRPO.</em></p>

**OSCP** is an auxiliary prediction method for reinforcement learning (RL) of foundation model agents. Instead of reconstructing verbose single-step textual observations, OSCP reuses online trajectories collected by the current policy, extracts **task-relevant state changes** from successful rollouts, and orders them chronologically from each interaction step until task completion:

- **Compact, multi-step targets**: Supervises only the task-relevant state changes in temporal order until successful termination, omitting unchanged state information and incidental observation text.
- **Shared-policy auxiliary learning**: Trains the same policy model jointly with RL ($\mathcal{L}(\theta) = \mathcal{L}_{\mathrm{RL}}(\theta) + \lambda \mathcal{L}_{\mathrm{OSCP}}(\theta)$) using teacher-forced cross-entropy on state-change tokens only—no extra environment interaction and no separate world model.
- **Zero inference overhead & faster training**: At test time, the agent generates actions directly with the standard prompt; during training on WebShop, higher task success shortens rollouts enough to reduce mean iteration wall-clock time by **14.4%** compared with GRPO.
- **Consistent gains**: Improves GRPO, GiGPO, and PPO across ALFWorld, WebShop, and ScienceWorld with both `Qwen2.5-7B-Instruct` and `Qwen3-8B`, while requiring **40.6%** fewer collected rollouts than GRPO to reach 40% training success on ScienceWorld.

## News

- **2026-12**: Our paper is live on [arXiv (2612.13675)](https://arxiv.org/abs/2612.13675)! Released the official **OSCP** training and evaluation codebase (`Qwen2.5-7B-Instruct` on ALFWorld & WebShop), interactive [Project Page](https://zyy182.github.io/OSCP/), and pretrained `GRPO + OSCP` checkpoints on Hugging Face ([ALFWorld](https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld) | [WebShop](https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-WebShop)).

## Method

<div align="center">
  <a href="./assets/prediction_targets.png">
    <img src="./assets/prediction_targets.png" alt="Comparison of auxiliary prediction targets" width="660">
  </a>
</div>

<p align="center"><em>Comparison of auxiliary prediction targets: Next-observation vs. FullStates vs. OSCP.</em></p>

At each RL iteration, all collected rollouts contribute to the base RL loss $\mathcal{L}_{\mathrm{RL}}(\theta)$. From successful trajectories $\mathcal{S}$, OSCP projects environment-side structured states into task-relevant facts $F_t = \phi_e(s_t; \xi_g)$ and encodes per-step transitions $\delta_t = \Delta_e(F_t, F_{t+1}; r_\tau, t)$. For multiple starting steps $t$, it pairs the observed interaction history $h_t$ with a prediction instruction $I_{\mathrm{trace}}$ and trains the shared policy to generate the chronological JSON sequence of remaining changes $Y_t^\tau = \mathrm{Serialize}(\mathrm{Events}[\delta_t, \dots, \delta_{T-1}])$ using target-token cross-entropy weighted inversely by each rollout group's count of contributing successful trajectories ($\lambda = 0.01$, budget $M = 128$ per iteration).

<div align="center">
  <a href="./assets/training_comparison.png">
    <img src="./assets/training_comparison.png" alt="Training pipelines of GRPO, GRPO + PaW, and GRPO + OSCP" width="850">
  </a>
</div>

<p align="center"><em>Training pipeline comparison across GRPO, GRPO + PaW, and GRPO + OSCP.</em></p>

## Results

### Main Benchmark Comparison

ALFWorld reports success rates (%) on 134 unseen tasks; ScienceWorld (200 tasks, score in $[-100, 100]$) and WebShop (500 tasks, score rescaled to $[0, 100]$) report mean scores and success rates (%). Bold marks the best value per column within each base model.

| Base Model | Type | Method | Pick | Look | Clean | Heat | Cool | Pick2 | ALFWorld Overall ↑ | ScienceWorld Score ↑ | ScienceWorld Succ. ↑ | WebShop Score ↑ | WebShop Succ. ↑ |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Qwen2.5-7B-Instruct** | Prompting | Direct Prompt | 29.2 | 22.2 | 3.2 | 8.7 | 4.8 | 17.6 | 13.4 | -31.3 | 4.0 | 0.1 | 0.0 |
| | Prompting | ReAct | 75.0 | 72.2 | 58.1 | 43.5 | 61.9 | 0.0 | 53.7 | -9.3 | 6.0 | 3.4 | 0.6 |
| | Prompting | Reflexion | **87.5** | 61.1 | 58.1 | 47.8 | 52.4 | 5.9 | 54.5 | -2.9 | 9.5 | 0.6 | 0.6 |
| | RL Training | GRPO | 79.2 | 63.0 | 73.1 | 78.3 | 81.0 | **74.5** | 75.1 | 40.0 | 54.0 | 78.5 | 68.1 |
| | RL Training | GRPO + PaW | 79.2 | 81.5 | 83.9 | 75.4 | 77.8 | 66.7 | 78.1 | 40.4 | 61.7 | 84.5 | 70.5 |
| | RL Training | **GRPO + OSCP (Ours)** | 80.6 | **88.9** | **91.4** | **81.2** | **92.1** | 68.6 | **84.6** | **43.9** | **64.3** | **85.1** | **73.9** |
| **Qwen3-8B** | Prompting | Direct Prompt | 8.3 | 22.2 | 9.7 | 4.3 | 0.0 | 11.8 | 9.0 | -14.9 | 7.0 | 32.1 | 9.6 |
| | Prompting | ReAct | 4.2 | 16.7 | 0.0 | 4.3 | 0.0 | 5.9 | 4.5 | 0.6 | 1.5 | 22.0 | 3.0 |
| | Prompting | Reflexion | 25.0 | 44.4 | 41.9 | 34.8 | 38.1 | 23.5 | 35.1 | -1.4 | 6.0 | 21.9 | 10.8 |
| | RL Training | GRPO | **95.8** | **100.0** | 94.6 | **97.1** | 96.8 | **98.0** | 96.8 | 49.8 | 61.2 | 81.9 | 73.9 |
| | RL Training | GRPO + PaW | **95.8** | **100.0** | **98.9** | **97.1** | 93.7 | **98.0** | 97.3 | 54.9 | 64.0 | 83.1 | 77.1 |
| | RL Training | **GRPO + OSCP (Ours)** | **95.8** | **100.0** | **98.9** | 94.2 | **100.0** | 96.1 | **97.5** | **62.1** | **71.8** | **87.8** | **79.3** |

### Generalization across RL Algorithms

ALFWorld unseen success rates (%) with `Qwen2.5-7B-Instruct`:

| RL Algorithm | Base | + PaW | + OSCP (Ours) |
| :--- | :---: | :---: | :---: |
| GRPO | 75.1 | 78.1 | **84.6** |
| GiGPO | 90.3 | 91.8 | **92.5** |
| PPO | 66.4 | 71.6 | **76.9** |

### Sample Efficiency & Training Cost

On ScienceWorld (`Qwen2.5-7B-Instruct`, 128 rollouts/update), OSCP reaches 40% training success at update 79 vs. 133 for GRPO (**40.6% fewer rollouts**: 10,112 vs. 17,024). On WebShop (`8x H100`), auxiliary batch construction (4.91 s) and update (6.04 s) account for ~7% of iteration time, while faster episode completion reduces mean iteration wall-clock time from **178.9 s** (GRPO) to **153.2 s** (OSCP, **14.4% shorter**).

<div align="center">
  <a href="./assets/sample_efficiency.png">
    <img src="./assets/sample_efficiency.png" alt="ScienceWorld sample efficiency" width="420">
  </a>
  &nbsp;
  <a href="./assets/wall_clock.png">
    <img src="./assets/wall_clock.png" alt="WebShop training-time overhead" width="420">
  </a>
</div>

<p align="center"><em>Left: ScienceWorld training sample efficiency (3-seed mean). Right: WebShop iteration wall-clock time and auxiliary overhead.</em></p>

### Ablation Studies (`Qwen2.5-7B-Instruct`, ALFWorld)

| Setting | Auxiliary Target | Trajectory Source | Unseen Succ. (%) ↑ |
| :--- | :--- | :---: | :---: |
| GRPO (base) | — | — | 75.1 |
| GRPO + PaW | Next observation | All | 78.1 |
| GRPO + FullStates | Complete future snapshots | Success | 74.6 |
| GRPO + Failures | Ordered state changes | All | 76.1 |
| GRPO + Net | Net change ($F_t \to F_T$) | Success | 76.4 |
| GRPO + Canon | Per-step changes, canonical text order | Success | 79.1 |
| **GRPO + OSCP (Ours)** | **Per-step changes, temporal order (Full)** | **Success** | **84.6** |

<div align="center">
  <a href="./assets/prediction_horizon.png">
    <img src="./assets/prediction_horizon.png" alt="Effect of prediction horizon" width="460">
  </a>
</div>

<p align="center"><em>Effect of prediction horizon $H$ on ALFWorld unseen success rate ($H=1$: 71.4%, $H=3$: 76.9%, $H=5$: 79.1%, Full: 84.6%).</em></p>

## Pretrained Checkpoints

We release the best-seed final `GRPO + OSCP` (`Qwen2.5-7B-Instruct`) checkpoints from our paper runs on Hugging Face in standard `safetensors` format. Because OSCP modifies only the shared policy parameters during training, both checkpoints serve as drop-in replacements for `Qwen2.5-7B-Instruct` with zero inference-time overhead:

| Benchmark | Model Repository | Training Step / Seed | Evaluation Result |
| :--- | :--- | :---: | :--- |
| **ALFWorld** | [yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld](https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld) | Step 155 (`seed=0`) | **89.55%** Unseen (120/134) |
| **WebShop** | [yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-WebShop](https://huggingface.co/yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-WebShop) | Step 160 (`seed=1`) | **78.2%** Success (391/500) / **87.54** Score |

```python
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

model_id = "yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld"
tokenizer = AutoTokenizer.from_pretrained(model_id)
model = AutoModelForCausalLM.from_pretrained(
    model_id,
    torch_dtype=torch.bfloat16,
    device_map="auto",
)
```

## Release Scope

This repository provides the training and evaluation codebase for the **Qwen2.5-7B-Instruct** experiments on **ALFWorld** and **WebShop**:

- **Included**:
  - Core OSCP state-projection hooks, ordered state-change target builders, inverse-group-success auxiliary batching, and Qwen2 target-only LM-head projection (`oscp.target_only_logits=True`).
  - Ready-to-run 8-GPU scripts matching the main-table configuration (`GRPO`, `GRPO + PaW`, `GRPO + OSCP`) on **ALFWorld** (155 updates; evaluated on 134 unseen and 140 seen games) and **WebShop** (160 updates; evaluated on `test_goals_0_499` under the default `env.webshop.use_small=True, env.webshop.human_goals=False` setting).
  - Core ablations via Hydra overrides: `FullStates` (`oscp.targets=full_state_trace`, ALFWorld), `Net` (`oscp.targets=oscp_net`, ALFWorld), finite prediction horizons (`oscp.horizon=1/3/5`, keeping the prediction instruction and sample eligibility fixed as in Section 4.5 of the paper), and auxiliary weight $\lambda$ (`oscp.coef=...`).
- **Not included in this streamlined release**:
  - The separate ScienceWorld environment integration, training-free prompting baselines (Direct / ReAct / Reflexion), standalone PPO/GiGPO tuning recipes (though the underlying `verl` / `gigpo` estimator modules remain in the codebase), and auxiliary failure/canonical-order ablations (`GRPO + Failures`, `GRPO + Canon`).
- **Implementation notes**:
  - Each RL iteration performs the policy update followed by the OSCP auxiliary state-change prediction pass with per-micro-batch token normalization.
  - When replacing `MODEL_PATH` with a non-Qwen2 architecture (e.g., `Qwen/Qwen3-8B`), pass `oscp.target_only_logits=False` because `verl/workers/actor/oscp_target_logits.py` explicitly validates `model_type == "qwen2"`.

## Repository Structure

```text
.
├── agent_system/
│   ├── oscp/                   # OSCP state projection, ordered state-change targets, batching & final eval
│   ├── environments/           # ALFWorld & WebShop environment managers and state hooks
│   └── multi_turn_rollout/     # Multi-turn agent rollout collector
├── assets/                     # Paper figures rendered for README
├── examples/
│   ├── data_preprocess/        # Parquet metadata generator
│   └── oscp/                   # 8-GPU scripts for ALFWorld & WebShop (GRPO / PaW / OSCP)
├── gigpo/                      # GiGPO advantage estimator module
├── verl/                       # FSDP + vLLM PPO/GRPO trainer and OSCP auxiliary update
├── tests/                      # Unit tests for OSCP target builders, batching, and configs
├── Notice.txt                  # Third-party attribution and license notices
└── LICENSE                     # Apache-2.0 (for original OSCP code)
```

## Quick Start

### 1. Environment Setup

Our verified 8-GPU environment uses **Python 3.12**, **PyTorch 2.8.0+cu128**, **Transformers 4.57.3**, **FlashAttention-2**, and **vLLM 0.11.0** (see `requirements.txt` and `setup.py` for base dependencies). Install the ALFWorld and/or WebShop packages as needed:

- **ALFWorld**: Set `ALFWORLD_DATA` to your downloaded ALFWorld data directory.
- **WebShop**: Run `bash setup.sh -d small` inside `agent_system/environments/env_package/webshop/webshop/` to download the standard catalog files and build the Lucene index under `search_engine/indexes`. By default, `engine.py` loads `search_engine/indexes` (because `env_manager.py` passes `num_products=None`); if your Lucene index is stored in another directory (such as `indexes_1k` or an external mount), explicitly set `WEBSHOP_SEARCH_INDEX_DIR=/abs/path/to/your/index_dir`. If WebShop dependencies (`pyserini`, JDK 11) live in a dedicated conda environment, pass `+env.resources_per_worker.runtime_env.conda=/path/to/webshop_env`. Because WebShop spawns parallel Lucene workers alongside 8-GPU FSDP checkpointing, high host RAM ($\ge 768$ GB) is recommended.

### 2. Run ALFWorld (`Qwen2.5-7B-Instruct`, 8 GPUs)

Run from the repository root (note that for both ALFWorld and WebShop scripts, a custom `DATA_DIR` should end with `/text` when relying on the auto-generation helper):

```bash
export MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
export ALFWORLD_DATA=/path/to/alfworld_data

# GRPO baseline
SEED=0 bash examples/oscp/run_alfworld_grpo.sh

# GRPO + PaW baseline
SEED=0 bash examples/oscp/run_alfworld_paw.sh

# GRPO + OSCP (ours)
SEED=0 bash examples/oscp/run_alfworld_oscp.sh
```

### 3. Run WebShop (`Qwen2.5-7B-Instruct`, 8 GPUs)

```bash
export MODEL_PATH=/path/to/Qwen2.5-7B-Instruct
# Optional if Lucene index is stored outside search_engine/indexes:
# export WEBSHOP_SEARCH_INDEX_DIR=/path/to/webshop/search_engine/indexes

# GRPO baseline
SEED=0 bash examples/oscp/run_webshop_grpo.sh

# GRPO + PaW baseline
SEED=0 bash examples/oscp/run_webshop_paw.sh

# GRPO + OSCP (ours)
SEED=0 bash examples/oscp/run_webshop_oscp.sh
```

To reproduce three-seed averages, run each script with `SEED=0`, `SEED=1`, and `SEED=2` and average the reported `final_eval` metrics.

### 4. Core Ablation Overrides

Always set a distinct `RUN_NAME` per experiment so checkpoints and JSONL records do not overwrite or mix across runs. Target-variant ablations (`oscp_net`, `full_state_trace`) are supported on **ALFWorld**; `horizon` and `coef` apply to `oscp_trace` on both environments:

```bash
# Net state difference ablation (ALFWorld, GRPO + Net)
RUN_NAME=alf_net_s0 SEED=0 bash examples/oscp/run_alfworld_oscp.sh oscp.targets=oscp_net

# Full future state sequence ablation (ALFWorld, GRPO + FullStates)
RUN_NAME=alf_fullstates_s0 SEED=0 bash examples/oscp/run_alfworld_oscp.sh oscp.targets=full_state_trace

# Finite prediction horizon ablation (H = 1, 3, or 5)
RUN_NAME=alf_h3_s0 SEED=0 bash examples/oscp/run_alfworld_oscp.sh oscp.horizon=3

# Auxiliary loss weight sensitivity (paper grid: 0.001, 0.003, 0.005, 0.01, 0.02, 0.03)
RUN_NAME=alf_lambda002_s0 SEED=0 bash examples/oscp/run_alfworld_oscp.sh oscp.coef=0.02
```

### 5. Evaluate a Pretrained Hugging Face Checkpoint

To run the fixed-task final evaluation directly on a released Hugging Face checkpoint (e.g., `yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld` or `yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-WebShop`), pass `oscp_records.eval_only=True`:

```bash
MODEL_PATH=yaoyinZhang/OSCP-Qwen2.5-7B-Instruct-ALFWorld RUN_NAME=eval_alf_hf \
  bash examples/oscp/run_alfworld_oscp.sh oscp_records.eval_only=True trainer.resume_mode=disable
```

## Verification Tests

```bash
python3 -m unittest discover -s tests -p "test_*.py" -v
```

## Citation

If you find OSCP useful in your research, please cite our paper:

```bibtex
@article{zhang2026oscp,
  title   = {OSCP: Ordered State-Change Prediction for Reinforcement Learning of Agents},
  author  = {Zhang, Yaoyin and Tu, Chongjun and Wang, Zhibo and Cheng, Wei and Li, Shuang and Zou, Difan and Yu, Gang},
  journal = {arXiv preprint arXiv:2612.13675},
  year    = {2026},
  url     = {https://arxiv.org/abs/2612.13675}
}
```

## License & Acknowledgements

Original OSCP code in this repository is licensed under the [Apache License 2.0](LICENSE). Bundled third-party components (including `verl`, `verl-agent`, `ALFWorld`, `WebShop`, `PaW`, and `torchtune` utilities) remain under their respective original licenses as documented in [Notice.txt](Notice.txt). We thank the authors of [verl](https://github.com/volcengine/verl), [verl-agent](https://github.com/langfengQ/verl-agent), [ALFWorld](https://github.com/alfworld/alfworld), [WebShop](https://github.com/princeton-nlp/WebShop), and [PaW (Policy-WorldModel-Agent)](https://github.com/ColinLu50/Policy-WorldModel-Agent).
