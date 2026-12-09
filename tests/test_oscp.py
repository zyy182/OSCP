"""Unit tests for OSCP state-change targets, batching, target-only logits, and training configs."""
import json
import math
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


class TestOSCPTargetsAndRecords(unittest.TestCase):
    def _snap(self, facts, *, task_id="task-1", episode_id="ep-1"):
        return {
            "schema": "oscp-state-v1",
            "valid": True,
            "env": "alfworld",
            "projection": "goal_entity_facts_v1",
            "provenance": "textworld.facts.v1",
            "task_id": task_id,
            "episode_id": episode_id,
            "facts": facts,
        }

    def _make_steps(self):
        s0 = [["at", "apple", "table"]]
        s1 = [["holding", "apple"]]
        s2 = [["holding", "apple"], ["heated", "apple"]]
        s3 = [["at", "apple", "fridge"], ["heated", "apple"]]
        return [
            {
                "task_id": "task-1",
                "response_text": "<think>pick</think><action>take apple from table</action>",
                "result_obs": "You pick up the apple from the table.",
                "outcome_done": False,
                "outcome_truncated": False,
                "step_won": False,
                "oscp_state_before": self._snap(s0),
                "oscp_state_after": self._snap(s1),
            },
            {
                "task_id": "task-1",
                "response_text": "<think>heat</think><action>heat apple with microwave</action>",
                "result_obs": "You heat the apple.",
                "outcome_done": False,
                "outcome_truncated": False,
                "step_won": False,
                "oscp_state_before": self._snap(s1),
                "oscp_state_after": self._snap(s2),
            },
            {
                "task_id": "task-1",
                "response_text": "<think>put</think><action>put apple in/on fridge</action>",
                "result_obs": "You put the apple in the fridge.",
                "outcome_done": True,
                "outcome_truncated": False,
                "step_won": True,
                "oscp_state_before": self._snap(s2),
                "oscp_state_after": self._snap(s3),
            },
        ]

    def test_oscp_trace_net_horizon_and_full_states(self):
        from agent_system.oscp.targets import (
            ASSISTANT_SUFFIX,
            build_cumulative_prefix,
            build_targets,
            parse_target_types,
            validate_oscp_target_environment,
        )

        self.assertEqual(parse_target_types("oscp_trace"), ["oscp_trace"])
        validate_oscp_target_environment("alfworld/AlfredTWEnv", "oscp_trace", record_oscp_state=True)
        validate_oscp_target_environment("alfworld/AlfredTWEnv", "oscp_net", record_oscp_state=True)
        validate_oscp_target_environment("alfworld/AlfredTWEnv", "full_state_trace", record_oscp_state=True)
        validate_oscp_target_environment("Webshop", "oscp_trace", record_oscp_state=True)
        with self.assertRaises(ValueError):
            validate_oscp_target_environment("Webshop", "oscp_net", record_oscp_state=True)
        with self.assertRaises(ValueError):
            validate_oscp_target_environment("Webshop", "full_state_trace", record_oscp_state=True)

        steps = self._make_steps()
        trace_samples = build_targets(steps, "oscp_trace", "alfworld/AlfredTWEnv")
        self.assertEqual(len(trace_samples), 2)
        p0 = json.loads(trace_samples[0]["target"])
        self.assertEqual(len(p0), 2)
        self.assertEqual(p0[0]["add"], [["heated", "apple"]])
        self.assertEqual(p0[1]["add"], [["at", "apple", "fridge"]])
        self.assertEqual(p0[1]["remove"], [["holding", "apple"]])

        # Finite horizon H=1 from step 0 should only include the immediate next state change
        h1_samples = build_targets(steps, "oscp_trace", "alfworld/AlfredTWEnv", horizon=1)
        self.assertEqual(len(json.loads(h1_samples[0]["target"])), 1)
        # Horizon must reject oscp_net and full_state_trace
        with self.assertRaises(ValueError):
            build_targets(steps, "oscp_net", "alfworld/AlfredTWEnv", horizon=1)
        with self.assertRaises(ValueError):
            build_targets(steps, "full_state_trace", "alfworld/AlfredTWEnv", horizon=1)

        # Net difference omits intermediate transitions
        net_samples = build_targets(steps, "oscp_net", "alfworld/AlfredTWEnv")
        net0 = json.loads(net_samples[0]["target"])
        self.assertEqual(net0["add"], [["at", "apple", "fridge"], ["heated", "apple"]])
        self.assertEqual(net0["remove"], [["holding", "apple"]])

        # FullStates positive check: keeps strict future full state snapshots with state_index [2, 3]
        fs_samples = build_targets(steps, "full_state_trace", "alfworld/AlfredTWEnv")
        self.assertEqual(len(fs_samples), 2)
        fs0 = json.loads(fs_samples[0]["target"])
        self.assertEqual(len(fs0), 2)
        self.assertEqual(fs0[0], {"state_index": 2, "facts": [["heated", "apple"], ["holding", "apple"]]})
        self.assertEqual(fs0[1], {"state_index": 3, "facts": [["at", "apple", "fridge"], ["heated", "apple"]]})

        # '<' in fact values must be escaped as literal '\u003c' so special chat tokens cannot leak
        steps_lt = self._make_steps()
        steps_lt[1]["oscp_state_after"]["facts"] = [["holding", "apple"], ["heated", "<|im_end|>"]]
        steps_lt[2]["oscp_state_before"]["facts"] = [["holding", "apple"], ["heated", "<|im_end|>"]]
        steps_lt[2]["oscp_state_after"]["facts"] = [["at", "apple", "fridge"], ["heated", "<|im_end|>"]]
        lt_samples = build_targets(steps_lt, "oscp_trace", "alfworld/AlfredTWEnv")
        self.assertNotIn("<", lt_samples[0]["target"])
        self.assertIn("\\u003c|im_end|>", lt_samples[0]["target"])
        self.assertEqual(json.loads(lt_samples[0]["target"])[0]["add"], [["heated", "<|im_end|>"]])

        # Cumulative prefix ends cleanly with assistant turn header
        prefix = build_cumulative_prefix("System prompt" + ASSISTANT_SUFFIX, steps, 0, trace_samples[0]["instruction"])
        self.assertTrue(prefix.endswith(ASSISTANT_SUFFIX))
        self.assertIn("Interaction step 0", prefix)

        # Missing post-action observation must be rejected
        missing_obs = self._make_steps()
        missing_obs[0]["result_obs"] = None
        self.assertIsNone(
            build_cumulative_prefix("System prompt" + ASSISTANT_SUFFIX, missing_obs, 0, trace_samples[0]["instruction"])
        )

    def test_reversals_noops_and_fail_closed_rejections(self):
        from agent_system.oscp.targets import build_targets

        # Reversal + no-op: trace keeps reversed transitions and drops no-op; net cancels reversal
        s0 = [["closed", "fridge"]]
        s1 = [["opened", "fridge"]]
        s2 = [["opened", "fridge"]]  # no-op step
        s3 = [["closed", "fridge"]]  # reversal back to s0
        rev_steps = [
            {"task_id": "t1", "response_text": "a0", "result_obs": "o0",
             "outcome_done": False, "outcome_truncated": False, "step_won": False,
             "oscp_state_before": self._snap(s0, task_id="t1"), "oscp_state_after": self._snap(s0, task_id="t1")},
            {"task_id": "t1", "response_text": "a1", "result_obs": "o1",
             "outcome_done": False, "outcome_truncated": False, "step_won": False,
             "oscp_state_before": self._snap(s0, task_id="t1"), "oscp_state_after": self._snap(s1, task_id="t1")},
            {"task_id": "t1", "response_text": "a2", "result_obs": "o2",
             "outcome_done": False, "outcome_truncated": False, "step_won": False,
             "oscp_state_before": self._snap(s1, task_id="t1"), "oscp_state_after": self._snap(s2, task_id="t1")},
            {"task_id": "t1", "response_text": "a3", "result_obs": "o3",
             "outcome_done": True, "outcome_truncated": False, "step_won": True,
             "oscp_state_before": self._snap(s2, task_id="t1"), "oscp_state_after": self._snap(s3, task_id="t1")},
        ]
        tr = build_targets(rev_steps, "oscp_trace", "alfworld/AlfredTWEnv")
        self.assertEqual(len(json.loads(tr[0]["target"])), 2)  # open then close; no-op omitted
        # Horizon H=1 counts environment steps: from step 1, next env step is step 2 (no-op) -> []
        h1 = build_targets(rev_steps, "oscp_trace", "alfworld/AlfredTWEnv", horizon=1)
        self.assertEqual(json.loads(h1[1]["target"]), [])
        # Net cancels open + close back to empty diff
        net = build_targets(rev_steps, "oscp_net", "alfworld/AlfredTWEnv")
        self.assertEqual(json.loads(net[0]["target"]), {"add": [], "remove": []})

        # Fail-closed rejections: failed final step, truncated trajectory, or discontinuous state chain
        failed = self._make_steps()
        failed[-1]["step_won"] = False
        self.assertEqual(build_targets(failed, "oscp_trace", "alfworld/AlfredTWEnv"), [])

        truncated = self._make_steps()
        truncated[-1]["outcome_truncated"] = True
        self.assertEqual(build_targets(truncated, "oscp_trace", "alfworld/AlfredTWEnv"), [])

        broken = self._make_steps()
        broken[1]["oscp_state_before"] = self._snap([["at", "apple", "sink"]])
        self.assertEqual(build_targets(broken, "oscp_trace", "alfworld/AlfredTWEnv"), [])

    def test_live_projector_and_webshop_capture_match_parser_contract(self):
        import importlib.util
        from types import SimpleNamespace
        from agent_system.oscp.alfworld_state import AlfworldStateProjector
        from agent_system.oscp.state_changes import parse_snapshot
        from agent_system.oscp.targets import build_targets

        ws_path = REPO_ROOT / "agent_system/environments/env_package/webshop/web_state.py"
        spec = importlib.util.spec_from_file_location("_web_state_direct", ws_path)
        ws_mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ws_mod)
        capture_webshop_state = ws_mod.capture_webshop_state

        def prop(name, *args):
            return SimpleNamespace(
                name=name,
                arguments=[SimpleNamespace(type=t, name=n) for t, n in args],
            )

        id_map = {"agent1": "agent 1", "apple1": "apple 1", "table1": "table 1", "fridge1": "fridge 1"}
        meta = {
            "task_type": "pick_and_place_simple",
            "pddl_params": {"object_target": "Apple", "parent_target": "Fridge", "object_sliced": False},
        }
        base_facts = [
            prop("objecttype", ("object", "apple1"), ("otype", "AppleType")),
            prop("receptacletype", ("receptacle", "fridge1"), ("rtype", "FridgeType")),
        ]
        proj = AlfworldStateProjector("alf-t1", meta, id_map, base_facts, facts_complete=True)
        a0 = proj.snapshot(base_facts + [prop("inreceptacle", ("object", "apple1"), ("receptacle", "table1"))], facts_complete=True)
        a1 = proj.snapshot(base_facts + [prop("holds", ("agent", "agent1"), ("object", "apple1"))], facts_complete=True)
        a2 = proj.snapshot(base_facts + [prop("inreceptacle", ("object", "apple1"), ("receptacle", "fridge1"))], facts_complete=True)
        self.assertIsNotNone(a0)
        self.assertIsNotNone(parse_snapshot(a0, "alfworld"))
        alf_steps = [
            {"task_id": "alf-t1", "response_text": "a", "result_obs": "o",
             "outcome_done": False, "outcome_truncated": False, "step_won": False,
             "oscp_state_before": a0, "oscp_state_after": a1},
            {"task_id": "alf-t1", "response_text": "b", "result_obs": "o2",
             "outcome_done": True, "outcome_truncated": False, "step_won": True,
             "oscp_state_before": a1, "oscp_state_after": a2},
        ]
        alf_targets = build_targets(alf_steps, "oscp_trace", "alfworld/AlfredTWEnv")
        self.assertEqual(len(alf_targets), 1)
        self.assertGreater(alf_targets[0]["n_items"], 0)

        base_url = "http://127.0.0.1:3000"
        w0 = capture_webshop_state({"asin": None, "options": {}}, f"{base_url}/s0",
                                   session_id="s0", base_url=base_url, task_id="42", episode_id="e0", native_done=False)
        w1 = capture_webshop_state({"asin": "B001", "options": {"color": "red"}}, f"{base_url}/item_page/s0/B001",
                                   session_id="s0", base_url=base_url, task_id="42", episode_id="e0", native_done=False)
        w2 = capture_webshop_state({"asin": "B001", "options": {"color": "red"}}, f"{base_url}/done/s0/B001",
                                   session_id="s0", base_url=base_url, task_id="42", episode_id="e0", native_done=True)
        self.assertIsNotNone(w0)
        self.assertIsNotNone(parse_snapshot(w1, "webshop"))
        web_steps = [
            {"task_id": "42", "response_text": "a", "result_obs": "o",
             "outcome_done": False, "outcome_truncated": False, "step_won": False,
             "oscp_state_before": w0, "oscp_state_after": w1},
            {"task_id": "42", "response_text": "b", "result_obs": "o2",
             "outcome_done": True, "outcome_truncated": False, "step_won": True,
             "oscp_state_before": w1, "oscp_state_after": w2},
        ]
        web_targets = build_targets(web_steps, "oscp_trace", "Webshop")
        self.assertEqual(len(web_targets), 1)
        self.assertGreater(web_targets[0]["n_items"], 0)

    def test_append_jsonl_batch_and_public_task_id(self):
        from agent_system.oscp.records import _public_task_id, append_jsonl_batch

        p1 = "/home/alice/alfworld_data/json_2.1.1/valid_unseen/pick_clean_then_place/trial_1/game.tw-pddl"
        p2 = "/mnt/shared/datasets/alfworld/json_2.1.1/valid_unseen/pick_clean_then_place/trial_1/game.tw-pddl"
        self.assertEqual(_public_task_id(p1), _public_task_id(p2))
        self.assertEqual(_public_task_id(p1), "valid_unseen/pick_clean_then_place/trial_1/game.tw-pddl")
        self.assertEqual(_public_task_id("42"), "42")

        with tempfile.TemporaryDirectory() as td:
            fp = os.path.join(td, "sub", "records.jsonl")
            rows = [{"id": i, "val": float(i)} for i in range(16)]
            append_jsonl_batch(fp, rows)
            loaded = [json.loads(line) for line in Path(fp).read_text().splitlines()]
            self.assertEqual(loaded, rows)

    def test_horizon_fixed_eligibility_and_overflow_guard(self):
        try:
            import numpy as np
            import torch
        except ImportError:
            self.skipTest("torch/numpy not installed in this Python")

        from types import ModuleType
        from unittest.mock import patch
        from agent_system.oscp.batch import build_oscp_batch
        from agent_system.oscp.targets import ASSISTANT_SUFFIX

        class _StubProto:
            def __init__(self, tensors, non_tensors=None):
                self.batch = tensors
                self.non_tensor_batch = non_tensors or {}

            @classmethod
            def from_dict(cls, tensors, non_tensors=None):
                return cls(tensors, non_tensors)

        class DummyTok:
            pad_token_id = 0

            def convert_tokens_to_ids(self, tok):
                return 99

            def encode(self, text, add_special_tokens=False):
                return [ord(c) % 90 + 1 for c in text]

            def decode(self, ids, skip_special_tokens=False):
                return "System task" + ASSISTANT_SUFFIX

        steps = self._make_steps()
        n_steps = len(steps)
        prompts = torch.ones((n_steps, 4), dtype=torch.long)
        responses = torch.ones((n_steps, 2), dtype=torch.long)
        attn = torch.ones((n_steps, 6), dtype=torch.long)
        batch = _StubProto(
            tensors={"prompts": prompts, "responses": responses, "attention_mask": attn},
            non_tensors={
                "traj_uid": np.array(["tr-0"] * n_steps, dtype=object),
                "uid": np.array(["grp-0"] * n_steps, dtype=object),
                "step_idx": np.array([0, 1, 2], dtype=object),
                "episode_rewards": np.array([10.0] * n_steps, dtype=object),
                "rewards": np.array([0.0, 0.0, 10.0], dtype=object),
                "task_id": np.array(["task-1"] * n_steps, dtype=object),
                "result_obs": np.array([s["result_obs"] for s in steps], dtype=object),
                "outcome_done": np.array([s["outcome_done"] for s in steps], dtype=bool),
                "outcome_truncated": np.array([s["outcome_truncated"] for s in steps], dtype=bool),
                "step_won": np.array([s["step_won"] for s in steps], dtype=object),
                "oscp_state_before": np.array([s["oscp_state_before"] for s in steps], dtype=object),
                "oscp_state_after": np.array([s["oscp_state_after"] for s in steps], dtype=object),
            },
        )
        tok = DummyTok()
        stub_verl = ModuleType("verl")
        stub_verl.DataProto = _StubProto
        with patch.dict(sys.modules, {"verl": stub_verl}):
            full_trace = build_oscp_batch(
                batch, tok,
                {"env_name": "alfworld/AlfredTWEnv", "targets": "oscp_trace",
                 "max_prefix_len": 4096, "max_target_len": 80, "group_norm": True},
                world_size=1, rng=np.random.RandomState(0),
            )
            h1_trace = build_oscp_batch(
                batch, tok,
                {"env_name": "alfworld/AlfredTWEnv", "targets": "oscp_trace", "horizon": 1,
                 "max_prefix_len": 4096, "max_target_len": 80, "group_norm": True},
                world_size=1, rng=np.random.RandomState(0),
            )
            self.assertEqual(full_trace[1]["oscp/n_samples_built"], 1.0)
            self.assertEqual(full_trace[1]["oscp/n_samples_built"], h1_trace[1]["oscp/n_samples_built"])
            self.assertEqual(full_trace[1]["oscp/oscp_trace_drop_toolong"], h1_trace[1]["oscp/oscp_trace_drop_toolong"])
            with self.assertRaises(ValueError):
                build_oscp_batch(
                    batch, tok,
                    {"env_name": "alfworld/AlfredTWEnv", "targets": "oscp_net", "horizon": 1,
                     "max_prefix_len": 4096, "max_target_len": 256, "group_norm": True},
                    world_size=1, rng=np.random.RandomState(0),
                )


class TestOSCPTargetOnlyLogitsEquivalence(unittest.TestCase):
    def test_qwen2_target_only_matches_dense_loss_and_grads(self):
        """Verify Qwen2 target-only LM-head projection matches dense CE in loss and gradients."""
        try:
            import torch
            import torch.nn.functional as F
            from transformers import Qwen2Config, Qwen2ForCausalLM
        except ImportError:
            self.skipTest("torch/transformers not installed in this Python")

        from verl.workers.actor.oscp_target_logits import target_only_log_probs, validate_mode

        torch.manual_seed(7)
        cfg = Qwen2Config(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=64,
        )
        m_dense = Qwen2ForCausalLM(cfg).eval()
        m_sel = Qwen2ForCausalLM(cfg).eval()
        m_sel.load_state_dict(m_dense.state_dict())

        validate_mode(m_sel, use_remove_padding=True, sequence_parallel_size=1, use_fused_kernels=False)

        bsz, seqlen, resp_len = 2, 12, 4
        input_ids = torch.randint(1, cfg.vocab_size, (bsz, seqlen), dtype=torch.long)
        attention_mask = torch.tensor([
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0],
            [0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
        ], dtype=torch.long)
        position_ids = (attention_mask.cumsum(-1) - 1).clamp(min=0)
        responses = input_ids[:, -resp_len:]
        aux_loss_mask = torch.tensor([
            [1.0, 1.0, 1.0, 0.0],
            [0.5, 0.5, 0.5, 0.5],
        ], dtype=torch.float32)

        def logprobs_fn(logits, labels, inplace_backward=True):
            return F.log_softmax(logits, dim=-1).gather(-1, labels.unsqueeze(-1)).squeeze(-1)

        # Dense packed baseline
        indices = attention_mask.reshape(-1).nonzero(as_tuple=False).squeeze(1)
        packed_ids = input_ids.reshape(-1).index_select(0, indices).unsqueeze(0)
        packed_pos = position_ids.reshape(-1).index_select(0, indices).unsqueeze(0)
        packed_labels = torch.roll(packed_ids, shifts=-1, dims=1).squeeze(0)
        out_d = m_dense(input_ids=packed_ids, attention_mask=None, position_ids=packed_pos, use_cache=False)
        lp_d_flat = logprobs_fn(out_d.logits.squeeze(0), packed_labels)
        lp_d = lp_d_flat.new_zeros(bsz * seqlen).scatter(0, indices, lp_d_flat).view(bsz, seqlen)[:, -resp_len - 1 : -1]

        # Target-only helper
        lp_s = target_only_log_probs(
            m_sel,
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "position_ids": position_ids,
                "responses": responses,
                "aux_loss_mask": aux_loss_mask,
            },
            logprobs_fn=logprobs_fn,
        )

        active = aux_loss_mask > 0
        self.assertLess((lp_d[active] - lp_s[active]).abs().max().item(), 1e-5)

        denom = active.sum().float()
        loss_d = -(lp_d * aux_loss_mask).sum() / denom
        loss_s = -(lp_s * aux_loss_mask).sum() / denom
        self.assertLess((loss_d - loss_s).abs().item(), 1e-5)

        loss_d.backward()
        loss_s.backward()
        for (n1, p1), (n2, p2) in zip(m_dense.named_parameters(), m_sel.named_parameters()):
            self.assertEqual(n1, n2)
            self.assertLess((p1.grad - p2.grad).abs().max().item(), 1e-5, f"grad mismatch on {n1}")


class TestMainTableConfigsAndAlignment(unittest.TestCase):
    EXPECTED_SCRIPTS = {
        "run_alfworld_grpo.sh": (32, 32, 32, 256),
        "run_alfworld_paw.sh": (32, 32, 32, 256),
        "run_alfworld_oscp.sh": (32, 32, 32, 256),
        "run_webshop_grpo.sh": (8, 16, 16, 128),
        "run_webshop_paw.sh": (8, 16, 16, 128),
        "run_webshop_oscp.sh": (8, 16, 16, 128),
    }

    def _parse_scripts(self):
        parsed = {}
        for script_name, (exp_actor, exp_rollout, exp_ref, exp_lcm) in self.EXPECTED_SCRIPTS.items():
            txt = (REPO_ROOT / "examples" / "oscp" / script_name).read_text(encoding="utf-8")
            self.assertIn("actor_rollout_ref.rollout.tensor_model_parallel_size=2", txt, script_name)
            self.assertIn("actor_rollout_ref.rollout.gpu_memory_utilization=0.6", txt, script_name)
            self.assertIn("actor_rollout_ref.rollout.enable_chunked_prefill=False", txt, script_name)
            self.assertIn("actor_rollout_ref.rollout.max_num_batched_tokens=8192", txt, script_name)
            self.assertIn("actor_rollout_ref.rollout.max_num_seqs=1024", txt, script_name)
            self.assertIn("actor_rollout_ref.ref.fsdp_config.param_offload=True", txt, script_name)
            if "oscp.sh" in script_name:
                self.assertIn("oscp.micro_batch_size_per_gpu=8", txt, script_name)
                self.assertIn("oscp.target_only_logits=True", txt, script_name)

            m_gpus = re.search(r"trainer\.n_gpus_per_node=(\d+)", txt)
            m_nodes = re.search(r"trainer\.nnodes=(\d+)", txt)
            m_actor = re.search(r"actor_rollout_ref\.actor\.ppo_micro_batch_size_per_gpu=(\d+)", txt)
            m_rollout = re.search(r"actor_rollout_ref\.rollout\.log_prob_micro_batch_size_per_gpu=(\d+)", txt)
            m_ref = re.search(r"actor_rollout_ref\.ref\.log_prob_micro_batch_size_per_gpu=(\d+)", txt)
            self.assertIsNotNone(m_gpus, f"{script_name} missing n_gpus_per_node")
            self.assertIsNotNone(m_nodes, f"{script_name} missing nnodes")
            self.assertIsNotNone(m_actor, f"{script_name} missing ppo_micro_batch_size_per_gpu")
            self.assertIsNotNone(m_rollout, f"{script_name} missing rollout.log_prob_micro_batch_size_per_gpu")
            self.assertIsNotNone(m_ref, f"{script_name} missing ref.log_prob_micro_batch_size_per_gpu")
            n_gpus, nnodes = int(m_gpus.group(1)), int(m_nodes.group(1))
            actor_mb, rollout_mb, ref_mb = int(m_actor.group(1)), int(m_rollout.group(1)), int(m_ref.group(1))
            self.assertEqual((actor_mb, rollout_mb, ref_mb), (exp_actor, exp_rollout, exp_ref), script_name)
            lcm = math.lcm(actor_mb * n_gpus * nnodes, rollout_mb * n_gpus * nnodes, ref_mb * n_gpus * nnodes)
            self.assertEqual(lcm, exp_lcm, f"{script_name} adjust_batch LCM={lcm} != {exp_lcm}")
            parsed[script_name] = (n_gpus, nnodes, actor_mb, rollout_mb, ref_mb)
        return parsed

    def test_static_main_table_scripts_and_yaml_configs(self):
        """Static check of the 6 main-table scripts, LCM alignment, and OSCP YAML defaults."""
        ppo_yaml = (REPO_ROOT / "verl/trainer/config/ppo_trainer.yaml").read_text(encoding="utf-8")
        self.assertIn("\noscp:\n", ppo_yaml)
        self.assertIn("targets: oscp_trace", ppo_yaml)
        self.assertIn("horizon: null", ppo_yaml)
        self._parse_scripts()

    def test_adjust_batch_alignment_runtime(self):
        """Runtime check of adjust_batch() padding alignment for ALFWorld (256) and WebShop (128)."""
        parsed_configs = self._parse_scripts()
        try:
            import numpy as np
            import torch
            from verl import DataProto
            from agent_system.multi_turn_rollout.utils import adjust_batch
        except ImportError as exc:
            self.skipTest(f"torch/verl not installed in this Python: {exc}")

        from types import SimpleNamespace

        def _make_cfg(n_gpus, nnodes, actor_mb, rollout_mb, ref_mb):
            return SimpleNamespace(
                trainer=SimpleNamespace(n_gpus_per_node=n_gpus, nnodes=nnodes),
                algorithm=SimpleNamespace(use_kl_in_reward=False),
                actor_rollout_ref=SimpleNamespace(
                    actor=SimpleNamespace(use_kl_loss=True, ppo_micro_batch_size_per_gpu=actor_mb, ppo_mini_batch_size=actor_mb * n_gpus),
                    rollout=SimpleNamespace(log_prob_micro_batch_size_per_gpu=rollout_mb),
                    ref=SimpleNamespace(log_prob_micro_batch_size_per_gpu=ref_mb),
                ),
            )

        def _make_dp(n_rows):
            return DataProto.from_dict(
                tensors={"input_ids": torch.arange(n_rows, dtype=torch.long).unsqueeze(1)},
                non_tensors={"row_id": np.arange(n_rows, dtype=object)},
            )

        alf_cfg = _make_cfg(*parsed_configs["run_alfworld_oscp.sh"])
        self.assertEqual(len(adjust_batch(alf_cfg, _make_dp(2304), mode="copy")), 2304)
        self.assertEqual(len(adjust_batch(alf_cfg, _make_dp(2305), mode="copy")), 2560)

        web_cfg = _make_cfg(*parsed_configs["run_webshop_oscp.sh"])
        self.assertEqual(len(adjust_batch(web_cfg, _make_dp(128), mode="copy")), 128)
        self.assertEqual(len(adjust_batch(web_cfg, _make_dp(129), mode="copy")), 256)

    def test_global_token_weighted_kl_reduction(self):
        """Verify global token-weighted reduction across ranks: (0*1 + 1*3)/(1+3) = 0.75."""
        try:
            import torch
            from verl.workers.actor.dp_actor import reduce_global_token_weighted_mean
        except ImportError as exc:
            self.skipTest(f"torch/verl not installed in this Python: {exc}")

        rank_stats = [(0.0 * 1, 1.0), (1.0 * 3, 3.0)]

        def _fake_all_reduce_sum(buf: torch.Tensor):
            buf[0] = sum(w for w, _ in rank_stats)
            buf[1] = sum(t for _, t in rank_stats)

        reduced = reduce_global_token_weighted_mean(
            rank_stats[0][0],
            rank_stats[0][1],
            all_reduce_fn=_fake_all_reduce_sum,
        )
        self.assertAlmostEqual(reduced, 0.75, places=12)
        self.assertEqual(reduce_global_token_weighted_mean(0.0, 0.0), 0.0)


if __name__ == "__main__":
    unittest.main()
