# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import os
import yaml
import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import torchvision.transforms as T
import ray

from agent_system.environments.env_package.alfworld.alfworld.agents.environment import get_environment

ALF_ACTION_LIST=["pass", "goto", "pick", "put", "open", "close", "toggle", "heat", "clean", "cool", "slice", "inventory", "examine", "look"]
# ALF_ITEM_LIST =

def load_config_file(path):
    assert os.path.exists(path), "Invalid config file"
    with open(path) as reader:
        config = yaml.safe_load(reader)
    return config

def get_obs_image(env):
    transform = T.Compose([T.ToTensor()])
    current_frames = env.get_frames()
    image_tensors = [transform(i).cuda() for i in current_frames]
    for i in range(len(image_tensors)):
        image_tensors[i] = image_tensors[i].permute(1, 2, 0)
        image_tensors[i]*= 255
        image_tensors[i] = image_tensors[i].int()
        image_tensors[i] = image_tensors[i][:,:,[2,1,0]]
    image_tensors = torch.stack(image_tensors, dim=0)
    return image_tensors

def compute_reward(info, multi_modal=False):
    if multi_modal:
        reward = 10.0 * float(info['won']) + float(info['goal_condition_success_rate'])
    else:
        reward = 10.0 * float(info['won'])
    return reward

class AlfworldWorker:
    """
    Ray remote actor that replaces the worker function.
    Each actor holds one environment instance.
    """
    
    def __init__(self, config, seed, base_env):
        self.record_oscp_state = config['env'].get('record_oscp_state', False) is True
        self._oscp_previous = None
        self.env = base_env.init_env(batch_size=1)  # Each worker holds only one sub-environment
        self.env.seed(seed)
    
    def step(self, action):
        """Execute a step in the environment"""
        actions = [action] 
        
        obs, scores, dones, infos = self.env.step(actions)
        if self.record_oscp_state:
            self._capture_oscp(infos, terminal=bool(dones[0]))
        infos['observation_text'] = obs
        return obs, scores, dones, infos
    
    def reset(self):
        """Reset the environment"""
        obs, infos = self.env.reset()
        if self.record_oscp_state:
            self._oscp_previous = None
            self._capture_oscp(infos)
        infos['observation_text'] = obs
        return obs, infos

    def _capture_oscp(self, infos, terminal=False):
        from copy import deepcopy
        values = infos.pop('extra.oscp_state', None)
        infos.pop('extra.oscp_terminal', None)
        transition_values = infos.pop('extra.oscp_transition', None)
        reasons = infos.pop('extra.oscp_state_reason', [None])
        infos['oscp_state_reason'] = reasons if isinstance(reasons, (list, tuple)) and len(reasons) == 1 else ['missing metadata']
        snapshot = values[0] if isinstance(values, (list, tuple)) and len(values) == 1 else None
        if terminal and not (isinstance(transition_values, (list, tuple)) and
                             len(transition_values) == 1 and transition_values[0] is True):
            snapshot = None  # Never mistake an auto-reset state for terminal truth.
            infos['oscp_state_reason'] = ['terminal transition metadata missing or reset']
        # Outer TimeLimit may set done=True while inner engine done=False;
        # a true step marker still proves capture preceded any reset.
        # Raw engine objects and bookkeeping facts never leave the worker.
        infos.pop('facts', None)
        infos['oscp_state_before'] = [deepcopy(self._oscp_previous)]
        infos['oscp_state_after'] = [deepcopy(snapshot)]
        self._oscp_previous = deepcopy(snapshot)
    
    def reseed(self, seed):
        """Re-seed the environment for a new evaluation run"""
        self.env.seed(seed)

    def close(self):
        """Synchronously close TextWorld and its nested async environment resources."""
        if self.env is not None:
            self.env.close()
            self.env = None
        return True

    def getobs(self):
        """Get current observation image"""
        image = get_obs_image(self.env)
        image = image.cpu()
        return image



class AlfworldEnvs(gym.Env):
    def __init__(self, alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
        super().__init__()
        self._closed = False
        self.workers = []

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()
            
        eval_dataset = env_kwargs.get('eval_dataset', 'eval_in_distribution')
        config = load_config_file(alf_config_path)
        config['env']['record_oscp_state'] = env_kwargs.get('record_oscp_state', False) is True
        env_type = config['env']['type']
        base_env = get_environment(env_type)(config, train_eval='train' if is_train else eval_dataset)
        self.multi_modal = (env_type == 'AlfredThorEnv')
        self.num_processes = env_num * group_n
        self.group_n = group_n

        # Create Ray remote actors instead of processes
        worker_class = AlfworldWorker
        env_worker = ray.remote(**resources_per_worker)(worker_class)
        self.split_game_files = sorted(base_env.game_files)
        # Deterministic full-split evaluation: one fixed game per worker (oscp final eval).
        fixed_games = env_kwargs.get('fixed_game_files', None)
        if fixed_games is not None:
            from copy import copy
            assert len(fixed_games) == self.num_processes, (len(fixed_games), self.num_processes)
            assert set(fixed_games).issubset(set(base_env.game_files)), 'fixed games outside split'
        self.workers = []
        for i in range(self.num_processes):
            worker_base = base_env
            if fixed_games is not None:
                worker_base = copy(base_env)
                worker_base.game_files = [fixed_games[i]]
                worker_base.num_games = 1
            worker = env_worker.remote(config, seed + (i // self.group_n), worker_base)
            self.workers.append(worker)

        self.prev_admissible_commands = [None for _ in range(self.num_processes)]

    def reseed(self, seed):
        """Re-seed all workers for a new evaluation run"""
        futures = []
        for i, worker in enumerate(self.workers):
            futures.append(worker.reseed.remote(seed + (i // self.group_n)))
        ray.get(futures)

    def step(self, actions):
        assert len(actions) == self.num_processes, \
            "The num of actions must be equal to the num of processes"

        # Send step commands to all workers
        futures = []
        for i, worker in enumerate(self.workers):
            future = worker.step.remote(actions[i])
            futures.append(future)

        # Collect results
        text_obs_list = []
        image_obs_list = []
        rewards_list = []
        dones_list = []
        info_list = []

        results = ray.get(futures)
        for i, (obs, scores, dones, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0]

            text_obs_list.append(obs[0])
            dones_list.append(dones[0])
            info_list.append(info)

            self.prev_admissible_commands[i] = info['admissible_commands']
            rewards_list.append(compute_reward(info, self.multi_modal))

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, rewards_list, dones_list, info_list

    def reset(self):
        """
        Send the reset command to all workers at once and collect initial obs/info from each environment.
        """
        text_obs_list = []
        image_obs_list = []
        info_list = []

        # Send reset commands to all workers
        futures = []
        for worker in self.workers:
            future = worker.reset.remote()
            futures.append(future)

        # Collect results
        results = ray.get(futures)
        for i, (obs, info) in enumerate(results):
            for k in info.keys():
                info[k] = info[k][0] 
            text_obs_list.append(obs[0])
            self.prev_admissible_commands[i] = info['admissible_commands']
            info_list.append(info)

        if self.multi_modal:
            image_obs_list = self.getobs()
        else:
            image_obs_list = None

        return text_obs_list, image_obs_list, info_list

    def getobs(self):
        """
        Ask each worker to return its current frame image.
        Usually needed only for multi-modal environments; otherwise can return None.
        """
        futures = []
        for worker in self.workers:
            future = worker.getobs.remote()
            futures.append(future)

        images = ray.get(futures)
        return images

    @property
    def get_admissible_commands(self):
        """
        Simply return the prev_admissible_commands stored by the main process.
        You could also design it to fetch after each step or another method.
        """
        return self.prev_admissible_commands

    def close(self):
        """Drain nested environments before killing actors; safe to call repeatedly.

        Killing a Ray actor first bypasses TextWorld's close/join lifecycle. Never
        auto-initialize Ray during teardown (including interpreter shutdown).
        """
        if getattr(self, '_closed', False):
            return
        workers = list(getattr(self, 'workers', ()))
        if not ray.is_initialized():
            self.workers = []
            self.prev_admissible_commands = []
            self._closed = True
            return
        errors = []
        futures = []
        for worker in workers:
            try:
                futures.append(worker.close.remote())
            except Exception as exc:
                errors.append(exc)
        # Await EVERY close even if another worker failed, before any ray.kill.
        for future in futures:
            try:
                ray.get(future)
            except Exception as exc:
                errors.append(exc)
        for worker in workers:
            try:
                ray.kill(worker, no_restart=True)
            except Exception as exc:
                errors.append(exc)
        self.workers = []
        self.prev_admissible_commands = []
        self._closed = True
        if errors:
            raise RuntimeError('ALFWorld worker teardown failed: ' + '; '.join(
                f'{type(exc).__name__}: {exc}' for exc in errors))

def build_alfworld_envs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train=True, env_kwargs={}):
    return AlfworldEnvs(alf_config_path, seed, env_num, group_n, resources_per_worker, is_train, env_kwargs)