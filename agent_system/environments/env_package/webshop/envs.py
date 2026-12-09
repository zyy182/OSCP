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

import ray
import numpy as np


class WebshopWorker:
    """Ray remote actor that replaces the worker function.
    Each actor hosts a *WebAgentTextEnv* instance.
    """
    
    def __init__(self, seed, env_kwargs):
        self.env_kwargs = dict(env_kwargs)
        self._build_env(seed)

    def _build_env(self, seed):
        # Lazy import avoids CUDA initialisation issues
        import sys
        import os
        import gym
        project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), 'webshop'))
        sys.path.append(project_root)
        from web_agent_site.envs import WebAgentTextEnv  # noqa: WPS433 (runtime import)
        
        env_kwargs = dict(self.env_kwargs)
        env_kwargs['seed'] = seed
        env_kwargs.setdefault('goal_seed', 0)
        self.env = gym.make('WebAgentTextEnv-v0', **env_kwargs)
        from web_agent_site.goal_catalog import content_sha256
        self._goal_hashes = [content_sha256(g) for g in self.env.server.goals]
        self._catalog_sha256 = content_sha256(self._goal_hashes)
        self._prices_sha256 = content_sha256(self.env.server.product_prices)
        self._episode_goal_sha256 = None
    
    def step(self, action):
        """Execute a step in the environment"""
        obs, reward, done, info = self.env.step(action)
        info = dict(info or {})  # make a *copy* so we can mutate safely
        info['available_actions'] = self.env.get_available_actions()
        info['task_score'] = reward
        info['goal_sha256'] = self._episode_goal_sha256

        # Redefine reward. We only use rule-based reward - win for 10, lose for 0.
        if done and reward == 1.0:
            info['won'] = True
            reward = 10.0
        else:
            info['won'] = False
            reward = 0

        return obs, reward, done, info
    
    def reset(self, idx):
        """Reset the environment with given session index"""
        obs, info = self.env.reset(session=idx)
        info = dict(info or {})
        info['available_actions'] = self.env.get_available_actions()
        info['won'] = False
        info['goal_idx'] = int(idx)
        self._episode_goal_sha256 = self._goal_hashes[int(idx)]
        info['goal_sha256'] = self._episode_goal_sha256
        return obs, info
    
    def render(self, mode_for_render):
        """Render the environment"""
        rendered = self.env.render(mode=mode_for_render)
        return rendered
    
    def get_available_actions(self):
        """Get available actions"""
        return self.env.get_available_actions()
    
    def get_goals(self):
        """Get environment goals"""
        return self.env.server.goals

    def get_goal_manifest(self):
        """Return dataset digest metadata; no product or goal text enters policy prompts."""
        return {'catalog_sha256': self._catalog_sha256,
                'prices_sha256': self._prices_sha256, 'n_goals': len(self._goal_hashes),
                'goal_seed': int(self.env_kwargs.get('goal_seed', 0))}

    def get_goal_hashes(self):
        return list(self._goal_hashes)

    def reseed(self, seed):
        """Recreate the environment with a new runtime seed and unchanged catalogue."""
        self.env.close()
        self._build_env(seed)
    
    def close(self):
        """Close the environment"""
        self.env.close()


# -----------------------------------------------------------------------------
# Vectorised Ray environment --------------------------------------------------
# -----------------------------------------------------------------------------



class WebshopMultiProcessEnv:
    """A vectorised, Ray-based wrapper around *WebAgentTextEnv*.

    ``info`` dictionaries returned by :py:meth:`step` **and** :py:meth:`reset`
    automatically contain the key ``'available_actions'`` so downstream RL code
    can obtain the *legal* action set without extra IPC overhead.
    """
    def __init__(
        self,
        seed: int,
        env_num: int,
        group_n: int,
        resources_per_worker: dict,
        is_train: bool = True,
        env_kwargs: dict = None,
    ) -> None:
        super().__init__()

        # Initialize Ray if not already initialized
        if not ray.is_initialized():
            ray.init()

        self.group_n = group_n
        self.env_num = env_num
        self.num_processes = env_num * group_n
        self.is_train = is_train
        if not is_train: assert group_n == 1

        self.seed = seed
        self._rng = np.random.RandomState(seed)

        self._env_kwargs = env_kwargs if env_kwargs is not None else {'observation_mode': 'text', 'num_products': None}

        worker_class = WebshopWorker
        env_worker = ray.remote(**resources_per_worker)(worker_class)
        self._workers = []
        for i in range(self.num_processes):
            worker = env_worker.remote(seed + (i // self.group_n), self._env_kwargs)
            self._workers.append(worker)

        # Get goals from the first worker
        goals_future = self._workers[0].get_goals.remote()
        goals = ray.get(goals_future)
        manifests = ray.get([w.get_goal_manifest.remote() for w in self._workers])
        if not all(m == manifests[0] for m in manifests):
            raise ValueError('WebShop workers disagree on goal catalogue or product prices')
        self.goal_manifest = manifests[0]
        self.goal_hashes = ray.get(self._workers[0].get_goal_hashes.remote())

        # ------- original ----------#
        # if args.num is None:
        #     if split == 'test':
        #         self.goal_idxs = range(500)
        #     elif split == 'eval':
        #         self.goal_idxs = range(500, 1500)
        #     elif split == 'train':
        #         self.goal_idxs = range(1500, len(self.env.server.goals))
        # else:
        #     self.goal_idxs = range(len(self.env.server.goals))

        from .webshop.web_agent_site.goal_catalog import canonical_goal_splits
        train_idxs, eval_idxs, excluded = canonical_goal_splits(self.goal_hashes)
        self.excluded_train_goal_idxs = excluded
        self.goal_idxs = train_idxs if self.is_train else eval_idxs
        self.goal_split_summary = {
            'train_count': len(train_idxs), 'eval_count': len(eval_idxs),
            'excluded_train_indices': excluded,
            'unique_catalog_contents': len(set(self.goal_hashes)),
            'duplicate_catalog_entries': len(self.goal_hashes) - len(set(self.goal_hashes)),
        }
        print(f'WebShop canonical split: {self.goal_split_summary}')

    def reseed(self, seed):
        """Re-seed validation sampling and worker environments."""
        self.seed = seed
        self._rng = np.random.RandomState(seed)
        futures = []
        for i, worker in enumerate(self._workers):
            futures.append(worker.reseed.remote(seed + (i // self.group_n)))
        ray.get(futures)
        manifests = ray.get([w.get_goal_manifest.remote() for w in self._workers])
        if not all(m == self.goal_manifest for m in manifests):
            raise ValueError('WebShop reseed changed the canonical task catalogue')

    # ------------------------------------------------------------------
    # Base API ----------------------------------------------------------
    # ------------------------------------------------------------------

    def step(self, actions: list[str]):
        if len(actions) != self.num_processes:
            raise ValueError(
                f'Expected {self.num_processes} actions, got {len(actions)}',
            )

        # Send step commands to all workers
        futures = []
        for worker, action in zip(self._workers, actions):
            future = worker.step.remote(action)
            futures.append(future)

        # Collect results
        results = ray.get(futures)
        obs_list, reward_list, done_list, info_list = [], [], [], []
        for obs, reward, done, info in results:
            obs_list.append(obs)
            reward_list.append(reward)
            done_list.append(done)
            info_list.append(info)

        return obs_list, reward_list, done_list, info_list

    def set_forced_goals(self, idxs):
        """Deterministic evaluation (oscp final eval): the next reset() uses exactly
        these goal indices (one per worker) instead of random sampling."""
        if idxs is not None:
            assert len(idxs) == self.num_processes, (len(idxs), self.num_processes)
        self._forced_goals = None if idxs is None else [int(i) for i in idxs]

    def reset(self):
        forced = getattr(self, '_forced_goals', None)
        if forced is not None:
            idx = list(forced)
        else:
            idx = self._rng.choice(self.goal_idxs, size=self.env_num, replace=False)
            idx = np.repeat(idx, self.group_n).tolist()

        futures = [worker.reset.remote(i) for worker, i in zip(self._workers, idx)]
        results = ray.get(futures)
        obs_list, info_list = [], []
        for obs, info in results:
            obs_list.append(obs)
            info_list.append(info)
        return obs_list, info_list
    # ------------------------------------------------------------------
    # Convenience helpers ----------------------------------------------
    # ------------------------------------------------------------------

    def render(self, mode: str = 'text', env_idx: int = None):
        if env_idx is not None:
            future = self._workers[env_idx].render.remote(mode)
            return ray.get(future)

        futures = []
        for worker in self._workers:
            future = worker.render.remote(mode)
            futures.append(future)
        
        return ray.get(futures)

    # ------------------------------------------------------------------
    # Clean‑up ----------------------------------------------------------
    # ------------------------------------------------------------------

    def close(self):
        if getattr(self, '_closed', False):
            return

        # Close all workers and kill Ray actors
        close_futures = []
        for worker in self._workers:
            future = worker.close.remote()
            close_futures.append(future)
        
        # Wait for all workers to close
        ray.get(close_futures)
        
        # Kill all Ray actors
        for worker in self._workers:
            ray.kill(worker)
            
        self._closed = True

    def __del__(self):  # noqa: D401
        # Never auto-start a fresh Ray runtime while Python is shutting down.
        try:
            if ray.is_initialized() and hasattr(self, '_workers'):
                self.close()
        except Exception:
            pass  # explicit close() still propagates errors; destructor is best-effort


# -----------------------------------------------------------------------------
# Factory helper --------------------------------------------------------------
# -----------------------------------------------------------------------------

def build_webshop_envs(
    seed: int,
    env_num: int,
    group_n: int,
    resources_per_worker: dict,
    is_train: bool = True,
    env_kwargs: dict = None,
):
    """Mirror *build_sokoban_envs* so higher‑level code can swap seamlessly."""
    return WebshopMultiProcessEnv(
        seed=seed,
        env_num=env_num,
        group_n=group_n,
        resources_per_worker=resources_per_worker,
        is_train=is_train,
        env_kwargs=env_kwargs,
    )
