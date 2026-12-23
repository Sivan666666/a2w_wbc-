"""Frozen production speed mode; validated in same-card opposite-order benchmark."""
MODE = 'comreward'
SPEC = dict(profile='full_speed_comreward_v1',benchmark_commit='038378832984411c664efe9342bbdb81b47e35e1',mode=MODE,com_randomization='startup only; cache after randomization',reward_cache='one reward.compute call',auxiliary_fusion='shared graph',solve_ex='deferred status checked before PPO update',ppo='unchanged')
def rollout_fast(): return MODE in ('rollout', 'full', 'async', 'comcache', 'comreward')
def update_fast(): return MODE in ('full', 'async', 'comcache', 'comreward')

def async_solve(): return MODE in ("async", "comcache", "comreward")

def cache_com(): return MODE in ("comcache", "comreward")
def cache_reward(): return MODE == "comreward"
