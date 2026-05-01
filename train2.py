import os
from sbx import PPO
from sim_gym2 import MissileEnv 
from stable_baselines3.common.vec_env import SubprocVecEnv,VecFrameStack, DummyVecEnv
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.utils import set_random_seed 
from stable_baselines3.common.utils import get_linear_fn
from typing import Callable

def make_env(rank, curriculum_steps, seed=99):
    def _init():

        env=MissileEnv(local_curriculum_steps=curriculum_steps)
        env=Monitor(env)
        
        env.reset(seed=seed + rank) 
        
        return env
    return _init

if __name__ == '__main__':
    num_cpu = 8        
    total_training_steps = 40_000_000
    save_every_x_steps = 5_000_000
    steps_per_env = total_training_steps // num_cpu

    local_curriculum_length = int(steps_per_env * 0.75)
    env = SubprocVecEnv([make_env(i,local_curriculum_length) for i in range(num_cpu)])
    env = VecFrameStack(env, n_stack=4) 


    save_freq_per_env = save_every_x_steps // num_cpu
    
    checkpoint_callback = CheckpointCallback(
        save_freq=save_freq_per_env,
        save_path="./missile_checkpoints/", 
        name_prefix="R8_128_10_20g_NormalBounds"
    )

    eval_env=DummyVecEnv([make_env(rank=999, curriculum_steps=1)])
    
    eval_env=VecFrameStack(eval_env, n_stack=4) 

    eval_freq_per_env = 250_000//num_cpu 
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path='./missile_checkpoints/best/',
        log_path='./missile_tensorboard/eval_results/',
        eval_freq=eval_freq_per_env,
        deterministic=True, 
        render=False,
        n_eval_episodes=100
        
    )

    policy_kwargs = dict(
    net_arch=dict(pi=[128,128], vf=[128,128]),              
    )
    original_n_steps = 8192 * 2
    adjusted_n_steps = original_n_steps // num_cpu
    def get_step_fn(start_lr: float, end_lr: float, drop_fraction: float) -> Callable[[float], float]:
        #Returns a learning rate schedule that drops from start_lr to end_lr 
       # once a specific fraction of training is complete.
        def step_fn(progress_remaining: float) -> float:
            progress_completed = 1.0 - progress_remaining
            
            if progress_completed < drop_fraction:
                return start_lr
            else:
                return end_lr
        return step_fn    
    ##there is also get_linear_fcn for ramping stuff
    lr_schedule = get_step_fn(start_lr=3e-4, end_lr=1e-5, drop_fraction=0.75)

    model = PPO(
        "MlpPolicy", 
        env, 
        policy_kwargs=policy_kwargs,
        verbose=1, 
        use_sde=True,
        sde_sample_freq=20,
        ent_coef=0.005,
        learning_rate=lr_schedule, 
        gamma=1.0,         
        n_steps=adjusted_n_steps,       
        batch_size=1024,
        tensorboard_log="./missile_tensorboard/" 
    )

    print("Training started,tensorboard --logdir ./missile_tensorboard/")
    
    model.learn(
        total_timesteps=total_training_steps, 
        callback=[checkpoint_callback,eval_callback]
    )
    
    print("Training complete")