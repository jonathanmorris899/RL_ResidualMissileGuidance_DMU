import gymnasium as gym
import numpy as np
import py6dof

class MissileEnv(gym.Env):
    def __init__(self, local_curriculum_steps):
        super().__init__()
        self.env = py6dof.SimEnv()
        self.action_space = gym.spaces.Box(low=-1, high=1, shape=(2,), dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=-np.inf, high=np.inf, shape=(13,), dtype=np.float32)

        self.bounds = {
            "amp_g": (1.0, 3.0),           
            "period_s": (2.0, 10.0),  
            "cycles_N": (1.0,10.0),      
            "target_az": (160.0, 200.0),   
            "start_range": (10000.0, 15000.0), 
            "manu_range": (6000.0, 9000.0),    
            "alt_offset": (0.0, 1000.0),   
            "m_vel": (700.0, 900.0),       
            "t_vel": (40.0, 80.0)     
        }
        self.env_step_counter = 0
        
        self.curriculum_end_steps = local_curriculum_steps 
        ##THIS IS IN M/s^2!!!
        self.start_g_limit = 10
        self.max_g_limit = 2.0*9.81; 

    def reset(self, seed=None, options=None):
        super().reset(seed=seed, options=options)

        amp_g = self.np_random.uniform(*self.bounds["amp_g"])
        period = self.np_random.uniform(*self.bounds["period_s"])
        t_az = self.np_random.uniform(*self.bounds["target_az"])
        cycles=self.np_random.uniform(*self.bounds["cycles_N"])
        
        start_range = self.np_random.uniform(*self.bounds["start_range"])
        manu_range = self.np_random.uniform(*self.bounds["manu_range"])
        
        if manu_range > start_range:
            manu_range = start_range
            
        alt_offset = self.np_random.uniform(*self.bounds["alt_offset"])
        m_vel = self.np_random.uniform(*self.bounds["m_vel"])
        t_vel = self.np_random.uniform(*self.bounds["t_vel"])
        
        # Randomize scallop direction
        sign = self.np_random.choice([-1.0, 1.0])
        amp_ms2 = amp_g * 9.81 * sign
        
        # Set Altitudes
        m_alt = 5000.0
        t_alt = m_alt + alt_offset

        # 4. Pack the C++ initialization parameters
        # (Using kwargs ** unpacking just like your Python test script)
        test_params = {
            "missile_alt": m_alt, 
            "missile_az_deg": 0.0, 
            "missile_elev_deg": 0.0, 
            "missile_vel_ms": m_vel, 
            "target_alt_m": t_alt, 
            "target_theta_deg": 0.0, 
            "target_az_deg": t_az,
            "target_range_m": start_range, 
            "target_vel_ms": t_vel,
            "target_manu_type": "SINE",
            "target_manu_period": period,
            "target_manu_cycles": cycles, 
            "target_manu_amp": amp_ms2,
            "target_manu_init": manu_range, 
            "debug": False  
        }
        
        # 5. Reset the C++ backend
        obs = self.env.reset(**test_params)
        self.g_limit_ratio = self.start_g_limit / self.max_g_limit

        # Convert C++ obs to numpy, then append the 13th variable
        obs_array = np.array(obs, dtype=np.float32)
        obs_array = np.append(obs_array, self.g_limit_ratio).astype(np.float32)
        
        return obs_array, {}
    def step(self, action):
        # 1. Update curriculum ratio (0.0 to 1.0)
        x = min(1.0, self.env_step_counter /self.curriculum_end_steps)
        
        # 2. Calculate current symmetric G-limit
        g_lim = self.start_g_limit + ((self.max_g_limit - self.start_g_limit) * x)

        self.env_step_counter += 1
        self.g_limit_ratio = g_lim / self.max_g_limit

        # 3. Map to maximum physical bounds, THEN symmetrically clip
        raw_cmd_0 = action[0] * self.max_g_limit
        raw_cmd_1 = action[1] * self.max_g_limit
        
        actual_action = [
            np.clip(raw_cmd_0, -g_lim, g_lim),
            np.clip(raw_cmd_1, -g_lim, g_lim)
        ]

        # 4. Step the C++ physics engine
        res = self.env.step(actual_action)

        # 5. Build observation
        obs_array = np.array(res.observation, dtype=np.float32)
        obs_array = np.append(obs_array, self.g_limit_ratio).astype(np.float32)

        terminated = res.terminal 
        truncated = (self.env.t > 300.0) 

        return obs_array, res.reward, terminated, truncated, {}