import py6dof
import numpy as np
import pandas as pd
import time
import os
from sbx import PPO
from collections import deque

NUM_ITERATIONS = 1000


MODELS_CONFIG = {
    "Baseline": {
        "path": None, 
        "n_stack": 1,
        "method": "none",
        "action_mult": 0.0
    },
    
                "128_10_20g_22M": {
        "path": "./missile_checkpoints/R1_128_10_20g_22000000_steps",
        "n_stack": 4,
        "method": "deque", 
        "action_mult": 2*9.81
    },
                    "RUN1_10_20g_best": {
        "path": "./missile_checkpoints/best_model/best_model_Run1",
        "n_stack": 4,
        "method": "deque", 
        "action_mult": 2.0*9.81#*9.81
    },

        "RUN6_10_20g_best": {
        "path": "./missile_checkpoints/best_model/best_model_Run6",
        "n_stack": 4,
        "method": "deque", 
        "action_mult": 2.0*9.81#*9.81
    },
            "RUN7_10_20g_best": {
        "path": "./missile_checkpoints/best_model/best_model_Run7",
        "n_stack": 4,
        "method": "deque", 
        "action_mult": 2.0*9.81#*9.81
    },
    
}

# Define sampling bounds (Min, Max)
BOUNDS = {
            "amp_g": (5.0, 8.0),           
            "period_s": (2.0, 10.0),  
            "cycles_N": (1.0,10.0),      
            "target_az": (160.0, 200.0),   
            "start_range": (8000.0, 12000.0), 
            "manu_range": (6000.0, 9000.0),    
            "alt_offset": (0.0, 1000.0),   
            "m_vel": (700.0, 900.0),       
            "t_vel": (40.0, 80.0)        
}


env = py6dof.SimEnv()

loaded_models = {}
for name, config in MODELS_CONFIG.items():
    if config["path"] is not None:
        if os.path.exists(config["path"] + ".zip"):
            print(f"Loading {name} from {config['path']}...")
            loaded_models[name] = PPO.load(config["path"])
        else:
            raise FileNotFoundError(f"Could not find model at {config['path']}")
    else:
        loaded_models[name] = None

results_dict = {name: [] for name in MODELS_CONFIG.keys()}

print(f"\nStarting Head-to-Head Monte Carlo ({NUM_ITERATIONS} iterations)...")
start_time = time.time()


for i in range(NUM_ITERATIONS):
    

    amp_g = np.random.uniform(*BOUNDS["amp_g"])
    period = np.random.uniform(*BOUNDS["period_s"])
    t_az = np.random.uniform(*BOUNDS["target_az"])
    
    start_range = np.random.uniform(*BOUNDS["start_range"])
    manu_range = np.random.uniform(*BOUNDS["manu_range"])
    if manu_range > start_range: manu_range = start_range 
    cycles=np.random.uniform(*BOUNDS["cycles_N"])

    alt_offset = np.random.uniform(*BOUNDS["alt_offset"])
    m_vel = np.random.uniform(*BOUNDS["m_vel"])
    t_vel = np.random.uniform(*BOUNDS["t_vel"])
    
    sign = np.random.choice([-1.0, 1.0])
    amp_ms2 = amp_g * 9.81 * sign
    
    m_alt = 100.0
    t_alt = m_alt + alt_offset
    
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
    
    for model_name, config in MODELS_CONFIG.items():
        ai_model = loaded_models[model_name]
        n_stack = config["n_stack"]
        method = config["method"]
        action_mult = config["action_mult"]
        
        obs = env.reset(**test_params)
        done = False
        
        if ai_model is not None:
            obs_13 = np.append(obs, 1.0).astype(np.float32)
            frame_buffer = deque([obs_13 for _ in range(n_stack)], maxlen=n_stack)
            
        while not done:
            if ai_model is not None:
                if method == "tile":
                    current_obs_13 = np.append(obs, 1.0).astype(np.float32)
                    obs_stack = np.tile(current_obs_13, n_stack)
                else:
                    obs_stack = np.concatenate(frame_buffer)
                    
                action, _ = ai_model.predict(obs_stack, deterministic=True)
                cmd = [action[0] * action_mult, action[1] * action_mult]
            else:
                cmd = [0.0, 0.0] 
                
            res = env.step(cmd)
            obs = res.observation
            done = res.terminal
            
            if ai_model is not None:
                next_obs_13 = np.append(obs, 1.0).astype(np.float32)
                frame_buffer.append(next_obs_13)
                
            if env.t > 300.0: 
                break
                
        results_dict[model_name].append({
            "Iteration": i + 1, "Amp_G": amp_g * sign, "Period_s": period, "Target_Az_deg": t_az,
            "Start_Range_m": start_range, "Alt_Offset_m": alt_offset,
            "Miss_Distance_m": env.CPA, "Flight_Time_s": env.t
        })
        
    if (i + 1) % 100 == 0:
        print(f"Completed {i + 1}/{NUM_ITERATIONS} head-to-head match-ups...")


print("\nSaving results...")
for model_name, data in results_dict.items():
    df = pd.DataFrame(data)
    filename = f"MC_Results_{model_name}.csv"
    df.to_csv(filename, index=False)
    print(f"Saved: {filename}")

elapsed = time.time() - start_time
print(f"\nEvaluation complete in {elapsed:.2f} seconds.")