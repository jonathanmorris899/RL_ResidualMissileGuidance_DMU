import py6dof
import numpy as np
from sbx import PPO
import pandas as pd 
from collections import deque 


N_STACK=4  
ACTION_MULTIPLIER=20.0   

model_files = {
    "Baseline": None, 
       "Best": f"missile_checkpoints/best_model_Run1",
}


env = py6dof.SimEnv()

models = {}
for name, file_path in model_files.items():
    if file_path is not None:
        try:
            models[name] = PPO.load(file_path)
        except FileNotFoundError:
            print(f"WARNING: Could not find model at {file_path}. Skipping.")
    else:
        models[name] = None

test_params = {
    "missile_alt": 100.0, 
    "missile_az_deg": 0.0, 
    "missile_elev_deg": 0.0, 
    "missile_vel_ms": 850.0, 
    "target_alt_m": 2_000.0, 
    "target_theta_deg": 0.0, 
    "target_az_deg": 190.0,
    "target_range_m": 12_000.0, 
    "target_vel_ms": 60,
    "target_manu_type": "SINE",
    "target_manu_period": 5,
    "target_manu_cycles": 4,
    "target_manu_amp": 5*9.81,
    "target_manu_init": 10_000.0,
    "debug": False  
}

def run_simulation(name, ai_model=None):
    print(f"\n--- Running {name} ---")
    
    obs = env.reset(**test_params)
    done = False

    # Tracking lists
    time_hist = []
    m_pos_enu, m_vel_enu = [], []
    m_pos_ecfc, m_vel_ecfc = [], []
    m_cmd_y_history, m_cmd_z_history = [], []
    
    t_pos_enu, t_vel_enu = [], []
    t_pos_ecfc, t_vel_ecfc = [], []
    t_cmd_y_history, t_cmd_z_history = [], []

    # Reference Frame Math
    R_earth = 6371000.0
    pos_0 = np.array(env.missile.state.pos)
    mag_0 = np.linalg.norm(pos_0)
    
    ground_0 = (pos_0 / mag_0) * R_earth
    up = pos_0 / mag_0
    east_cross = np.cross([0, 0, 1], up)
    east = east_cross / np.linalg.norm(east_cross) 
    north = np.cross(up, east)

    R_ecfc_2_enu = np.array([east, north, up])
    
    # Initialize Memory Buffer
    if ai_model is not None:
        # Append the etra obs not in c++ copde variable (1.0 for 100% G-lim rat)
        obs_13 = np.append(obs, 1.0).astype(np.float32)
        frame_buffer = deque([obs_13 for _ in range(N_STACK)], maxlen=N_STACK)
        
    while not done:
        # Agent actions
        if ai_model is not None:
            obs_stack = np.concatenate(frame_buffer)
                
            action, _ = ai_model.predict(obs_stack, deterministic=True)
            cmd = (ACTION_MULTIPLIER * action).tolist() 
            raw_act_y, raw_act_z = action[0], action[1]
        else:
            cmd = [0.0, 0.0] 
            raw_act_y, raw_act_z = 0.0, 0.0

        res = env.step(cmd)
        obs = res.observation
        done = res.terminal
        
        if ai_model is not None:
            next_obs_13 = np.append(obs, 1.0).astype(np.float32)
            frame_buffer.append(next_obs_13)
            
        m_pos_raw = np.array(env.missile.state.pos)
        m_vel_raw = np.array(env.missile.state.vel)
        
        m_pos_ecfc.append(m_pos_raw)
        m_vel_ecfc.append(m_vel_raw)
        m_pos_enu.append(R_ecfc_2_enu @ (m_pos_raw - ground_0))
        m_vel_enu.append(R_ecfc_2_enu @ m_vel_raw)
        m_cmd_y_history.append(raw_act_y)
        m_cmd_z_history.append(raw_act_z)
        
        # TARGET DATA
        t_pos_raw = np.array(env.target.state.pos)
        t_vel_raw = np.array(env.target.state.vel)
        
        t_pos_ecfc.append(t_pos_raw)
        t_vel_ecfc.append(t_vel_raw)
        t_pos_enu.append(R_ecfc_2_enu @ (t_pos_raw - ground_0))
        t_vel_enu.append(R_ecfc_2_enu @ t_vel_raw)
        t_cmd_y_history.append(0.0) 
        t_cmd_z_history.append(0.0)
        
        time_hist.append(env.t)
            
        if env.t > 600.0:
            print("Tt>600.")
            break

    cpa = env.CPA
    flight_time = env.t
    print(f"Status: Complete | Time: {flight_time:.2f}s | Miss Dist: {cpa:.2f} m")
    print(f"Terminal Velocity: {np.linalg.norm(m_vel_raw):.2f} m/s")
    

    m_pos_enu_arr = np.array(m_pos_enu)
    m_vel_enu_arr = np.array(m_vel_enu)
    m_pos_ecfc_arr = np.array(m_pos_ecfc)
    m_vel_ecfc_arr = np.array(m_vel_ecfc)
    
    t_pos_enu_arr = np.array(t_pos_enu)
    t_vel_enu_arr = np.array(t_vel_enu)
    t_pos_ecfc_arr = np.array(t_pos_ecfc)
    t_vel_ecfc_arr = np.array(t_vel_ecfc)
    
    df = pd.DataFrame({
        "time": time_hist,
        
        "m_pos_enu_E": m_pos_enu_arr[:, 0], "m_pos_enu_N": m_pos_enu_arr[:, 1], "m_pos_enu_U": m_pos_enu_arr[:, 2],
        "m_vel_enu_E": m_vel_enu_arr[:, 0], "m_vel_enu_N": m_vel_enu_arr[:, 1], "m_vel_enu_U": m_vel_enu_arr[:, 2],
        "m_pos_ecfc_X": m_pos_ecfc_arr[:, 0], "m_pos_ecfc_Y": m_pos_ecfc_arr[:, 1], "m_pos_ecfc_Z": m_pos_ecfc_arr[:, 2],
        "m_vel_ecfc_X": m_vel_ecfc_arr[:, 0], "m_vel_ecfc_Y": m_vel_ecfc_arr[:, 1], "m_vel_ecfc_Z": m_vel_ecfc_arr[:, 2],
        "m_cmd_y": m_cmd_y_history, "m_cmd_z": m_cmd_z_history,
        
        "t_pos_enu_E": t_pos_enu_arr[:, 0], "t_pos_enu_N": t_pos_enu_arr[:, 1], "t_pos_enu_U": t_pos_enu_arr[:, 2],
        "t_vel_enu_E": t_vel_enu_arr[:, 0], "t_vel_enu_N": t_vel_enu_arr[:, 1], "t_vel_enu_U": t_vel_enu_arr[:, 2],
        "t_pos_ecfc_X": t_pos_ecfc_arr[:, 0], "t_pos_ecfc_Y": t_pos_ecfc_arr[:, 1], "t_pos_ecfc_Z": t_pos_ecfc_arr[:, 2],
        "t_vel_ecfc_X": t_vel_ecfc_arr[:, 0], "t_vel_ecfc_Y": t_vel_ecfc_arr[:, 1], "t_vel_ecfc_Z": t_vel_ecfc_arr[:, 2],
        "t_cmd_y": t_cmd_y_history, "t_cmd_z": t_cmd_z_history,
    })
    
    csv_filename = f"{name.replace(' ', '_').replace('/', '_')}_data.csv"
    df.to_csv(csv_filename, index=False)
    print(f"Saved MATLAB-ready data to: {csv_filename}")

    return time_hist, cpa, m_pos_enu, m_vel_enu, m_pos_ecfc, m_vel_ecfc, m_cmd_y_history, m_cmd_z_history, t_pos_enu, t_vel_enu, t_pos_ecfc, t_vel_ecfc, t_cmd_y_history, t_cmd_z_history

results = {}
for name, model in models.items():
    if model is not None or name == "Baseline":
        results[name] = run_simulation(name, ai_model=model)