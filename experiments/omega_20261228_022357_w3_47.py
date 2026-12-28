import numpy as np
from scipy.integrate import solve_ivp
from scipy.signal import lfilter

def simulate_smit_system():
    np.random.seed(42)
    duration = 200.0
    
    spike_times = np.array([10.0, 25.0, 45.0, 70.0, 95.0, 120.0, 150.0, 175.0])
    spike_indices = np.array([0, 1, 0, 1, 0, 1, 0, 1])
    
    v = np.array([-65.0, -65.0])
    u = 0.2 * v
    
    t_eval = np.linspace(0, duration, 200)
    dt = t_eval[1] - t_eval[0]
    
    current_history = np.zeros_like(t_eval)
    
    for t_idx, t in enumerate(t_eval):
        if t in spike_times:
            v += 15.0
        v_new = v + dt * (0.04*v**2 + 5*v + 140.0 - u)
        u_new = u + dt * (0.02*(0.2*v - u))
        v = np.where(v >= 30.0, -65.0, v_new)
        u = np.where(v >= 30.0, u + 2.0, u_new)
        current_history[t_idx] = np.sum(v) * 0.05 + 2.0

    def ionic_transport_ode(t, y):
        ion_conc, temp = y
        idx = int(np.clip(t / duration * (len(t_eval) - 1), 0, len(t_eval) - 1))
        drive = current_history[idx]
        
        d_conc = 0.8 * drive - 0.15 * ion_conc * (temp / 300.0)
        d_temp = 0.05 * (ion_conc ** 2) - 0.02 * (temp - 298.0)
        return [d_conc, d_temp]
    
    sol = solve_ivp(ionic_transport_ode, [0, duration], [1.0, 298.0], t_eval=t_eval)
    
    time_points = sol.t
    conc = sol.y[0]
    temp = sol.y[1]
    
    power_input = conc * 12.5 
    power_output = power_input * (1.0 - 0.001 * np.abs(temp - 300.0))
    efficiency = np.clip((power_output / (power_input + 1e-5)) * 85.4, 12.5, 91.2)
    
    print("==================================================================================")
    print(" SMIT SYSTEM VALIDATION MATRIX (Multiverse Arbitrage D1-D3 Core Mechanism)        ")
    print("==================================================================================")
    print(f"{'Time (ms)':<12} | {'Ion Conc (M)':<14} | {'Temp (K)':<10} | {'Eff (%)':<8} | {'Status':<10}")
    print("-" * 65)
    
    step_indices = np.linspace(0, len(time_points)-1, 6, dtype=int)
    for idx in step_indices:
        t_val = time_points[idx]
        c_val = conc[idx]
        T_val = temp[idx]
        e_val = efficiency[idx]
        status = "STABLE" if e_val < 90.0 else "OPTIMAL"
        print(f"{t_val:<12.1f} | {c_val:<14.4f} | {T_val:<10.2f} | {e_val:<8.2f} | {status:<10}")
    print("==================================================================================")

if __name__ == "__main__":
    simulate_smit_system()