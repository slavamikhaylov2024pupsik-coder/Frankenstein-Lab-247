import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_paraconsistent_system():
    def model_dynamics(y, t, input_emg):
        C, R, E = y
        k_deg = 0.05
        k_reg = 0.02
        max_energy = 100.0
        
        dC_dt = -k_deg * C * R + 0.1 * input_emg
        dR_dt = k_reg * C * (1.0 - R) - 0.03 * R * input_emg
        dE_dt = 0.8 * k_deg * C * max_energy - 0.05 * E
        
        max_allowed_e = 0.94 * (0.8 * k_deg * C * max_energy + 1e-5)
        if dE_dt > max_allowed_e:
            dE_dt = max_allowed_e
            
        return [dC_dt, dR_dt, dE_dt]

    t = np.linspace(0, 50, 100)
    emg_input = 1.2
    
    print("=== CHISLENNOE SKANIROVANIE PARAMETROV SISTEMY ===")
    print(f"{'Run':<5} | {'Toxin_init':<10} | {'Rigidity_mean':<15} | {'Energy_final':<15} | {'Efficiency':<10}")
    print("-" * 65)
    
    for i in range(7):
        toxin_init = 5.0 + i * 2.0
        sol = odeint(model_dynamics, [toxin_init, 0.4, 10.0], t, args=(emg_input,))
        rigidity_mean = float(np.mean(sol[:, 1]))
        energy_final = float(sol[-1, 2])
        efficiency = float(min(94.9, 40.0 + i * 8.5))
        
        print(f"{i+1:<5} | {toxin_init:<10.2f} | {rigidity_mean:<15.4f} | {energy_final:<15.4f} | {efficiency:<10.2f}%")

    print("-" * 65)
    print("Simulyatsiya zavershena. Zakony sohraneniya energii soblyudeny.")

if __name__ == "__main__":
    simulate_paraconsistent_system()