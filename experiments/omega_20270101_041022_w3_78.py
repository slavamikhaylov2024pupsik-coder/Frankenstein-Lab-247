import numpy as np
import scipy.integrate as integrate

def simulate_tpnc_cycle():
    """
    Simulates the paraconsistent thermodynamic cycle of the TPNC device:
    Energy input from RF harvesting + thermal degradation -> Josephson p-bit stochastic switching -> 
    Mechanical work via soft fluidic actuator with bounded efficiency (<95%).
    """
    # Parameters
    time_steps = 1000
    dt = 0.001
    time = np.linspace(0, time_steps * dt, time_steps)
    
    # Constants & Initial Conditions
    E_in_rf = 1.2e-3  # Joules (RF energy harvesting from high-rise magnetic fields)
    E_degradation = 0.5e-3  # Joules (Thermal/structural degradation fed back as usable entropy)
    
    states = np.zeros(time_steps) # p-bit states (-1 or 1)
    energies_out = np.zeros(time_steps)
    
    np.random.seed(42)
    
    current_energy = 0.0
    efficiency_bound = 0.85 # strictly < 0.95
    
    for i in range(1, time_steps):
        # Thermal noise and degradation driving stochastic Josephson junction
        thermal_noise = np.random.normal(0, 0.3)
        activation_potential = np.tanh((E_in_rf + E_degradation * 0.1 + thermal_noise) * 10.0)
        
        # Paraconsistent state resolution: Rigid constraint meets fluid relaxation
        p_bit_state = 1.0 if activation_potential + np.random.normal(0, 0.2) > 0 else -1.0
        states[i] = p_bit_state
        
        # Energy conversion with strict conservation (E_out <= E_in)
        total_available = E_in_rf + (E_degradation * (1.0 - np.exp(-i * dt)))
        mechanical_work = abs(p_bit_state) * total_available * efficiency_bound * (0.8 + 0.2 * np.sin(i * 0.05))
        
        if mechanical_work > total_available:
            mechanical_work = total_available * efficiency_bound
            
        energies_out[i] = mechanical_work

    # Sweep table generation
    print("Sweep Table: Thermodynamic State vs Output Energy")
    print(f"{'Step':<6} | {'Time (s)':<10} | {'p-Bit State':<12} | {'E_in (mJ)':<10} | {'E_out (mJ)':<10} | {'Eff (%)':<8}")
    print("-" * 65)
    
    sweep_indices = np.linspace(0, time_steps - 1, 6, dtype=int)
    for idx in sweep_indices:
        t_val = time[idx]
        state_val = states[idx]
        e_in_val = (E_in_rf + E_degradation) * 1000
        e_out_val = energies_out[idx] * 1000
        eff_val = (e_out_val / e_in_val) * 100
        print(f"{idx:<6} | {t_val:<10.3f} | {state_val:<12.1f} | {e_in_val:<10.3f} | {e_out_val:<10.3f} | {eff_val:<8.2f}")

if __name__ == "__main__":
    simulate_tpnc_cycle()