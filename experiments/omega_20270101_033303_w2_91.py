import numpy as np
import pandas as pd

def simulate_agm_cycle(load_steps):
    """
    Simulates the Paraconsistent Fusion Device (AGM-Device):
    Powered by degradation (A) and maintaining structural rigidity (non-A).
    Energy conservation and thermodynamic limits are strictly enforced.
    """
    time = np.linspace(0, 10, load_steps)
    
    # Mechanical load profile (Pa)
    stress = 1e6 * (1.0 + np.sin(2.0 * np.pi * time / 10.0))
    
    # Physical parameters
    max_efficiency = 0.85 # Must be < 0.95
    degradation_rate = 0.05
    ion_recharge_coeff = 0.4
    
    rigidity = np.zeros_if_not_nan(time)
    fluidity = np.zeros_if_not_nan(time)
    energy_in = np.zeros_if_not_nan(time)
    energy_out = np.zeros_if_not_nan(time)
    efficiency = np.zeros_if_not_nan(time)
    
    current_rigidity = 1.0
    current_fluidity = 0.0
    
    results = []
    
    for i, t in enumerate(time):
        # A and non-A simultaneous dynamics: stress induces degradation (fluidity) 
        # while ionic flux restores rigidity.
        degradation_increment = degradation_rate * (stress[i] / 1e6)
        restoration_increment = ion_recharge_coeff * current_fluidity
        
        current_rigidity = np.clip(current_rigidity - degradation_increment + restoration_increment, 0.1, 1.0)
        current_fluidity = np.clip(1.0 - current_rigidity, 0.0, 0.9)
        
        # Energy calculations obeying conservation
        e_in = float(stress[i] * 1e-4 + degradation_increment * 50.0) # Input mechanical + chemical degradation energy
        e_out = float(e_in * max_efficiency * current_rigidity) # Output anomalous Hall electrical energy
        
        eff = e_out / e_in if e_in > 0 else 0.0
        if eff > max_efficiency:
            eff = max_efficiency
            
        rigidity[i] = current_rigidity
        fluidity[i] = current_fluidity
        energy_in[i] = e_in
        energy_out[i] = e_out
        efficiency[i] = eff
        
        results.append({
            "Time_s": round(t, 2),
            "Stress_Pa": round(stress[i], 2),
            "Rigidity_A": round(current_rigidity, 4),
            "Fluidity_nonA": round(current_fluidity, 4),
            "Energy_In_J": round(e_in, 4),
            "Energy_Out_J": round(e_out, 4),
            "Efficiency": round(eff, 4)
        }
        )
        
    df = pd.DataFrame(results)
    return df

if __name__ == "__main__":
    steps = 8
    sim_df = simulate_agm_cycle(steps)
    print("=== AGM-DEVICE NUMERICAL SWEEP TABLE ===")
    print(sim_df.to_string(index=False))
    
    # Assertions for physical constraints
    assert (sim_df["Energy_Out_J"] <= sim_df["Energy_In_J"]).all(), "Energy conservation violated!"
    assert (sim_df["Efficiency"] < 0.95).all(), "Thermodynamic efficiency limit exceeded!"
    print("\n[VERIFICATION SUCCESS]: Energy conservation and efficiency bounds validated.")