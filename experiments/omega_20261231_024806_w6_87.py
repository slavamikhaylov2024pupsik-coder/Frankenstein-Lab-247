import numpy as np

def simulate_pnar_system(light_intensity_array):
    """
    Simulates Photo-Neuromorphic Adaptive Regulator (PNAR) 
    based on Bergenia purpurascens physiological adaptation.
    """
    # Constants
    MAX_EFFICIENCY = 0.92  # Constraint: efficiency < 95%
    QUANTUM_YIELD_BASE = 0.85
    THERMAL_LOSS_COEFF = 0.08
    
    results = []
    
    for light_in in light_intensity_array:
        # Energy Conservation: E_in = E_captured + E_loss
        # Adaptation mechanism: high light leads to non-photochemical quenching (NPQ)
        shade_adaptation = 1.0 / (1.0 + 0.01 * light_in)
        
        # Effective conversion efficiency
        current_eta = MAX_EFFICIENCY * shade_adaptation * QUANTUM_YIELD_BASE
        
        # Output energy (chemical or electrical)
        energy_out = light_in * current_eta
        
        # Entropy check (Spiking frequency simulation)
        spike_frequency = 100 * (light_in / (light_in + 50))
        
        results.append({
            "Light_In_W": round(light_in, 2),
            "Shade_Factor": round(shade_adaptation, 4),
            "Spike_Freq_Hz": round(spike_frequency, 2),
            "Efficiency": round(current_eta, 4),
            "Energy_Out_W": round(energy_out, 2),
            "Energy_Check": energy_out <= light_in
        })
        
    return results

# Input light sweep (from deep shade to direct sun)
light_sweep = np.linspace(10, 1000, 8)
simulation_data = simulate_pnar_system(light_sweep)

# Output Table
print(f"{'Light(W)':<12} | {'Shade_F':<10} | {'Freq(Hz)':<10} | {'Efficiency':<12} | {'Out(W)':<10} | {'Valid'}")
print("-" * 75)
for row in simulation_data:
    print(f"{row['Light_In_W']:<12} | {row['Shade_Factor']:<10} | {row['Spike_Freq_Hz']:<10} | "
          f"{row['Efficiency']:<12} | {row['Energy_Out_W']:<10} | {row['Energy_Check']}")

# Final physical validation
total_in = sum(r['Light_In_W'] for r in simulation_data)
total_out = sum(r['Energy_Out_W'] for r in simulation_data)
avg_efficiency = total_out / total_in

assert avg_efficiency < 0.95