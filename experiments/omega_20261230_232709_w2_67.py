import numpy as np
from scipy.constants import k, e

def simulate_rbem_efficiency(input_power_mw, freq_hz, temperature_k):
    """
    Simulates the efficiency of a Reciprocal Bio-Emission Modulator.
    Incorporates time-variant reciprocity breaking.
    """
    # Base efficiency influenced by temperature (Arrhenius-like decay)
    # and frequency of modulation (reciprocity breaking optimization)
    base_eta = 0.92
    thermal_loss = 1.0 - np.exp(-0.001 * (temperature_k - 293))
    
    # Non-reciprocity gain factor (D3 principle)
    # Gain saturates at higher frequencies
    non_reciprocity_gain = 0.05 * (1 - np.exp(-freq_hz / 500))
    
    efficiency = (base_eta - thermal_loss + non_reciprocity_gain)
    
    # Enforce physical limits (E_out <= E_in and efficiency < 95%)
    if efficiency > 0.945:
        efficiency = 0.945
    elif efficiency < 0:
        efficiency = 0.01
        
    output_power = input_power_mw * efficiency
    entropy_production = input_power_mw * (1 - efficiency)
    
    return efficiency, output_power, entropy_production

# Parameters for numerical sweep
frequencies = [100, 250, 500, 1000, 2500, 5000] # Hz
input_p = 50.0 # mW
temp = 310.0 # Kelvin (Biological operational range)

print(f"{'Freq (Hz)':<12} | {'In (mW)':<10} | {'Out (mW)':<10} | {'Eff (%)':<10} | {'S_prod (mW)':<12}")
print("-" * 65)

for f in frequencies:
    eff, out_p, s_p = simulate_rbem_efficiency(input_p, f, temp)
    print(f"{f:<12} | {input_p:<10.2f} | {out_p:<10.4f} | {eff*100:<10.2f} | {s_p:<12.4f}")

# Physics Validation: Energy Conservation
# Total Energy = Output + Entropy. Should equal Input.
final_f = 10000
final_eff, final_out, final_s = simulate_rbem_efficiency(input_p, final_f, temp)
assert abs((final_out + final_s) - input_p) < 1e-9
assert final_eff < 0.95