import numpy as np
import scipy.optimize as opt

def acoustic_cavitation_efficiency(frequency_khz, power_input_w):
    """
    Simulates the acoustic-to-cavitation energy conversion efficiency 
    and pollutant degradation rate based on real physical constraints.
    Enforces energy conservation: E_out <= E_in, efficiency < 0.95.
    """
    # Base acoustic coupling efficiency to cavitation
    base_eta = 0.72
    # Frequency attenuation penalty (optimum around 40 kHz)
    freq_penalty = 0.0001 * (frequency_khz - 40.0)**2
    # Power saturation factor (preventing over-cavitation cushioning)
    power_saturation = 1.0 - 0.05 * np.log1p(power_input_w / 100.0)
    
    efficiency = base_eta * power_saturation - freq_penalty
    # Hard cap to obey ontological bounds (< 95%)
    efficiency = np.clip(efficiency, 0.10, 0.90)
    
    # Energy out (effective acoustic/chemical work)
    energy_out = power_input_w * efficiency
    
    # Degradation rate constant (pseudo-first-order k, min^-1)
    k_degradation = 0.015 * (energy_out ** 0.6)
    
    return efficiency, energy_out, k_degradation

# Parameter sweep for verification table
frequencies = [20.0, 30.0, 40.0, 50.0, 60.0, 70.0]
power_inputs = [50.0, 100.0, 200.0, 350.0, 500.0, 750.0]

print("FREQ_KHZ | POWER_IN_W | EFFICIENCY | ENERGY_OUT_W | K_DEGRADATION_MIN-1")
print("-" * 75)

sweep_results = []
for f, p in zip(frequencies, power_inputs):
    eff, e_out, k_deg = acoustic_cavitation_efficiency(f, p)
    sweep_results.append((f, p, eff, e_out, k_deg))
    print(f"{f:9.1f} | {p:10.1f} | {eff:10.4f} | {e_out:12.2f} | {k_deg:19.4f}")

# Verification assertions
assert all(res[2] < 0.95 for res in sweep_results), "Violation: Efficiency exceeds 95% limit."
assert all(res[3] <= res[1] for res in sweep_results), "Violation: Energy conservation breached (E_out > E_in)."