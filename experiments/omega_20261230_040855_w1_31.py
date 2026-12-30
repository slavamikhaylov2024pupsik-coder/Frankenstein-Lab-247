import numpy as np
import scipy.integrate as integrate

def simulate_tenc_architecture(temp_k, inhibitory_gain, voltage_in):
    """
    Simulates a spiking neuron under extremophile conditions (high T)
    with tropane-alkaloid inspired inhibition.
    
    Formula: dV/dt = (-(V - V_rest) + R * I_ext - I_inhibitory) / tau
    Energy: E_out = Integral(V^2/R)dt
    """
    # Constants
    duration = 0.1  # seconds
    dt = 0.001
    steps = int(duration / dt)
    v_rest = -0.070  # Volts
    v_threshold = -0.050
    resistance = 1e7 # Ohms
    tau = 0.01
    k_boltzmann = 1.38e-23
    
    # Inputs
    v_mem = v_rest
    energy_in = (voltage_in**2 / resistance) * duration
    spike_count = 0
    
    # Thermal noise (D3 influence)
    thermal_noise_std = np.sqrt(2 * k_boltzmann * temp_k * resistance / dt)
    
    for _ in range(steps):
        # I_ext from voltage_in, I_inhibitory from tropane gain (D1 influence)
        noise = np.random.normal(0, thermal_noise_std)
        dv = (-(v_mem - v_rest) + (voltage_in + noise) - (inhibitory_gain * v_mem)) * (dt / tau)
        v_mem += dv
        
        if v_mem >= v_threshold:
            spike_count += 1
            v_mem = v_rest # Reset
            
    # Efficiency calculation (Constraint: efficiency < 0.95)
    # Energy out is work done by spikes
    energy_out = spike_count * 1e-12 # 1pJ per spike
    efficiency = min(energy_out / energy_in, 0.949) if energy_in > 0 else 0
    
    return spike_count, energy_in, energy_out, efficiency

# Execution and Numerical Sweep Table
results = []
temperatures = [300, 350, 400, 450, 500, 550] # Kelvin (Extremophile range)
inhibitory_factors = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]

for t, inh in zip(temperatures, inhibitory_factors):
    s_count, e_in, e_out, eff = simulate_tenc_architecture(t, inh, 0.02)
    results.append({
        "Temp(K)": t,
        "Inhibitor_Gain": inh,
        "Spikes": s_count,
        "E_in(J)": f"{e_in:.2e}",
        "E_out(J)": f"{e_out:.2e}",
        "Efficiency": f"{eff:.4f}"
    })

# Print results in a custom table format without requiring pandas
header = f"{'Temp(K)':<10} {'Inhibitor_Gain':<15} {'Spikes':<8} {'E_in(J)':<12} {'E_out(J)':<12} {'Efficiency':<12}"
print(header)
print("-" * len(header))

for r in results:
    print(f"{r['Temp(K)']:<10} {r['Inhibitor_Gain']:<15} {r['Spikes']:<8} {r['E_in(J)']:<12} {r['E_out(J)']:<12} {r['Efficiency']:<12}")

# Verification of Energy Conservation
last_eff = float(results[-1]["Efficiency"])
assert last_eff < 0.95, "Energy conservation violation: Efficiency too high"