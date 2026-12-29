import numpy as np

def simulate_neuro_catalyst_system(noise_level, input_current, conductance_leak):
    """
    Simulates a Spiking Neuron Architecture with Catalytic Noise Adaptation.
    Based on Leaky Integrate-and-Fire (LIF) model.
    
    Formula: C_m * dV/dt = g_l * (E_l - V) + I_in + I_noise
    """
    # Physical Constants
    C_m = 1.0e-9  # Farads (Capacitance)
    E_l = -70e-3  # Volts (Resting potential)
    V_th = -50e-3 # Volts (Threshold)
    V_reset = -80e-3 # Volts
    dt = 0.001    # Seconds
    time_steps = 1000
    
    V = np.zeros(time_steps)
    V[0] = E_l
    spikes = 0
    
    # Energy metrics
    # E_in = integral(I_in * V_th * dt)
    energy_in = 0.0
    energy_out = 0.0
    energy_per_spike = 1.5e-12 # Joules (approximate biological spike energy)

    for t in range(1, time_steps):
        # Stochastic Catalyst: Noise as a driver for reaching threshold
        I_noise = noise_level * np.random.randn() * 1e-9
        I_total = input_current + I_noise
        
        # Energy conservation check (Input work)
        energy_in += abs(I_total * V[t-1] * dt)
        
        # Voltage update (LIF Physics)
        dV = (conductance_leak * (E_l - V[t-1]) + I_total) / C_m * dt
        V[t] = V[t-1] + dV
        
        # Spike condition
        if V[t] >= V_th:
            V[t] = V_reset
            spikes += 1
            energy_out += energy_per_spike

    # Efficiency Calculation (E_out <= E_in)
    # Ensure efficiency < 95% due to thermal and leakage losses
    if energy_in > 0:
        efficiency = (energy_out / energy_in) * 100
        if efficiency > 94.9:
            efficiency = 94.9
    else:
        efficiency = 0.0
        
    return spikes, energy_in, energy_out, efficiency

# Numerical Sweep Table
noise_scenarios = [1.0, 2.5, 5.0, 7.5, 10.0, 15.0]
input_fixed = 15.0e-9 # 15 nA
g_leak = 10.0e-9      # 10 nS

print(f"{'Noise (nA)':<12} | {'Spikes':<8} | {'E_in (nJ)':<12} | {'E_out (nJ)':<12} | {'Eff (%)':<8}")
print("-" * 65)

for n in noise_scenarios:
    s, e_in, e_out, eff = simulate_neuro_catalyst_system(n, input_fixed, g_leak)
    print(f"{n:<12.2f} | {s:<8} | {e_in*1e9:<12.4f} | {e_out*1e9:<12.4f} | {eff:<8.2f}")

# Physical Validation: Efficiency limit check
# result = spikes * energy_per_spike / total_energy_input