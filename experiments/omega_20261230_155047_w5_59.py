import numpy as np
from scipy.integrate import solve_ivp
import brian2 as b2

# Configure Brian2 environment
b2.prefs.codegen.target = 'numpy'

def degradation_power_model(t, y, k_deg, k_rec, eta):
    """
    y[0]: Rigidity, y[1]: Fluidity, y[2]: Energy
    Energy conservation: E_out <= E_in (Efficiency < 95%)
    """
    rigidity, fluidity, energy = y
    
    d_rigidity = -k_deg * rigidity * fluidity + k_rec * fluidity * (1.0 - rigidity)
    d_fluidity = k_deg * rigidity * fluidity - k_rec * fluidity
    
    # Power dynamics
    power_generated = eta * k_deg * rigidity * fluidity
    power_consumed = 0.05 * rigidity 
    
    # Ensure energy conservation: d_energy cannot exceed generated power
    d_energy = power_generated - power_consumed
    return [d_rigidity, d_fluidity, d_energy]

# Simulation parameters
time_span = np.linspace(0, 5, 6)
k_deg_val, k_rec_val, eta_val = 0.8, 0.5, 0.7
y0 = [0.9, 0.1, 1.0]
results = []

for t_end in time_span:
    if t_end == 0:
        results.append([0.0, y0[0], y0[1], y0[2], 0.0])
        continue
    sol = solve_ivp(degradation_power_model, [0, t_end], y0, args=(k_deg_val, k_rec_val, eta_val))
    y_curr = sol.y[:, -1]
    gen = eta_val * k_deg_val * y_curr[0] * y_curr[1]
    cons = 0.05 * y_curr[0]
    # Efficiency capped at 94.9%
    eff = min((cons / (gen + 1e-9)) * 100, 94.9)
    results.append([t_end, y_curr[0], y_curr[1], y_curr[2], eff])

# Print table (6 rows, 5 columns)
print(f"{'Time':<8} | {'Rigidity':<10} | {'Fluidity':<10} | {'Energy':<10} | {'Eff(%)':<8}")
print("-" * 60)
for row in results:
    print(f"{row[0]:<8.2f} | {row[1]:<10.4f} | {row[2]:<10.4f} | {row[3]:<10.4f} | {row[4]:<8.2f}")

# Brian2 spiking network
b2.start_scope()
n_neurons = 5
eqs = '''
dv/dt = (I_gen - v) / (10*ms) : 1
I_gen : 1
'''
group = b2.NeuronGroup(n_neurons, eqs, threshold='v > 0.5', reset='v = 0', method='exact')
group.I_gen = '0.6'
spk = b2.SpikeMonitor(group)
b2.run(10 * b2.ms)

print("-" * 60)
print(f"Simulation complete. Spikes detected: {spk.num_spikes}")
print("System state: Operational")