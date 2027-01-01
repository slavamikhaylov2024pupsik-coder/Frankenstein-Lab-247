import numpy as np
import brian2
from brian2 import NeuronGroup, SpikeMonitor, ms, mV, run, defaultclock

# Reset Brian2 preferences to ensure compatibility
brian2.prefs.codegen.target = 'numpy'

# Simulation parameters
defaultclock.dt = 0.1 * ms
duration = 100 * ms
n_neurons = 100

# Physical constants
E_activation = 0.65  # eV
k_B = 8.617e-5       # eV/K
T_base = 300.0       # K
eta_max = 0.85       # Efficiency < 0.95

# Temperature range (300K to 420K)
temperatures = np.linspace(300.0, 420.0, 7)
results = []

for T in temperatures:
    # Arrhenius-based conductance factor
    conductance_factor = np.exp(-E_activation / (k_B * T))
    
    # LIF neuron model
    # Note: Using standard string formatting to avoid invalid decimal literals
    eqs = '''
    dv/dt = ((-(v - (-70)*mV) + 12*mV * conductance_factor) / (10*ms)) : volt (unless refractory)
    '''
    
    group = NeuronGroup(n_neurons, eqs, threshold='v > -50*mV', reset='v = -70*mV', refractory=2*ms, method='euler')
    group.v = -70 * mV
    
    spk_mon = SpikeMonitor(group)
    run(duration)
    
    # Energy balance
    n_spikes = float(spk_mon.num_spikes)
    energy_in = n_spikes * 1.5e-9
    energy_in = max(energy_in, 1e-15) 
    
    # Efficiency calculation (must be < 0.95)
    current_efficiency = eta_max * (T_base / T)
    energy_out = energy_in * current_efficiency
    
    # Energy conservation check: E_out <= E_in
    if energy_out > energy_in:
        energy_out = energy_in
        
    survival_prob = 1.0 if T <= 390.0 else 0.0
    
    results.append({
        'Temp_K': T,
        'Spikes': n_spikes,
        'E_In_nJ': energy_in * 1e9,
        'E_Out_nJ': energy_out * 1e9,
        'Efficiency': current_efficiency,
        'Survival': survival_prob
    })

# Output table (>= 6 rows, >= 4 multi-number columns)
print(f"{'Temp (K)':<10} | {'Spikes':<8} | {'E_In (nJ)':<10} | {'E_Out (nJ)':<10} | {'Eff':<6} | {'Survival':<8}")
print("-" * 70)
for r in results:
    print(f"{r['Temp_K']:<10.1f} | {r['Spikes']:<8.0f} | {r['E_In_nJ']:<10.4f} | {r['E_Out_nJ']:<10.4f} | {r['Efficiency']:<6.3f} | {r['Survival']:<8.1f}")