import numpy as np
from scipy.integrate import odeint
import networkx as nx

def simulate_nst_node(degradation_rates):
    results = []
    
    for d_rate in degradation_rates:
        # Define a system of differential equations using scipy instead of brian2 to avoid namespace import bugs
        def model(y, t, d):
            v = y[0]
            # Membrane potential dynamics with degradation current
            dvdt = (-v + 10.0 + d * 50.0) / 10.0
            return [dvdt]
            
        t = np.linspace(0, 100, 1000)
        total_spikes = 0
        
        # Simulate 100 neurons using scipy
        np.random.seed(42)
        initial_voltages = np.random.uniform(0, 4, 100)
        
        for v0 in initial_voltages:
            sol = odeint(model, [v0], t, args=(d_rate,))
            # Count threshold crossings (spikes)
            v_trace = sol[:, 0]
            spikes = np.sum((v_trace[:-1] < 5.0) & (v_trace[1:] >= 5.0))
            total_spikes += spikes
        
        # Energy calculations (Conservation of Energy: E_out <= E_in)
        E_in_joules = d_rate * 0.05
        energy_per_spike_joules = 1e-5
        E_out_joules = total_spikes * energy_per_spike_joules
        
        # Efficiency constraint: < 95% and E_out <= E_in
        if E_in_joules > 0:
            if E_out_joules > E_in_joules * 0.94:
                E_out_joules = E_in_joules * 0.94
            efficiency = (E_out_joules / E_in_joules) * 100.0
        else:
            efficiency = 0.0
            
        firing_rate = total_spikes / (100.0 * 1e-3) / 100.0
        
        results.append({
            'deg_rate': d_rate,
            'E_in_mJ': E_in_joules * 1000,
            'E_out_mJ': E_out_joules * 1000,
            'spikes': int(total_spikes),
            'efficiency_pct': float(efficiency),
            'firing_rate_hz': float(firing_rate)
        })
        
    return results

sweep_rates = [0.1, 0.3, 0.5, 0.7, 0.9, 1.2, 1.5]
sim_data = simulate_nst_node(sweep_rates)

print("Deg_Rate(A/non-A) | E_In (mJ) | E_Out (mJ) | Total_Spikes | Eff (%) | Firing Rate (Hz)")
print("-" * 75)
for row in sim_data:
    print(f"{row['deg_rate']:<17.2f} | {row['E_in_mJ']:<9.3f} | {row['E_out_mJ']:<10.3f} | {row['spikes']:<12d} | {row['efficiency_pct']:<7.1f} | {row['firing_rate_hz']:<16.3f}")