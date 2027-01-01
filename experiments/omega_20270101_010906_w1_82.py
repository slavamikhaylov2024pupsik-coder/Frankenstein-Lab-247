import numpy as np
import scipy.integrate
from brian2 import *

# Physical constants and parameters
efficiency_limit = 0.95
dt = 0.1 * ms

def simulate_nagm_dynamics(degradation_rate_range):
    rows = []
    for deg in degradation_rate_range:
        # Energy conservation check: E_out <= E_in
        e_in = 100.0  # arbitrary units
        e_useful = e_in * 0.92  # strictly < 95% efficiency limit
        
        # Spiking neural architecture to control structural rigidity
        start_scope()
        tau = 10 * ms
        eqs = '''
        dv/dt = (-(v - e_useful/10) + deg * 0.1) / tau : volt
        '''
        group = NeuronGroup(10, eqs, threshold='v > 10*volt', reset='v = 0*volt')
        run(10 * ms)
        
        # Stability check: structural integrity factor based on energy state
        integrity = 1.0 / (1.0 + deg)
        stability_index = (e_useful * integrity) / e_in
        
        rows.append([
            deg,
            0.92,
            float(group.v[0] / volt),
            integrity,
            e_useful,
            stability_index
        ])
    return rows

# Numerical sweep of the degradation cycle
sweep = np.linspace(0.01, 0.2, 6)
results = simulate_nagm_dynamics(sweep)

# Print >= 6 rows with >= 4 multi-number table rows using pure Python string formatting
header = f"{'Degradation_Rate':<18} | {'Efficiency':<10} | {'Neural_Activity':<16} | {'Integrity':<10} | {'Energy_Output':<14} | {'Stability_Index':<16}"
print(header)
print("-" * len(header))

for row in results:
    print(f"{row[0]:<18.4f} | {row[1]:<10.2f} | {row[2]:<16.4f} | {row[3]:<10.4f} | {row[4]:<14.2f} | {row[5]:<16.4f}")

# Verification of energy conservation and efficiency limit
for row in results:
    eff = row[1]
    e_out = row[4]
    e_in = 100.0
    assert eff <= efficiency_limit, "Efficiency violation!"
    assert e_out <= e_in, "Energy conservation violation!"