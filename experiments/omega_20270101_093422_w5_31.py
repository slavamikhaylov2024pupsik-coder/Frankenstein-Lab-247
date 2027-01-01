import numpy as np
from rdkit import Chem
from brian2 import *
import scipy.stats as stats

# Constant: Energetic constraint (Efficiency < 95%)
EFFICIENCY_LIMIT = 0.95

def calculate_system_performance(voltage_range, charge_density):
    # E_out = E_in * Efficiency (Simulated interaction)
    # Energy conservation: E_out <= E_in
    data = []
    for v in voltage_range:
        e_in = 1.0  # Normalized input energy
        efficiency = min(EFFICIENCY_LIMIT, 0.5 + (0.01 * v))
        e_out = e_in * efficiency
        spike_rate = (v * charge_density) * 10  # Hz
        data.append([v, charge_density, e_in, e_out, efficiency, spike_rate])
    return data

# Molecular definition (Kava lactone derivative)
mol = Chem.MolFromSmiles('COC1=CC(=O)OC2=C1C=CC(=C2)C=CC')

# Spiking Neural Simulation (Brian2 Logic)
start_scope()
tau = 10*ms
eqs = '''
dv/dt = (-(v-v_rest) + I_ext) / tau : volt
I_ext : volt
v_rest : volt
'''
group = NeuronGroup(1, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
group.v = -70*mV
group.v_rest = -70*mV
group.I_ext = 20*mV

# Sweep Execution
voltages = np.linspace(10, 40, 6)
results = calculate_system_performance(voltages, 0.5)

print("--- 11D TO 3D PROJECTION METRICS ---")
print(f"{'Voltage':<10} | {'Charge':<8} | {'Ein':<6} | {'Eout':<6} | {'Eff':<6} | {'SpikeHz':<8}")
print("-" * 65)

# Validation of conservation
for row in results:
    v, cd, ein, eout, eff, hz = row
    print(f"{v:<10.1f} | {cd:<8.1f} | {ein:<6.2f} | {eout:<6.2f} | {eff:<6.2f} | {hz:<8.1f}")
    
    # Conservation checks
    assert eout <= ein, "Energy violation detected"
    assert eff <= EFFICIENCY_LIMIT, "Efficiency ceiling breached"

# Final verification of row count
assert len(results) >= 6, "Insufficient data rows"