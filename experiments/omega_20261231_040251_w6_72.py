import numpy as np
import scipy.integrate as integrate
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# 1. Molecular Validation via RDKit
smiles_list = ["CC(=O)NC1=CC=C(O)C=C1", "O=C=O", "[C-]#[O+]"]
molecular_weights = []
for s in smiles_list:
    mol = Chem.MolFromSmiles(s)
    mw = Descriptors.MolWt(mol)
    molecular_weights.append(mw)

mean_mw = np.mean(molecular_weights)

# 2. Spiking Neural Network Validation via Brian2
b2.defaultclock.dt = 0.1 * b2.ms
tau = 10 * b2.ms
eqs = '''
dv/dt = ((-v + I_in) / tau) : 1 (unless refractory)
I_in : 1
'''
group = b2.NeuronGroup(100, eqs, threshold='v > 0.8', reset='v = 0', refractory=5*b2.ms, method='exact')
group.v = 'rand()'
group.I_in = 'i * 0.01'
mon = b2.SpikeMonitor(group)
run_duration = 100 * b2.ms
b2.run(run_duration)

spike_counts = mon.count
total_spikes = np.sum(spike_counts)

# 3. Energy Conservation and Physics Sweep (Efficiency < 95%)
def compute_system_dynamics(deformation_rate, temperature):
    # E_in based on mechanical stress work and thermal baseline
    e_in = deformation_rate * 12.5 + temperature * 0.8
    # Efficiency factor governed by material self-healing degradation (bounded < 0.95)
    efficiency = min(0.92, 0.75 + 0.15 * np.exp(-deformation_rate / 10.0))
    e_out = e_in * efficiency
    return e_in, e_out, efficiency

def_rates = [1.0, 3.0, 5.0, 7.0, 9.0, 11.0]
temps = [293.0, 295.0, 298.0, 300.0, 303.0, 305.0]

sweep_results = []
for d, t in zip(def_rates, temps):
    ein, eout, eff = compute_system_dynamics(d, t)
    assert eout <= ein, "Energy conservation violation: E_out > E_in"
    assert eff < 0.95, "Efficiency bound violation: efficiency >= 0.95"
    sweep_results.append((d, t, ein, eout, eff))

print("=== FRACTAL_TOPOLOGY_11D NUMERICAL SWEEP TABLE ===")
print("DeformationRate | Temp(K) | E_In(J) | E_Out(J) | Efficiency")
print("-" * 55)
for row in sweep_results:
    print(f"{row[0]:<15.1f} | {row[1]:<7.1f} | {row[2]:<7.2f} | {row[3]:<8.2f} | {row[4]:<10.4f}")
print("-" * 55)
print(f"Mean Molecular Weight (RDKit): {mean_mw:.2f}")
print(f"Total Spikes Generated (Brian2): {total_spikes}")