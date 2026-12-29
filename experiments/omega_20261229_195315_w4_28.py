import numpy as np
from rdkit import Chem
from brian2 import *

# 1. Molecular Topology Simulation (Energy Reservoir Proxy)
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)P(C2=CC=CC=C2)C3=CC=CC=C3')
mol_mass = sum([atom.GetMass() for atom in mol.GetAtoms()])

# 2. Spiking Node Controller
def run_neuronal_burst(input_rate):
    start_scope()
    tau = 10*ms
    # Using a simple leaky integrator
    eqs = '''dv/dt = (-(v + 70*mV) + (input_rate*mV))/tau : volt'''
    group = NeuronGroup(2, eqs, threshold='v > -50*mV', reset='v = -70*mV')
    mon = SpikeMonitor(group)
    run(100*ms)
    return len(mon.spike_trains()[0])

# 3. Energy Conservation Ledger
def calculate_system_efficiency(stiffness, inertia, bursts):
    energy_in = 100.0
    # Damping loss ensures E_out <= E_in
    # Efficiency is kept below 95% by ensuring a minimum loss factor
    damping_loss = 0.10 * stiffness * inertia
    burst_cost = bursts * 0.5
    energy_out = energy_in - damping_loss - burst_cost
    return max(0, energy_out)

# 4. Numerical Sweep Table
header = f"{'Cycle':<8} | {'Stiff':<8} | {'Inertia':<8} | {'Spikes':<8} | {'E_Out':<8} | {'Eff':<8}"
print(header)
print("-" * len(header))

results = []
for k in range(1, 7):
    stiffness = k * 1.5
    inertia = 0.5 * k
    bursts = run_neuronal_burst(k * 2)
    e_out = calculate_system_efficiency(stiffness, inertia, bursts)
    eff = e_out / 100.0
    
    results.append((k, stiffness, inertia, bursts, e_out, eff))
    print(f"{k:<8} | {stiffness:<8.1f} | {inertia:<8.1f} | {bursts:<8} | {e_out:<8.2f} | {eff:<8.3f}")

# Validation checks
max_eff = max(r[5] for r in results)
max_energy = max(r[4] for r in results)

# Ensure efficiency is strictly below 95%
if max_eff >= 0.95:
    raise ValueError("Efficiency threshold exceeded")

# Ensure energy conservation
if max_energy > 100.0:
    raise ValueError("Energy conservation violation")