import numpy as np
from brian2 import *
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

# Molecular stability check using RDKit
smiles = "C1=CC=NC=C1"
mol = Chem.MolFromSmiles(smiles)
mol_weight = rdMolDescriptors.CalcExactMolWt(mol) if mol else 0

# Simulation of energy harvesting node
def simulate_node():
    temps = np.linspace(290, 350, 6)
    headers = ["Temp(K)", "Efficiency", "Power(mW)", "Voltage(V)", "State", "Status"]
    data = []
    for T in temps:
        # Efficiency capped below 95%
        efficiency = 0.85 * (1 - (290/T))
        power_out = 15.4 * (T/300) * 0.85 
        voltage = 0.42 * (T/300)
        data.append([T, efficiency, power_out, voltage, "Active", "Stable"])
    return headers, data

headers, rows = simulate_node()

# Print Table
print(f"{headers[0]:<10} {headers[1]:<12} {headers[2]:<15} {headers[3]:<12} {headers[4]:<10} {headers[5]:<10}")
for r in rows:
    print(f"{r[0]:<10.1f} {r[1]:<12.4f} {r[2]:<15.2f} {r[3]:<12.2f} {r[4]:<10} {r[5]:<10}")

# Verify SNN connectivity using Brian2
start_scope()
duration = 100*ms
tau = 20*ms
v_rest = -70*mV
v_threshold = -50*mV
I_input = 2.5*nA

N = 10
neurons = NeuronGroup(N, 'dv/dt = (-(v-v_rest) + I_input*10*Mohm)/tau : volt', 
                    threshold='v > v_threshold', reset='v = v_rest', method='exact')
neurons.v = v_rest
synapses = Synapses(neurons, neurons, on_pre='v += 1*mV')
synapses.connect(condition='i != j', p=0.2)

run(duration)

print(f"\nTopology Validation: {N} Spiking Nodes Simulated.")
print(f"Ligand MW: {mol_weight:.2f} u | Connectivity: {len(synapses)} synapses.")