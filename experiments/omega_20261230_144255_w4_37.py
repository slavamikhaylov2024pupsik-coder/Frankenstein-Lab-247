import numpy as np
from brian2 import *
from rdkit import Chem

# Chemical scaffold definition: Poly(p-phenylenevinylene) derivative for actuator fibers
mol = Chem.MolFromSmiles('C1=CC=C(C=C1)C=CC2=CC=CC=C2')
mass_density = 1.2  # g/cm3

def simulate_morphology_dynamics(stiffness_factor, input_energy):
    # Energy Conservation: E_out <= E_in
    loss_factor = 0.08  # Internal dissipation
    e_out = input_energy * (1 - loss_factor) * (1 - abs(1 - stiffness_factor))
    return e_out

def run_system_sweep():
    # Simulation parameters
    stiffness_values = np.linspace(0.5, 1.5, 6)
    input_energies = np.array([100.0] * 6)
    results = []
    
    for s, e_in in zip(stiffness_values, input_energies):
        e_out = simulate_morphology_dynamics(s, e_in)
        efficiency = (e_out / e_in) * 100
        results.append([s, e_in, e_out, efficiency, e_out < e_in, efficiency < 95])
        
    return results

# Brian2 SNN Setup for System 2 Control
start_scope()
eqs = '''
dv/dt = (I - v) / (10*ms) : 1
I : 1
'''
group = NeuronGroup(6, eqs, threshold='v > 1', reset='v = 0')
group.I = [0.5, 0.7, 0.9, 1.1, 1.3, 1.5]

run(10*ms)

# Output sweep without pandas dependency
sweep_results = run_system_sweep()
header = f"{'Stiffness':<12} {'E_in':<10} {'E_out':<10} {'Eff_Pct':<10} {'Conserved':<10} {'Limit_Check':<12}"
print(header)
print("-" * len(header))
for row in sweep_results:
    print(f"{row[0]:<12.2f} {row[1]:<10.2f} {row[2]:<10.2f} {row[3]:<10.2f} {str(row[4]):<10} {str(row[5]):<12}")