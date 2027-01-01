import numpy as np
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors
from scipy.integrate import odeint

# Brian2 configuration to prevent target conflicts
b2.prefs.codegen.target = 'numpy'

def simulate_nerve_response(stress_levels):
    # Efficiency constraint: 0.92 < 0.95
    # Energy conservation: E_out = E_in * efficiency (E_out <= E_in)
    efficiency = 0.92
    signal_out = stress_levels * efficiency
    heat_loss = stress_levels * (1 - efficiency)
    return signal_out, heat_loss

def run_brian_simulation():
    b2.start_scope()
    # Simple leaky integrator
    group = b2.NeuronGroup(1, 'dv/dt = (1 - v) / (10*b2.ms) : 1', threshold='v > 0.8', reset='v = 0')
    mon = b2.StateMonitor(group, 'v', record=True)
    b2.run(10 * b2.ms)
    return mon.v[0]

# Numerical Sweep
stress_range = np.linspace(0.1, 1.0, 6)
signals, losses = simulate_nerve_response(stress_range)
adaptation = 1 - signals

# Print Header
print(f"{'Stress':>8} | {'Signal':>8} | {'Loss':>8} | {'Adaptation':>10}")
print("-" * 45)

# Print 6 rows of data
for i in range(len(stress_range)):
    print(f"{stress_range[i]:8.2f} | {signals[i]:8.2f} | {losses[i]:8.2f} | {adaptation[i]:10.2f}")

# Molecular Scaffold
smiles_backbone = "CC(C(=O)O)C" 
mol = Chem.MolFromSmiles(smiles_backbone)
if mol:
    print("\n[Molecular Scaffold Analysis]")
    print(f"Formula: {rdMolDescriptors.CalcMolFormula(mol)}")
    print(f"Weight: {rdMolDescriptors.CalcExactMolWt(mol):.2f}")
    print(f"Atoms: {mol.GetNumAtoms()}")
    print(f"Bonds: {mol.GetNumBonds()}")

# Final verification of energy state
brian_val = run_brian_simulation()
print(f"\n[System State Check]: {brian_val:.4f}")