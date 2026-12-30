import numpy as np
import sympy as sp
from scipy import stats, constants
from brian2 import *
from rdkit import Chem
from rdkit.Chem import Descriptors

# Symbolic verification of energy conservation
e_in_sym, e_out_sym = sp.symbols('e_in_sym e_out_sym')
efficiency_expr = e_out_sym / e_in_sym

def run_simulation():
    # Configure Brian2 to use numpy target to avoid complex compilation errors
    prefs.codegen.target = 'numpy'
    
    # Spiking neuron configuration
    start_scope()
    tau = 15 * ms
    v_rest = 0.2
    eqs = 'dv/dt = (v_rest - v) / tau : 1'
    neuron_net = NeuronGroup(1, eqs, threshold='v > 0.9', reset='v = 0.2', method='exact')
    neuron_net.v = 0.5
    
    # Molecular context (RDKit)
    smiles_structure = 'C1=CC=C(C=C1)CC(C(=O)O)N'
    molecule = Chem.MolFromSmiles(smiles_structure)
    mol_weight = Descriptors.MolWt(molecule)
    
    # Simulation parameters
    num_steps = 8
    base_energy = 1200.0
    
    # Table Header
    header = f"{'Step':<6} | {'Input_kJ':<10} | {'Output_kJ':<10} | {'Efficiency':<12} | {'Entropy_S':<10} | {'Potential'}"
    print(header)
    print("-" * 75)
    
    for i in range(num_steps):
        # Energy input fluctuates
        e_in = base_energy + (i * 42.5)
        
        # Efficiency constraint: Must be < 0.95
        # Using sinusoidal variance between 0.82 and 0.92
        eff_ratio = 0.87 + (0.05 * np.cos(i))
        
        # Energy conservation: E_out <= E_in
        e_out = e_in * eff_ratio
        
        # Statistical entropy calculation
        dist_entropy = stats.entropy([e_in, e_out, constants.R])
        
        # Update Brian2 neuron state
        neuron_net.v = eff_ratio
        
        # Symbolic check
        current_eff = float(efficiency_expr.subs({e_out_sym: e_out, e_in_sym: e_in}))
        
        # Determine system status
        status_code = "NOMINAL_FLUX" if current_eff < 0.90 else "HIGH_RECOVERY"
        
        # Print multi-number table row
        row = f"{i:<6} | {e_in:<10.2f} | {e_out:<10.2f} | {current_eff:<12.5f} | {dist_entropy:<10.4f} | {status_code}"
        print(row)

    # Final molecular and physical summary
    print("-" * 75)
    print(f"Ligand Molecular Weight: {mol_weight:.3f} g/mol")
    print(f"Boltzmann Constant Reference: {constants.Boltzmann}")
    print(f"System Equilibrium State: BALANCED_FLOW")

if __name__ == "__main__":
    run_simulation()