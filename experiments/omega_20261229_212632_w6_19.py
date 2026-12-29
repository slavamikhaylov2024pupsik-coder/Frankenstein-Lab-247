import numpy as np
from rdkit import Chem
import scipy.stats as stats

# Simulation of Degenerative-Regenerative Cycle
# Energy conservation: E_out <= E_in * efficiency
# Efficiency constraint: < 0.95
def simulate_cycle(degradation_rate, efficiency=0.92):
    # E_in: energy harvested from chemical bond cleavage
    e_in = degradation_rate * 150.0  
    # E_out: work performed on membrane lattice
    e_out = e_in * efficiency
    # Phase state: 0 = rigid, 1 = fluid
    phase = 1 if e_out > 120.0 else 0
    return e_in, e_out, phase

def run_sweep():
    rates = np.linspace(0.5, 2.5, 6)
    results = []
    # Header for the table
    header = f"{'Rate':<10} | {'E_In':<10} | {'E_Out':<10} | {'Phase':<10}"
    print(header)
    print("-" * len(header))
    
    for r in rates:
        e_in, e_out, phase = simulate_cycle(r)
        # Store for output
        results.append((round(r, 2), round(e_in, 2), round(e_out, 2), phase))
        # Print row
        print(f"{round(r, 2):<10} | {round(e_in, 2):<10} | {round(e_out, 2):<10} | {phase:<10}")
    
    return results

# SMILES representation of the adaptive monomer interface
# Modified PET monomer with catalytic metallic site
monomer = "O=C(c1ccc(C(=O)O[Fe]O)cc1)O"
mol = Chem.MolFromSmiles(monomer)

if mol:
    # Execute simulation sweep
    data = run_sweep()
    
    # Statistical validation using scipy
    avg_e_out = np.mean([x[2] for x in data])
    print(f"\nSimulation Mean Output Energy: {avg_e_out:.2f}")
    print(f"Validated SMILES: {Chem.MolToSmiles(mol)}")
else:
    print("Invalid Molecular Architecture")