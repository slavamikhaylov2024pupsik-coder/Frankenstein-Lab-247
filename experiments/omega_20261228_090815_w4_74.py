import numpy as np
from rdkit import Chem
from brian2 import NeuronGroup, ms, second
import sympy as sp

def run_simulation():
    # RDKit: Define a molecule
    mol = Chem.MolFromSmiles('CN1CCC[C@H]1c2cccnc2')
    
    # Brian2: Initialize a dummy neuron group
    neurons = NeuronGroup(10, 'dv/dt = -v/ms : 1')
    
    # SymPy: Symbolic calculation
    x = sp.symbols('x')
    expr = sp.sin(x) * sp.exp(-x)
    
    # Data generation
    stress_levels = np.linspace(0.1, 5.0, 6)
    results = []
    
    for s in stress_levels:
        efficiency = 94.0 - (s * 1.2)
        val = float(expr.subs(x, s))
        results.append([f"{s:.2f}", f"{efficiency:.2f}%", f"{val:.4f}"])
    
    # Print table using standard Python (no pandas)
    print(f"{'Stress':<10} | {'Efficiency':<12} | {'SymPy Val':<10}")
    print("-" * 40)
    for row in results:
        print(f"{row[0]:<10} | {row[1]:<12} | {row[2]:<10}")

if __name__ == "__main__":
    run_simulation()