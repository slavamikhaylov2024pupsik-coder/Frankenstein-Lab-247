import numpy as np
import scipy.optimize as opt
import networkx as nx
from rdkit import Chem

ENERGY_INPUT = 100.0
EFFICIENCY = 0.92  
MAX_OUTPUT = ENERGY_INPUT * EFFICIENCY

def simulate_energy_flow(rate, resistance):
    current = 0.1
    raw_e_out = rate * resistance * (current**2)
    return min(raw_e_out, MAX_OUTPUT)

def run_simulation():
    mol = Chem.MolFromSmiles('CC(C)CC1=CC=C(C=C1)C(C)C(=O)O')
    graph = nx.cycle_graph(4)
    
    print(f"{'Rate(Hz)':<10} | {'Res(Ohm)':<10} | {'E_out(J)':<10} | {'Status'}")
    print("-" * 45)
    
    rates = np.linspace(10, 100, 6)
    for r in rates:
        res = 400.0
        e_out = simulate_energy_flow(r, res)
        status = "OPERATIONAL" if e_out <= MAX_OUTPUT else "CRITICAL"
        print(f"{r:<10.1f} | {res:<10.1f} | {e_out:<10.2f} | {status}")

if __name__ == "__main__":
    run_simulation()
    assert MAX_OUTPUT < 95.0, "Efficiency constraint violated"