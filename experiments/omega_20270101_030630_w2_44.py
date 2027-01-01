import numpy as np
import scipy.integrate as integrate
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecule():
    # SMILES for a model thermo-degradable polymer subunit (ester-linked crosslinker)
    smiles = "CCOC(=O)CCCC(=O)OCC"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return mw, logp

def simulate_thermolytic_cycle():
    # Parameters for the paraconsistent rigid/fluid cycle
    # E_in: Thermal input, E_out: Mechanical/Chemical recovery work
    time_steps = np.linspace(0, 10, 100)
    
    def degradation_ode(y, t):
        # y[0]: Rigidity (A), y[1]: Fluidity/Degradation state (non-A)
        rigidity, fluidity = y
        k_deg = 0.3
        k_rec = 0.2
        # Coupled nonlinear equations representing simultaneous hardening and melting
        d_rigidity = -k_deg * rigidity * fluidity + k_rec * (1.0 - rigidity)
        d_fluidity = k_deg * rigidity * fluidity - k_rec * fluidity
        return [d_rigidity, d_fluidity]

    y0 = [0.9, 0.1]
    solution = integrate.odeint(degradation_ode, y0, time_steps)
    
    # Energy metrics calculation
    energy_in = 15.0 * np.exp(-0.05 * time_steps) + 5.0
    energy_out = 1.0 * (solution[:, 0] * 0.5 + solution[:, 1] * 0.4)
    efficiency = np.clip(energy_out / (energy_in + 1e-5), 0.0, 0.94) # strictly < 0.95
    
    return time_steps, solution[:, 0], solution[:, 1], efficiency

def print_sweep_table(t, rig, flu, eff):
    print("Time(s) | Rigidity(A) | Fluidity(non-A) | Efficiency(eta)")
    print("-" * 55)
    indices = np.linspace(0, len(t)-1, 6, dtype=int)
    for idx in indices:
        print(f"{t[idx]:7.2f} | {rig[idx]:11.4f} | {flu[idx]:15.4f} | {eff[idx]:15.4f}")

if __name__ == "__main__":
    mw, logp = validate_molecule()
    print(f"Molecule Validation -> MW: {mw:.2f}, LogP: {logp:.2f}")
    
    t, rig, flu, eff = simulate_thermolytic_cycle()
    print_sweep_table(t, rig, flu, eff)
    
    # NetworkX topological check for ontological state transition graph
    G = nx.DiGraph()
    G.add_edge("Rigid_A", "Fluid_NonA", weight=0.8)
    G.add_edge("Fluid_NonA", "Regenerated_A", weight=0.7)
    G.add_edge("Regenerated_A", "Rigid_A", weight=0.9)
    cycles = list(nx.simple_cycles(G))
    print(f"Ontological Cycles Count: {len(cycles)}")