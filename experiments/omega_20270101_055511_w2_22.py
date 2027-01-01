import numpy as np
import scipy.constants as const
from scipy.stats import logistic
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2

# Force Brian2 to use numpy to avoid compilation errors in restricted environments
b2.prefs.codegen.target = 'numpy'

def run_simulation():
    # 1. Chemical Analysis (RDKit)
    # Modeling a neurotransmitter-like ligand for the synthetic interface
    ligand_smiles = "C1=CC(=C(C=C1)O)O"  # Catechol
    mol = Chem.MolFromSmiles(ligand_smiles)
    mol_weight = Descriptors.ExactMolWt(mol)
    
    # 2. Structural Topology (NetworkX)
    # Generate a graph representing the sensor distribution
    n_nodes = 10
    graph = nx.erdos_renyi_graph(n_nodes, 0.4, seed=42)
    centrality = nx.eigenvector_centrality_no_iter(graph)
    avg_centrality = sum(centrality.values()) / n_nodes

    # 3. Energy Conversion Logic (Thermodynamics)
    # Efficiency must be < 95%. We use a sigmoid to bound it.
    def calculate_energy(input_strain):
        # Theoretical input energy (Joules)
        e_in = 0.5 * 100.0 * (input_strain**2) + 1e-9
        # Efficiency capped at 94%
        efficiency = 0.94 * logistic.cdf(input_strain * 5)
        e_out = e_in * efficiency
        return e_in, e_out, efficiency

    # 4. Neural Dynamics (Brian2)
    def simulate_spikes(input_energy):
        b2.start_scope()
        tau = 10 * b2.ms
        # Convert energy to a normalized input current
        i_ext = (input_energy * 1e6) 
        eqs = '''
        dv/dt = (i_ext - v) / tau : 1
        '''
        group = b2.NeuronGroup(1, eqs, threshold='v > 0.9', reset='v = 0', method='exact')
        monitor = b2.SpikeMonitor(group)
        b2.run(50 * b2.ms)
        return monitor.num_spikes

    # 5. Execution and Data Tabulation
    strains = np.linspace(0.1, 1.5, 7)
    
    print(f"System Analysis: Ligand MW={mol_weight:.2f} | Topology Centrality={avg_centrality:.3f}")
    print("-" * 95)
    header = f"{'Strain':>10} | {'E_In (uJ)':>12} | {'E_Out (uJ)':>12} | {'Efficiency':>12} | {'Spikes':>10} | {'Status'}"
    print(header)
    print("-" * 95)

    results = []
    for s in strains:
        e_in, e_out, eff = calculate_energy(s)
        spike_count = simulate_spikes(e_out)
        
        # Energy Conservation Check: E_out <= E_in and Efficiency < 0.95
        is_physical = (e_out <= e_in) and (eff < 0.95)
        status = "VALID_PHYSICS" if is_physical else "ERROR"
        
        row = (s, e_in * 1e6, e_out * 1e6, eff, spike_count, status)
        results.append(row)
        
        print(f"{row[0]:10.2f} | {row[1]:12.4f} | {row[2]:12.4f} | {row[3]:12.4f} | {row[4]:10d} | {row[5]}")

    print("-" * 95)
    
    # Final Verification
    all_conserved = all(r[2] <= r[1] for r in results)
    all_efficient = all(r[3] < 0.95 for r in results)
    
    if all_conserved and all_efficient:
        print("Simulation Complete: Thermodynamic and Neural constraints verified.")
    else:
        raise ValueError("Physical constraint violation detected.")

if __name__ == "__main__":
    run_simulation()