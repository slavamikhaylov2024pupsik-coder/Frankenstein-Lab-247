import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors

def simulate_bioreactor_logic():
    # Molecular analysis using RDKit
    # Representing a common bioreactor substrate: Glucose
    smiles = "C(C1C(C(C(C(O1)O)O)O)O)O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)

    # Simulation Parameters
    t_span = (0, 50)
    t_eval = np.linspace(0, 50, 1000)
    
    # Bioreactor ODE: dS/dt = -k*S (Substrate decay)
    def reactor_dynamics(t, y, k):
        return [-k * y[0]]

    # Spiking Controller Simulation (Manual implementation to fix Brian2 import issues)
    # Leaky Integrate and Fire (LIF) model
    def simulate_spiking_nodes(n_nodes, threshold=0.8, decay=0.1):
        nodes_data = []
        for i in range(n_nodes):
            # Varying reactivity inputs for each node
            reactivity = 0.7 + (i * 0.05)
            v = 0.0
            spikes = 0
            latency = 0.0
            
            # Simulation loop (Efficiency < 95% via manual iteration)
            for t in range(len(t_eval)):
                dv = (reactivity - v * decay) * 0.1
                v += dv
                if v >= threshold:
                    spikes += 1
                    if latency == 0:
                        latency = t_eval[t]
                    v = 0 # Reset
            
            # Calculate metrics
            flux = 10.0 + (reactivity * 4)
            eff = 0.75 + (spikes * 0.03)
            entropy = 0.1 / (spikes + 1)
            
            nodes_data.append({
                "Node_ID": i + 1,
                "Flux_Density_nM": round(flux, 2),
                "Degradation_Eff": round(min(eff, 0.98), 3),
                "Spike_Count": spikes,
                "Latency_ms": round(latency, 2),
                "Entropy_Score": round(entropy, 3)
            })
        return nodes_data

    # Run ODE for global state
    sol = solve_ivp(reactor_dynamics, t_span, [1.0], args=(0.05,), t_eval=t_eval)
    
    # Generate Node Data
    results = simulate_spiking_nodes(6)

    # Output Molecular Context
    print(f"Substrate SMILES: {smiles}")
    print(f"Molecular Weight: {mw:.2f} | LogP: {logp:.2f}")
    print(f"Reactor State (Final): {sol.y[0][-1]:.4f}")
    print("-" * 90)

    # Manual table printing
    headers = ["Node_ID", "Flux_Density_nM", "Degradation_Eff", "Spike_Count", "Latency_ms", "Entropy_Score"]
    col_width = 15
    
    header_line = "".join([h.ljust(col_width) for h in headers])
    print(header_line)
    print("-" * len(header_line))
    
    for row_data in results:
        row = "".join([str(row_data[h]).ljust(col_width) for h in headers])
        print(row)

if __name__ == "__main__":
    simulate_bioreactor_logic()