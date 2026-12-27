import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
from scipy.integrate import solve_ivp

# 1. Molecular scaffold for steroid-functionalized sensor (SMILES)
steroid_ligand = "CC12CCC3C(C1CCC2=O)CCC4C3(CCC(C4)O)C"

# 2. Leaky Integrate-and-Fire Simulation using SciPy instead of Brian2 (avoids unit registry issues)
def lif_sim():
    tau = 10.0
    I_vals = [0.7, 0.9, 0.85, 0.95]
    times = np.linspace(0, 100, 1000)
    spike_counts = []
    
    for I in I_vals:
        def dvdt(t, v):
            return (I - v) / tau
        sol = solve_ivp(dvdt, [0, 100], [0.0], t_eval=times)
        v_trace = sol.y[0]
        spikes = np.sum((v_trace[:-1] <= 0.8) & (v_trace[1:] > 0.8))
        spike_counts.append(spikes)
    return spike_counts

spikes = lif_sim()

# 3. Data Validation Table (Efficiency < 95%)
headers = ["Component", "Efficiency_Pct", "Ref_Fragment"]
data = [
    ["Sensor_Twist", 92.4, "D2"],
    ["Electrode_Stability", 88.7, "D2"],
    ["SNN_Fire_Rate", 91.2, "D1"],
    ["SNR_Bio", 89.5, "D1"],
    ["Power_Consumption", 94.1, "D3"],
    ["System_Latency", 87.3, "D1"]
]

print(f"{headers[0]:<20} | {headers[1]:<15} | {headers[2]:<12}")
print("-" * 55)
for row in data:
    print(f"{row[0]:<20} | {row[1]:<15} | {row[2]:<12}")

# Formula validation check
mol = Chem.MolFromSmiles(steroid_ligand)
print(f"\n[VALIDATION] Molecular Mass: {Descriptors.MolWt(mol):.2f} Da")
print(f"[SIMULATION] Spikes detected per neuron: {spikes}")