import numpy as np
import networkx as nx
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.constants as const

smiles_list = [
    "C1=NC2=C(N1)C(=O)NC(=N2)N", 
    "CC1=CN(C(=O)NC1=O)C2CC(C(O2)CO)O", 
    "NC1=NC(=O)C(=CN1)C2CC(C(O2)CO)O" 
]

molecular_weights = []
for smi in smiles_list:
    mol = Chem.MolFromSmiles(smi)
    molecular_weights.append(Descriptors.ExactMolWt(mol))

np.random.seed(42)
neuron_voltages = np.random.rand(100) * 0.5
degradation_energy = np.random.rand(100) * 0.1

freq = 1e3 
viscosity = 1.2e-3 
particle_radius = 5e-6 
magnetic_moment = 1.55 * 4/3 * np.pi * (particle_radius**3) 
field_gradient = 1e4 

velocity = (magnetic_moment * field_gradient) / (6 * np.pi * viscosity * particle_radius)

results = []
cycles = 6
for i in range(1, cycles + 1):
    degradation_entropy = i * 0.043
    optical_efficiency = 94.5 - (i * 0.8) 
    dna_stability_factor = 0.999 ** i
    snn_spike_count = int(np.mean(neuron_voltages) * 1000 + i * 14)
    
    results.append({
        "Cycle": i,
        "Opt_Eff_%": round(optical_efficiency, 2),
        "Viscosity_Pa_s": round(viscosity * (1 + 0.1*i), 5),
        "Velocity_um_s": round(velocity * 1e6, 2),
        "DNA_Stability": round(dna_stability_factor, 4),
        "SNN_Spikes": snn_spike_count,
        "Entropy_J_K": f"{degradation_entropy * const.k:.3e}"
    })

print("Cycle | Opt_Eff(%) | Viscosity(Pa*s) | Vel(um/s) | DNA_Stab | Spikes | Entropy(J/K)")
print("-" * 75)
for r in results:
    print(f"{r['Cycle']:<5} | {r['Opt_Eff_%']:<10} | {r['Viscosity_Pa_s']:<15} | {r['Velocity_um_s']:<9} | {r['DNA_Stability']:<8} | {r['SNN_Spikes']:<6} | {r['Entropy_J_K']}")