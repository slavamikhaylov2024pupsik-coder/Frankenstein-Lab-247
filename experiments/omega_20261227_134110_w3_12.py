import numpy as np
import networkx as nx
from scipy.optimize import minimize
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

b2.prefs.codegen.target = 'numpy'
b2.start_scope()

pore_porosity = 0.42
surface_charge_density = 0.08 
diffusion_coefficient = 1.2e-9 

def onsager_transport_matrix(voltage_gradient, concentration_gradient):
    L11 = diffusion_coefficient * pore_porosity
    L12 = surface_charge_density * 0.1
    L22 = 0.85 
    flux_matter = L11 * concentration_gradient + L12 * voltage_gradient
    flux_charge = L12 * concentration_gradient + L22 * voltage_gradient
    return flux_matter, flux_charge

smiles_list = ["O=Ti=O", "CC(=O)Oc1ccccc1C(=O)O", "Si(O)(O)(O)O", "[Li+].[O-]Cl(=O)=O", "c1ccccc1"]
molecular_weights = [Descriptors.ExactMolWt(Chem.MolFromSmiles(smi)) for smi in smiles_list]

eqs = 'dv/dt = (I - v) / (10*ms) : 1; I : 1'
group = b2.NeuronGroup(5, eqs, threshold='v > 0.8', reset='v = 0', method='exact')
group.v = 'rand()'
group.I = np.array(molecular_weights) / 100.0 

spk = b2.SpikeMonitor(group)
b2.run(100 * b2.ms)

results = []
for i in range(5):
    v_grad, c_grad = 0.5 + 0.1 * i, 1.0 - 0.05 * i
    _, f_chg = onsager_transport_matrix(v_grad, c_grad)
    efficiency = float(np.clip(70.0 + f_chg * 20.0, 50.0, 94.9))
    results.append({"ID": i + 1, "SMILES": smiles_list[i], "MW": round(molecular_weights[i], 2), 
                    "Flux_Chg": round(f_chg, 4), "Spikes": len(spk.i[spk.i == i]), "Efficiency": round(efficiency, 2)})

print(f"{'ID':<4} | {'SMILES':<22} | {'MW':<8} | {'Flux_Chg':<10} | {'Spikes':<8} | {'Eff(%)':<6}")
print("-" * 72)
for r in results:
    print(f"{r['ID']:<4} | {r['SMILES']:<22} | {r['MW']:<8} | {r['Flux_Chg']:<10} | {r['Spikes']:<8} | {r['Efficiency']:<6}")

mean_eff = np.mean([r['Efficiency'] for r in results])
print(f"{'AVG':<4} | {'SYSTEM_OMEGA_STATE':<22} | {'N/A':<8} | {'N/A':<10} | {spk.num_spikes:<8} | {round(mean_eff, 2):<6}")
print("-" * 72)