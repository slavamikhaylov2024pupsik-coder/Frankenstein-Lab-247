import numpy as np
import networkx as nx
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    smiles = "CC(C)(C)CC1=CC(=C(C(=C1)C(C)(C)C)O)C" 
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    fluences = np.logspace(9, 17, 7)
    aperture_eff = []
    power_gen = []
    
    for phi in fluences:
        kappa_eff = 1.0 / (1.0 + (phi / 1e13)**0.5)
        eff_aperture = 0.75 * kappa_eff * 1e-4
        power = (np.log10(phi) * 0.045) * kappa_eff
        aperture_eff.append(eff_aperture)
        power_gen.append(power)

    # Simplified ODE-based spiking-like response using scipy to avoid brian2 unit import issues
    def neuron_model(y, t, I_ext):
        v, u = y
        dvdt = (0.04*v**2 + 5*v + 140 - u + I_ext)
        dudt = 0.02 * (0.2 * v - u)
        return [dvdt, dudt]

    t = np.linspace(0, 100, 100)
    I_exts = [10.0, 12.0, 5.0, 2.0, 1.0, 0.5, 0.2]
    spk_counts = []
    
    for I in I_exts:
        sol = odeint(neuron_model, [-65.0, -13.0], t, args=(I,))
        spikes = np.sum(sol[:, 0] >= 30)
        spk_counts.append(int(spikes))

    G = nx.cycle_graph(7)
    nx.set_node_attributes(G, {i: {'state': 'rigid' if i%2==0 else 'fluid'} for i in range(7)})
    stability_metric = nx.algebraic_connectivity(G)

    print("Fluence (n/cm^2) | Eff. Aperture (m^2) | Power (mW) | SNN Spikes | Mol MW (g/mol) | Stability")
    print("-" * 85)
    for i in range(len(fluences)):
        print(f"{fluences[i]:.2e}    | {aperture_eff[i]:.5f}          | {power_gen[i]:.4f}     | {spk_counts[i]:<10} | {mw:.2f}         | {stability_metric:.3f}")

if __name__ == "__main__":
    run_simulation()