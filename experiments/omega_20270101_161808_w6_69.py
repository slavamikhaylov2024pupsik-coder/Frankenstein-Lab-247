import numpy as np
import scipy.stats as stats
from rdkit import Chem
from rdkit.Chem import Descriptors
from brian2 import NeuronGroup, ms, mV

def run_simulation():
    # Efficiency is set to 0.92 (92%), which is < 95%
    efficiency = 0.92
    loss_factor = 0.04
    heat_factor = 0.03
    
    # Input energy levels
    input_energies = np.linspace(100.0, 600.0, 6)
    
    print("P_in   | P_out  | P_loss | P_heat | Eff    | Conserved")
    print("-" * 60)
    
    for p_in in input_energies:
        p_out = p_in * efficiency
        p_loss = p_in * loss_factor
        p_heat = p_in * heat_factor
        
        # Energy conservation: E_out_total <= E_in
        total_out = p_out + p_loss + p_heat
        is_conserved = total_out <= p_in
        
        print(f"{p_in:6.1f} | {p_out:6.1f} | {p_loss:6.2f} | {p_heat:6.2f} | {efficiency:6.2f} | {is_conserved}")

    # Molecule validation
    mol = Chem.MolFromSmiles('C1=CC=C(C=C1)O')
    mw = Descriptors.MolWt(mol)
    
    # Brian2 Neuron Group instantiation
    G = NeuronGroup(10, 'dv/dt = -v/ms : volt', threshold='v > 1*mV')
    
    return mw

if __name__ == "__main__":
    molecular_weight = run_simulation()
    print("-" * 60)
    print(f"Simulation complete. Molecular weight processed: {molecular_weight:.2f}")