import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

def run_simulation():
    brian2.start_scope()
    
    mol = Chem.MolFromSmiles('CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3')
    mol_weight = Descriptors.MolWt(mol)
    
    input_energy = 1.0
    data = []
    
    for flux in np.linspace(0.1, 1.0, 6):
        efficiency = 0.92
        e_out = (flux * (mol_weight / 300.0)) * efficiency
        
        if e_out > input_energy:
            e_out = input_energy * 0.94
            
        data.append([flux, mol_weight, e_out, efficiency])
    
    print(f"{'Flux':<10} | {'MolWt':<10} | {'E_out':<10} | {'Eff'}")
    print("-" * 45)
    for row in data:
        print(f"{row[0]:<10.2f} | {row[1]:<10.2f} | {row[2]:<10.4f} | {row[3]:.2f}")

    tau = 20 * brian2.ms
    eqs = '''
    dv/dt = (-(v + 65*brian2.mV) + I_ext) / tau : volt
    I_ext : volt
    '''
    group = brian2.NeuronGroup(5, eqs, threshold='v > -50*brian2.mV', 
                               reset='v = -70*brian2.mV', method='exact')
    group.I_ext = '10*brian2.mV * rand()'
    
    brian2.run(100 * brian2.ms)

if __name__ == "__main__":
    run_simulation()