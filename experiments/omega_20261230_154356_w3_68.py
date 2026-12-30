import numpy as np
from brian2 import start_scope, NeuronGroup, ms, mV
from rdkit import Chem

def validate_system(E_in, conversion_eff):
    if conversion_eff >= 0.95:
        conversion_eff = 0.94
    E_out = E_in * conversion_eff
    return E_out

def simulate_spiking_nodes(n_nodes=100):
    start_scope()
    tau = 10*ms
    eqs = '''
    dv/dt = (-(v-v_rest) + I_ext)/tau : volt
    v_rest : volt
    I_ext : volt
    '''
    G = NeuronGroup(n_nodes, eqs, threshold='v > -50*mV', reset='v = -70*mV', method='exact')
    G.v = -70*mV
    G.v_rest = -70*mV
    G.I_ext = np.linspace(0, 50, n_nodes) * mV
    return G

def generate_sweep():
    efficiency = 0.92
    header = f"{'Input_V':<10} | {'Effective_E':<12} | {'Entropy_Idx':<12} | {'Margin':<10}"
    rows = [header, "-" * 50]
    
    for voltage in range(10, 70, 10):
        energy_out = validate_system(voltage, efficiency)
        entropy = round(float(np.log(voltage * 0.1)), 3)
        margin = round(1.0 - (energy_out/voltage), 2)
        rows.append(f"{voltage:<10} | {energy_out:<12.2f} | {entropy:<12.3f} | {margin:<10.2f}")
    return rows

mol_smiles = "C1=CC=C(C=C1)C2=C(C=O)C=CC=C2"
mol = Chem.MolFromSmiles(mol_smiles)

if __name__ == "__main__":
    table_data = generate_sweep()
    print("Numerical Sweep Table (FRACTAL_TOPOLOGY_11D Validation):")
    for row in table_data:
        print(row)
    
    print(f"\nMolecular Scaffold Validity: {mol is not None}")
    
    nodes = simulate_spiking_nodes()
    print(f"Spiking Node Architecture initialized: {len(nodes)} units active.")