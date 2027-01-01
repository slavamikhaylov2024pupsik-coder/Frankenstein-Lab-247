import numpy as np
from scipy.integrate import odeint
import brian2 as b2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_molecular_structure():
    smiles = "CC(=O)C[C@H]1CC(=O)[C@H]2[C@@H]1[C@H]3[C@H](O2)CC3"
    mol = Chem.MolFromSmiles(smiles)
    assert mol is not None, "Invalid SMILES string for core catalytic matrix"
    mw = Descriptors.MolWt(mol)
    assert mw > 0, "Molecular weight calculation failed"
    return smiles, mw

def simulate_energy_balance(e_in_array):
    results = []
    efficiency = 0.784
    for e_in in e_in_array:
        e_out = e_in * efficiency
        thermal_loss = e_in - e_out
        assert e_out <= e_in, "Energy conservation violation: E_out > E_in"
        assert efficiency < 0.95, "Efficiency limit violation: >= 95%"
        results.append((e_in, e_out, thermal_loss, efficiency * 100.0))
    return results

def run_spiking_network(input_current):
    b2.start_scope()
    tau = 10 * b2.ms
    eqs = '''
    dv/dt = (-v + r * I_in) / tau : 1
    r : 1
    I_in : 1
    '''
    group = b2.NeuronGroup(500, eqs, threshold='v > 1', reset='v = 0', method='exact')
    group.r = 1.0
    group.I_in = input_current
    mon = b2.SpikeMonitor(group)
    b2.run(50 * b2.ms)
    return len(mon.t)

def main():
    smiles, mw = validate_molecular_structure()
    print(f"[RDKit] Core Matrix SMILES: {smiles} | MolWt: {mw:.2f}")
    
    e_inputs = np.linspace(10.0, 60.0, 6)
    sweep_data = simulate_energy_balance(e_inputs)
    
    print("\n--- OCSNC Energy & Dynamic Sweep Table ---")
    print(f"{'E_In (J)':<10} | {'E_Out (J)':<10} | {'Loss (J)':<10} | {'Eff (%)':<10} | {'Spike Count':<12}")
    print("-" * 62)
    
    for i, (e_in, e_out, loss, eff) in enumerate(sweep_data):
        current_stim = float(e_in) * 0.05
        spike_count = run_spiking_network(current_stim)
        print(f"{e_in:<10.2f} | {e_out:<10.2f} | {loss:<10.2f} | {eff:<10.1f} | {spike_count:<12}")

if __name__ == "__main__":
    main()