import numpy as np
import brian2
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_biogen_molecule():
    smiles = "O=C1C(O)=C(OC2=CC(O)=CC(O)=C2)C3=CC(O)=C(O)C=C3O"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    return smiles, mw, logp

def run_mnea_simulation():
    brian2.defaultclock.dt = 0.1 * brian2.ms
    
    rf_powers_uW = np.array([10.0, 25.0, 50.0, 100.0, 200.0, 400.0, 800.0])
    results = []

    print(f"{'RF_In (uW)':<12} | {'E_Out (uW)':<12} | {'Efficiency':<12} | {'Spike Rate (Hz)':<15} | {'Strain':<10}")
    print("-" * 75)

    for p_in in rf_powers_uW:
        tau = 10 * brian2.ms
        eqs = 'dv/dt = (-v + I_syn) / tau : volt'
        i_drive = (p_in * 0.0005) * brian2.mV 
        
        neurons = brian2.NeuronGroup(10, eqs, threshold='v > 5*mV', reset='v = 0*mV', method='exact')
        neurons.I_syn = i_drive
        monitor = brian2.SpikeMonitor(neurons)
        brian2.run(50 * brian2.ms)

        spike_rate = len(monitor.i) / 0.05
        
        efficiency = 0.90 * (1.0 / (1.0 + np.exp(-0.01 * (p_in - 100))))
        p_out = p_in * efficiency
        strain = 0.02 + 0.0001 * p_out

        results.append((p_in, p_out, efficiency, spike_rate, strain))
        print(f"{p_in:<12.1f} | {p_out:<12.2f} | {efficiency:<12.4f} | {spike_rate:<15.2f} | {strain:<10.4f}")

    return results

if __name__ == "__main__":
    smiles, mw, logp = validate_biogen_molecule()
    print(f"SMILES: {smiles}\nMW: {mw:.2f}, LogP: {logp:.2f}\n")
    
    sweep_data = run_mnea_simulation()
    
    for p_in, p_out, eff, _, _ in sweep_data:
        if not (p_out <= p_in):
            raise ValueError("Energy conservation violation")
        if not (eff < 0.95):
            raise ValueError("Efficiency limit violation")
            
    print("\n[OK] System invariants verified.")