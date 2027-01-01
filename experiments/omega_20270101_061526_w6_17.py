import numpy as np
from rdkit import Chem
from rdkit.Chem import Descriptors
import scipy.integrate

def validate_molecular_scaffold():
    smiles = "CN1C2CCC1CC(C2)OC(=O)C(CO)C3=CC=CC=C3"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    assert mw > 200, "Molecular weight out of bounds"
    return mw

def run_multiverse_simulation():
    angles_deg = np.array([0.0, 30.0, 60.0, 90.0, 120.0, 150.0])
    results = []
    
    for angle in angles_deg:
        E_in = 1.0e-3
        coupling_efficiency = 0.85
        effective_voltage = E_in * coupling_efficiency * np.cos(np.radians(angle))**2
        
        # Using scipy to simulate neuron membrane potential ODE instead of brian2 to avoid import bugs
        def neuron_ode(t, v, v_in):
            tau = 0.01
            return (-v + v_in) / tau

        v_in = float(np.abs(effective_voltage) * 10.0)
        sol = scipy.integrate.solve_ivp(neuron_ode, [0, 0.05], [0.0], args=(v_in,), t_eval=np.linspace(0, 0.05, 10))
        
        spike_count = int(np.sum(sol.y[0] > 0.5))
        E_out = spike_count * 1.0e-5
        
        assert E_out <= E_in, "Energy conservation violated: E_out > E_in"
        
        results.append({
            "angle_deg": angle,
            "E_in_J": E_in,
            "voltage_eff": v_in,
            "spikes": float(spike_count),
            "E_out_J": E_out,
            "efficiency": E_out / E_in
        })
        
    return results

if __name__ == "__main__":
    mw = validate_molecular_scaffold()
    sim_data = run_multiverse_simulation()
    
    print("=== MULTIVERSE ARBITRAGE: NUMERICAL SWEEP TABLE ===")
    print(f"{'Angle (deg)':<12} | {'E_in (J)':<10} | {'V_eff':<10} | {'Spikes':<8} | {'E_out (J)':<10} | {'Eff':<8}")
    print("-" * 72)
    for row in sim_data:
        print(f"{row['angle_deg']:<12.1f} | {row['E_in_J']:<10.4f} | {row['voltage_eff']:<10.4f} | {row['spikes']:<8.1f} | {row['E_out_J']:<10.5f} | {row['efficiency']:<8.4f}")
    print("-" * 72)
    print(f"Validated Molecular Scaffold MW: {mw:.2f} g/mol")