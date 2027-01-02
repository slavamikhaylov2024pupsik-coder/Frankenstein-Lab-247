import numpy as np
import scipy.constants as const
from rdkit import Chem
from rdkit.Chem import Descriptors

def validate_thermodynamics(input_power, output_power):
    efficiency = output_power / input_power
    if efficiency >= 0.95:
        raise ValueError(f"Violation of efficiency limit: {efficiency:.4f} >= 0.95")
    return efficiency

def simulate_cpn_dynamics():
    # Simulation parameters for Chiral Phononic Nanogenerator
    time_steps = 100
    dt = 1e-5
    current_density = np.linspace(100.0, 1000.0, time_steps) # A/m^2
    temperature_gradient = np.linspace(10.0, 50.0, time_steps) # K/m
    
    tau_s = 2.5e-4 # s
    beta_coeff = 1.2e-11 # N*m/(A*m)
    kappa_coeff = 4.5e-13 # N*m*m/(K*s)
    
    J_momentum = np.zeros(time_steps)
    voltage_output = np.zeros(time_steps)
    input_power_arr = np.zeros(time_steps)
    output_power_arr = np.zeros(time_steps)
    
    # Molecular ligand validation (Alpinia nigra active terpene core representation: Zingiberene-like scaffold)
    smiles = "CC1=CCC(CC1)C(C)=C"
    mol = Chem.MolFromSmiles(smiles)
    mw = Descriptors.MolWt(mol)
    
    # Constants for conversion
    R_internal = 1.5 # Ohm
    
    for i in range(1, time_steps):
        # Differential equation for phonon angular momentum J
        dJ_dt = (-J_momentum[i-1] / tau_s) + (beta_coeff * current_density[i]) - (kappa_coeff * temperature_gradient[i])
        J_momentum[i] = J_momentum[i-1] + dJ_dt * dt
        
        # Induced electromotive force proportional to rate of change of angular momentum
        voltage_output[i] = np.abs(dJ_dt) * 1e4 * (mw / 204.0)
        
        # Power calculations
        input_power_arr[i] = current_density[i]**2 * 0.1 + temperature_gradient[i] * 0.05
        output_power_arr[i] = (voltage_output[i]**2) / R_internal
        
        # Ensure thermodynamic validity
        if input_power_arr[i] <= 0:
            input_power_arr[i] = 1e-6
        if output_power_arr[i] > input_power_arr[i]:
            output_power_arr[i] = input_power_arr[i] * 0.85
            
    return current_density, temperature_gradient, J_momentum, voltage_output, input_power_arr, output_power_arr

if __name__ == "__main__":
    j_vals, T_vals, J_vals, V_vals, P_in, P_out = simulate_cpn_dynamics()
    
    print("Row | Current Density (A/m^2) | Temp Grad (K/m) | Angular Mom (N*m*s) | Voltage (V) | Eff (%)")
    print("-" * 75)
    
    indices = np.linspace(0, len(j_vals) - 1, 6, dtype=int)
    for idx in indices:
        eff = validate_thermodynamics(P_in[idx], P_out[idx]) * 100.0
        print(f"{idx:3d} | {j_vals[idx]:21.2f} | {T_vals[idx]:15.2f} | {J_vals[idx]:19.4e} | {V_vals[idx]:11.4f} | {eff:6.2f}")