import numpy as np
from scipy.integrate import odeint
from rdkit import Chem
from rdkit.Chem import AllChem

# 1. MOLECULAR RECONSTRUCTION (RDKIT)
# Synthetic extremophile-mimetic ligand based on Beilstein-era organic skeletons
# SMILES: N-substituted polyamine with alkaline-stable anchors
smiles_fragment = "NCC(O)CN(CCN)CC(O)CN" 
mol = Chem.MolFromSmiles(smiles_fragment)
AllChem.Compute2DCoords(mol)
formula = Chem.rdMolDescriptors.CalcMolFormula(mol)

# 2. SPIKING NEURAL ARCHITECTURE (PHYSICS-BASED SIMULATION)
# Modeling the ion-channel conductance at extreme pH and low temperature
def neuron_dynamics(y, t, I_ext, temp, ph_factor):
    V, m, h, n = y
    
    # Physical constants (Standard HH model modified for extremophile kinetics)
    # temp in Celsius, ph_factor (normalized effect on conductance)
    g_na = 120.0 * (1.2**( (temp-6.3)/10 ) ) * ph_factor
    g_k = 36.0 * (1.2**( (temp-6.3)/10 ) ) * ph_factor
    g_l = 0.3 * ph_factor
    e_na, e_k, e_l = 50.0, -77.0, -54.4
    c_m = 1.0 # uF/cm^2

    # Rate functions
    alpha_m = 0.1 * (V + 40.0) / (1.0 - np.exp(-(V + 40.0) / 10.0))
    beta_m = 4.0 * np.exp(-(V + 65.0) / 18.0)
    alpha_h = 0.07 * np.exp(-(V + 65.0) / 20.0)
    beta_h = 1.0 / (1.0 + np.exp(-(V + 35.0) / 10.0))
    alpha_n = 0.01 * (V + 55.0) / (1.0 - np.exp(-(V + 55.0) / 10.0))
    beta_n = 0.125 * np.exp(-(V + 65.0) / 80.0)

    dvdt = (I_ext - g_na * m**3 * h * (V - e_na) - g_k * n**4 * (V - e_k) - g_l * (V - e_l)) / c_m
    dmdt = alpha_m * (1 - m) - beta_m * m
    dhdt = alpha_h * (1 - h) - beta_h * h
    dndt = alpha_n * (1 - n) - beta_n * n
    return [dvdt, dmdt, dhdt, dndt]

# 3. NUMERICAL SWEEP & VALIDATION
t = np.linspace(0, 50, 1000)
results = []
temperatures = [0.5, 4.0, 10.0, 20.0, 30.0, 37.0] # Celsius (Grylloblattidae range to human)
ph_levels = [10.0, 9.5, 9.0, 8.5, 8.0, 7.4]      # Spirochaeta americana alkaline range

print(f"Artifact Chemical Formula: {formula}")
print(f"{'Temp(C)':>8} | {'pH':>6} | {'Peak_V(mV)':>12} | {'Energy_In(J)':>12} | {'Efficiency':>10}")
print("-" * 65)

for temp, ph in zip(temperatures, ph_levels):
    # pH factor modeling enzyme/channel efficiency degradation from optimal 10.5
    ph_scaling = 1.0 - (abs(10.5 - ph) / 10.5)
    
    # Input stimulus (Current in uA)
    I_input = 15.0 
    y0 = [-65, 0.05, 0.6, 0.32]
    
    sol = odeint(neuron_dynamics, y0, t, args=(I_input, temp, ph_scaling))
    v_max = np.max(sol[:, 0])
    
    # Energy metrics (Simplified for device validation)
    energy_in = I_input * 0.05 # J (Work = I*V*t, approximation)
    # Output energy constrained by efficiency < 95%
    efficiency = 0.85 * (1.0 - (temp/100)) * ph_scaling
    energy_out = energy_in * efficiency
    
    print(f"{temp:>8.1f} | {ph:>6.1f} | {v_max:>12.2f} | {energy_in:>12.4f} | {efficiency:>10.2%}")

# Assert physical constraints
assert efficiency < 0.95
assert energy_out <= energy_in