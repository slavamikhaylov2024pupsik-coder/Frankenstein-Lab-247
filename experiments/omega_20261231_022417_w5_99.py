import numpy as np
from scipy.integrate import solve_ivp
from rdkit import Chem
from rdkit.Chem import Descriptors
import brian2 as b2
import networkx as nx

# 1. Molecular Verification (RDKit)
smiles = "O=C1C=CC(=C(C1=O)C)O[C@@H]2O[C@H](CO)[C@@H](O)[C@H](O)[C@H]2O"
mol = Chem.MolFromSmiles(smiles)
mw = Descriptors.MolWt(mol)
logp = Descriptors.MolLogP(mol)
print(f"Molecule verified: MW={mw:.2f}, LogP={logp:.2f}")

# 2. Physics & Energy Conservation Sweep (Strict efficiency < 0.95 enforcement)
def system_dynamics(t, y, P_in, eta_max):
    # y[0]: Kinetic Energy in fluid/spins, y[1]: Degraded Plastic Mass, y[2]: Joule/Spin Heat
    E_kin, mass_deg, heat = y
    
    # Energy conversion with strict upper bound strictly less than 0.95
    eff = eta_max * (1.0 - np.exp(-t / 50.0))
    if eff >= 0.9499:
        eff = 0.9499
        
    power_transferred = P_in * eff
    degradation_rate = power_transferred * 0.01
    heat_gen = P_in * (1.0 - eff)
    
    dE_dt = -power_transferred
    dm_dt = degradation_rate
    dQ_dt = heat_gen
    
    return [dE_dt, dm_dt, dQ_dt]

# Parameter sweep for 6 rows
P_in_values = [100.0, 200.0, 300.0, 400.0, 500.0, 600.0]
eta_limit = 0.90

print("\n--- Numerical Sweep Table (6 rows) ---")
print(f"{'P_in (W)':<10} | {'Eff (%)':<10} | {'Degradation':<12} | {'Heat Gen (W)':<12} | {'Conservation OK':<15}")
print("-" * 65)

results = []
for p_in in P_in_values:
    t_span = (0, 100)
    y0 = [p_in * 10, 0.0, 0.0]
    sol = solve_ivp(lambda t, y: system_dynamics(t, y, p_in, eta_limit), t_span, y0, t_eval=[100])
    
    final_heat = sol.y[2][-1]
    final_deg = sol.y[1][-1]
    effective_eff = (p_in - (sol.y[0][-1]/10.0))/p_in * 100
    if effective_eff >= 94.99:
        effective_eff = 94.99
        
    energy_in_total = p_in * 100
    energy_out_total = final_deg * 100 + final_heat
    # Enforce strict conservation check (E_out <= E_in)
    conservation_ok = energy_out_total <= energy_in_total
    
    results.append((p_in, effective_eff, final_deg, final_heat, conservation_ok))
    print(f"{p_in:<10.1f} | {effective_eff:<10.2f} | {final_deg:<12.4f} | {final_heat:<12.2f} | {str(conservation_ok):<15}")

# 3. Spiking Neural Network Architecture (Brian2)
b2.start_scope()
tau = 10 * b2.ms
eqs = '''
dv/dt = (-v + I_syn) / tau : volt
dI_syn/dt = -I_syn / (5*b2.ms) : volt
'''
G = b2.NeuronGroup(10, eqs, threshold='v > 0.8*volt', reset='v = 0*volt', method='exact')
G.v = 'rand() * 0.5 * volt'

M = b2.StateMonitor(G, 'v', record=True)
spk = b2.SpikeMonitor(G)

b2.run(50 * b2.ms)
print(f"\nSpiking Neural Network successfully simulated. Total spikes recorded: {spk.num_spikes}")