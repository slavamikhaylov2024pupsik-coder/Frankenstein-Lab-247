import numpy as np
from scipy.integrate import odeint

def simulate_system():
    # Physical Constants
    BOND_ENERGY_PFAS = 485000  # J/mol (C-F bond)
    AVOGADRO = 6.022e23
    ENTROPY_LOSS_FACTOR = 0.15 # 15% energy lost to heat
    MAX_EFFICIENCY = 0.94      # Must be < 95%
    
    # Parameters for the Sweep
    pollutant_concentrations = np.linspace(1e-6, 1e-3, 10) # mol/L
    antenna_aperture_eff = 0.82 # From D3 (Analytical Modeling)
    
    results = []

    for conc in pollutant_concentrations:
        # Calculate potential energy from degradation
        total_energy_raw = conc * BOND_ENERGY_PFAS
        
        # Energy harvested after antenna and entropy losses
        # E_out = E_in * eff_thermal * eff_antenna
        harvested_energy = total_energy_raw * (1 - ENTROPY_LOSS_FACTOR) * antenna_aperture_eff
        
        # Check Energy Conservation
        if harvested_energy > total_energy_raw * MAX_EFFICIENCY:
            harvested_energy = total_energy_raw * MAX_EFFICIENCY
            
        # Simulate Spiking frequency (v ~ Energy)
        # Using a simplified model where spike frequency is proportional to available power
        spike_frequency = harvested_energy / 1.6e-19 * 1e-21 # Simplified scaling to GHz
        
        results.append({
            "Conc_mol_L": conc,
            "E_raw_J": total_energy_raw,
            "E_harvested_J": harvested_energy,
            "Efficiency": harvested_energy / total_energy_raw,
            "Spike_Freq_GHz": spike_frequency,
            "System_State": "Stable_Cycle" if spike_frequency > 0 else "Stall"
        })

    # Print Table
    header = f"{'Conc (mol/L)':<15} | {'E_raw (J)':<12} | {'E_harv (J)':<12} | {'Eff':<8} | {'Spike (GHz)':<12}"
    print(header)
    print("-" * len(header))
    for r in results:
        line = f"{r['Conc_mol_L']:<15.2e} | {r['E_raw_J']:<12.2f} | {r['E_harvested_J']:<12.2f} | {r['Efficiency']:<8.2%} | {r['Spike_Freq_GHz']:<12.4f}"
        print(line)

    # Simplified ODE for the fluid/rigid transition
    # dV/dt = Energy_in - k * Viscosity
    def transition_dynamics(y, t, energy):
        viscosity, rigidity = y
        d_visc = -0.5 * energy * viscosity + 0.1 * rigidity
        d_rigid = 0.5 * energy * (1 - rigidity) - 0.1 * viscosity
        return [d_visc, d_rigid]

    t_span = np.linspace(0, 10, 100)
    y0 = [1.0, 0.0] # Initially fluid
    sol = odeint(transition_dynamics, y0, t_span, args=(results[-1]['E_harvested_J']/100,))
    
    print("\n[DYNAMICS CHECK] Rigid/Fluid Phase Convergence:")
    print(f"Final Fluidity: {sol[-1, 0]:.4f}, Final Rigidity: {sol[-1, 1]:.4f}")

if __name__ == "__main__":
    simulate_system()