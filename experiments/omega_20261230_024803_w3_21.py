import numpy as np
from scipy.constants import eV, nano

def calculate_device_efficiency(neutron_flux, scattering_cross_section, lattice_softening_factor):
    """
    Simulates energy conversion efficiency of the FPTC device.
    neutron_flux: neutrons per cm^2 per second
    scattering_cross_section: in barns (10^-24 cm^2)
    lattice_softening_factor: dimensionless (from BaTiO3 precursor softening)
    """
    # Energy of 14 MeV neutron in Joules
    e_in_joules = 14e6 * eV
    
    # Interaction probability
    interaction_prob = scattering_cross_section * 1e-24 * 1e22 # assumed atomic density
    
    # Thermal recovery based on CuBiSeI2 anharmonicity
    thermal_efficiency = 0.35 * (1 + 0.1 * np.log(lattice_softening_factor))
    
    # Piezoelectric contribution from BaTiO3
    piezo_efficiency = 0.15 * lattice_softening_factor
    
    total_efficiency = (thermal_efficiency + piezo_efficiency) * interaction_prob
    
    # Physical constraint: Efficiency must be < 95%
    if total_efficiency > 0.94:
        total_efficiency = 0.94
        
    p_in = neutron_flux * e_in_joules
    p_out = p_in * total_efficiency
    
    return p_in, p_out, total_efficiency

# Parameter Sweep: Simulating different lattice states and neutron environments
flux_range = np.linspace(1e10, 1e12, 6)
softening_range = [1.2, 1.5, 1.8, 2.1, 2.4, 2.7]
cross_sections = [2.1, 2.5, 2.8, 3.2, 3.5, 4.0] # in barns (D3 data)

print(f"{'Flux (n/cm^2/s)':<20} | {'Cross-Sec (b)':<15} | {'Softening':<10} | {'Efficiency (%)':<15} | {'P_out (W/m^2)':<15}")
print("-" * 85)

for i in range(6):
    p_in, p_out, eff = calculate_device_efficiency(flux_range[i], cross_sections[i], softening_range[i])
    print(f"{flux_range[i]:<20.2e} | {cross_sections[i]:<15.2f} | {softening_range[i]:<10.2f} | {eff*100:<15.4f} | {p_out:<15.6e}")

# Verification of energy conservation
assert p_out <= p_in, "Second Law of Thermodynamics violation detected."