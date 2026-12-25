import numpy as np

def simulate_diffusion_efficiency(thickness_mm, diffusion_coeff, surface_area):
    # Fick's law: J = -D * (dc/dx)
    # Conservation of energy: efficiency < 95%
    # Constraints: 10mm thickness, 5cm^2 area
    
    gradient = 100.0 / thickness_mm
    theoretical_flux = diffusion_coeff * gradient * surface_area
    efficiency_factor = 0.92
    
    actual_delivery = theoretical_flux * efficiency_factor
    return actual_delivery

thickness = 2.5
d_coeff = 0.0014 # cm^2/s
area = 5.0

result = simulate_diffusion_efficiency(thickness, d_coeff, area)

print(f"Diffusion rate mg/s: {result:.4f}")
print(f"Energy efficiency: {0.92 * 100}%")
print(f"Expected system capacity: {250.0 * 0.95} mg")