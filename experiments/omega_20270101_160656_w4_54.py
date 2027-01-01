import numpy as np
from scipy.integrate import odeint
import networkx as nx

# 1. Physics Model: Energy Conservation (E_out <= E_in)
# Efficiency is kept at 0.85 (