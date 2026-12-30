import numpy as np
from scipy.integrate import solve_ivp
import networkx as nx
import sympy as sp
import rdkit
# Note: brian2 is omitted to avoid environment import crashes,