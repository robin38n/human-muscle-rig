"""Soft tissue as volumes in equilibrium (ADR 63): the regional muscle mechanics worked out before a release.

`cage` lays tetrahedra round a surface, `law` is the material, `cells` the volume elements that carry it, `touch` what
keeps surfaces apart, `fronts` the solver of their equations, and `equilibrium` follows a movement with all of them.
NumPy is the reference of each step, and `kernels.c` does the same where the machine has a compiler (native.py).
"""
