"""Pure computational core of Λ-Lab (no GUI imports).

Conventions (Paper §II, SI S1–S2): e^{jωt}; a line of electrical length βl multiplies
Γ by e^{-2jβl}; losses in nepers internally (IL dB = 8.686 ℓ); power waves with real
reference resistances.
"""

from . import geometry, metrics, rulers, matrix, elements, rules, cells  # noqa: F401
