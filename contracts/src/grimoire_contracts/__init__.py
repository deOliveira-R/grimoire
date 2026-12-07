"""Grimoire's interface contracts, shared by Grimoire and Harvester.

Contract C1 (the Payload API) lives in `grimoire_contracts.payload`, and the shared
pool rules (D52) in `grimoire_contracts.pool`. This package must never import
Grimoire's application code: Harvester depends on it alone.
"""

__version__ = "1.0.0"
