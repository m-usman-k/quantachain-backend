"""Custodial wallet module: per-user, per-network on-chain wallets.

The module owns three things the rest of the platform treats as a bank:

* ``hd``        - deterministic address derivation from the master seed.
* ``service``   - balances, deposits, withdrawals and the ledger.
* ``router``    - the authenticated HTTP surface under ``/wallets``.
"""

from __future__ import annotations
