# Security & Secret Management

This backend holds two classes of sensitive material: **application secrets** and
**wallet custody keys**. Treat the wallet keys as live money.

## Secret inventory

| Variable | Protects | Impact if leaked |
|----------|----------|------------------|
| `SECRET_KEY` | JWT signing, password-reset tokens, OAuth state, Fernet key derivation | Attackers can mint tokens / forge sessions |
| `ENCRYPTION_KEY` | Fernet key for secrets stored at rest (derived from `SECRET_KEY` if unset) | Decrypts any ciphertext-at-rest |
| `WALLET_MASTER_MNEMONIC` / `WALLET_MASTER_SEED_HEX` | Every user's deposit address (BIP44 derivation) | **Full control of all deposit addresses** |
| `WALLET_EVM_HOT_WALLET_PRIVATE_KEY` | Signs EVM withdrawals; receives swept funds | **Full control of the EVM hot wallet** |
| `WALLET_TRON_HOT_WALLET_PRIVATE_KEY` | Signs TRON withdrawals; receives swept funds | **Full control of the TRON hot wallet** |
| `ETHERSCAN_API_KEY`, `TRON_API_KEY` | Deposit detection | Read-only abuse of your quota |
| `SMTP_*`, `OPENAI_API_KEY`, `ALCHEMY_API_KEY`, `MORALIS_API_KEY`, … | Third-party providers | Billing / quota abuse |

## Rules

1. **Only `.env` holds secrets.** It is git-ignored (`.env`, `.env.*`, `*.pem`,
   `*.key`, `.secrets/`, `.credentials/`). Commit `.env.example` only.
2. **Never log or print secrets.** `SecretStr` is used for every secret so it never
   appears in `repr`, logs, or error payloads. The wallet module never persists a
   private key — deposit keys are re-derived on demand.
3. **Nothing sensitive is written to disk.** `python -m scripts.gen_wallet_seed`
   prints to the terminal only.
4. **The master seed is immutable once funds exist.** Changing it derives a
   different set of deposit addresses and orphans every existing balance.

## Generating secrets

```bash
# Application secret
python -c "import secrets; print(secrets.token_urlsafe(48))"

# Wallet master seed + hot wallets (printed only)
python -m scripts.gen_wallet_seed --seed-hex --hot-wallets
# or:  make wallet-seed
```

Put the mnemonic in `WALLET_MASTER_MNEMONIC`, the two private keys in
`WALLET_EVM_HOT_WALLET_PRIVATE_KEY` / `WALLET_TRON_HOT_WALLET_PRIVATE_KEY`.

## Custody model & threat model

```
deposit address (per user, per chain)  --sweep-->  hot wallet  --withdrawal-->  user
        derived from master seed                    hot-wallet key
```

* **Deposits** land on per-user addresses derived from the master seed. The keys are
  re-derived in memory only when sweeping.
* **Sweeping** (`WALLET_AUTO_SWEEP=true`) consolidates balances into the hot wallet so
  user addresses stay empty.
* **Withdrawals** are signed by the hot wallet (or, if no hot wallet is configured, by
  the user's derived key). Every withdrawal is admin-reviewed before broadcast.
* Compromise of the **master seed** = all deposit addresses. Compromise of a
  **hot-wallet key** = the hot wallet balance. Keep the hot wallet balance low by
  sweeping frequently and moving funds to cold storage out of band.

### Recommended for production

* Store the master seed and hot-wallet keys in a **KMS / HSM / secrets manager**, not a
  plaintext `.env`; inject them at runtime.
* Run a **separate signing service** that holds the hot-wallet key and only exposes
  "sign this transaction", so the API process never sees a private key.
* Fund each hot wallet with **native gas** (ETH/BNB/POL/… and TRX) and alert on low
  balances; withdrawals/sweeps fail safe (funds stay locked) when gas is missing.
* Keep `WALLET_AUTO_APPROVE_WITHDRAWALS=false` in production so every payout is reviewed.

## Incident response

| Compromise | Immediate action |
|------------|------------------|
| Hot-wallet key | Rotate the key, move remaining funds to a new hot wallet, review withdrawal logs |
| Master seed | **All deposit addresses are compromised** — move funds off user addresses, rotate the seed, migrate users, notify |
| `SECRET_KEY` | Rotate it; this invalidates all sessions and password-reset tokens |
| Provider key | Revoke and reissue in the provider dashboard |

## Verification

* `python -m scripts.health_check` — DB, collections, event bus, forecasters.
* `python -m scripts.gen_wallet_seed --check "<mnemonic>"` — validate a mnemonic and
  print its index-0 addresses (compare against a known-good backup).
