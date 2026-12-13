"""Supported networks and their assets for the custodial wallet.

A "network" is one blockchain (Ethereum, BNB Smart Chain, TRON, …). Each network
gives every user one deposit address that receives its native coin and every
listed token; the per-asset balances are tracked separately (see ``models``).

Adding a network is a data change here plus, for non-EVM chains, a scanner in
``service``/``jobs``. Only networks with a working scanner should be listed.
"""

from __future__ import annotations

from dataclasses import dataclass

from app.core.config import Settings


@dataclass(frozen=True)
class TokenDef:
    symbol: str
    contract: str | None  # lowercase contract address; ``None`` for the native coin
    decimals: int


@dataclass(frozen=True)
class ChainDef:
    key: str
    name: str
    kind: str  # "evm" | "tron" | "btc" | "solana"
    coin_type: int  # BIP44 coin type
    native_symbol: str
    native_decimals: int
    chain_id: int | None  # EVM chain id (for explorer/RPC); None for non-EVM
    explorer: str
    confirmations: int  # crediting threshold
    rpc_default: str
    tokens: tuple[TokenDef, ...]
    hot_wallet_min_native: float = 0.002  # warn when the hot wallet's native gas drops below this

    @property
    def assets(self) -> tuple[TokenDef, ...]:
        native = TokenDef(self.native_symbol, None, self.native_decimals)
        return (native, *self.tokens)

    def token(self, symbol: str) -> TokenDef | None:
        wanted = symbol.upper()
        for token in self.assets:
            if token.symbol.upper() == wanted:
                return token
        return None


CHAINS: dict[str, ChainDef] = {
    "bitcoin": ChainDef(
        key="bitcoin",
        name="Bitcoin",
        kind="btc",
        coin_type=0,
        native_symbol="BTC",
        native_decimals=8,
        chain_id=None,
        explorer="https://mempool.space",
        confirmations=3,
        rpc_default="https://mempool.space/api",
        hot_wallet_min_native=0.0005,
        tokens=(),
    ),
    "ethereum": ChainDef(
        key="ethereum",
        name="Ethereum",
        kind="evm",
        coin_type=60,
        native_symbol="ETH",
        native_decimals=18,
        chain_id=1,
        explorer="https://etherscan.io",
        confirmations=12,
        rpc_default="https://ethereum-rpc.publicnode.com",
        tokens=(
            TokenDef("USDT", "0xdac17f958d2ee523a2206206994597c13d831ec7", 6),
            TokenDef("USDC", "0xa0b86991c6218b36c1d19d4a2e9eb0ce3606eb48", 6),
        ),
    ),
    "bsc": ChainDef(
        key="bsc",
        name="BNB Smart Chain",
        kind="evm",
        coin_type=60,
        native_symbol="BNB",
        native_decimals=18,
        chain_id=56,
        explorer="https://bscscan.com",
        confirmations=15,
        rpc_default="https://bsc-rpc.publicnode.com",
        tokens=(
            TokenDef("USDT", "0x55d398326f99059ff775485246999027b3197955", 18),
            TokenDef("USDC", "0x8ac76a51cc950d9822d68b83fe1ad97b32cd580d", 18),
        ),
    ),
    "solana": ChainDef(
        key="solana",
        name="Solana",
        kind="solana",
        coin_type=501,
        native_symbol="SOL",
        native_decimals=9,
        chain_id=None,
        explorer="https://solscan.io",
        confirmations=32,
        rpc_default="https://api.mainnet-beta.solana.com",
        hot_wallet_min_native=0.05,
        tokens=(),
    ),
    "polygon": ChainDef(
        key="polygon",
        name="Polygon",
        kind="evm",
        coin_type=60,
        native_symbol="POL",
        native_decimals=18,
        chain_id=137,
        explorer="https://polygonscan.com",
        confirmations=128,
        rpc_default="https://polygon-bor-rpc.publicnode.com",
        hot_wallet_min_native=2.0,
        tokens=(
            TokenDef("USDT", "0xc2132d05d31c914a87c6611c10748aeb04b58e8f", 6),
            TokenDef("USDC", "0x3c499c542cef5e3811e1192ce70d8cc03d5c3359", 6),
        ),
    ),
    "arbitrum": ChainDef(
        key="arbitrum",
        name="Arbitrum One",
        kind="evm",
        coin_type=60,
        native_symbol="ETH",
        native_decimals=18,
        chain_id=42161,
        explorer="https://arbiscan.io",
        confirmations=64,
        rpc_default="https://arbitrum-one-rpc.publicnode.com",
        tokens=(
            TokenDef("USDT", "0xfd086bc7cd5c481dcc9c85ebe478a1c0b69fcbb9", 6),
            TokenDef("USDC", "0xaf88d065e77c8cc2239327c5edb3a432268e5831", 6),
        ),
    ),
    "optimism": ChainDef(
        key="optimism",
        name="Optimism",
        kind="evm",
        coin_type=60,
        native_symbol="ETH",
        native_decimals=18,
        chain_id=10,
        explorer="https://optimistic.etherscan.io",
        confirmations=64,
        rpc_default="https://optimism-rpc.publicnode.com",
        tokens=(
            TokenDef("USDT", "0x94b008aa00579c1307b0ef2c499ad98a8ce58e58", 6),
            TokenDef("USDC", "0x0b2c639c533813f4aa9d7837caf62653d097ff85", 6),
        ),
    ),
    "base": ChainDef(
        key="base",
        name="Base",
        kind="evm",
        coin_type=60,
        native_symbol="ETH",
        native_decimals=18,
        chain_id=8453,
        explorer="https://basescan.org",
        confirmations=64,
        rpc_default="https://base-rpc.publicnode.com",
        tokens=(TokenDef("USDC", "0x833589fcd6edb6e08f4c7c32d4f71b54bda02913", 6),),
    ),
    "tron": ChainDef(
        key="tron",
        name="TRON",
        kind="tron",
        coin_type=195,
        native_symbol="TRX",
        native_decimals=6,
        chain_id=None,
        explorer="https://tronscan.org",
        confirmations=19,
        rpc_default="https://api.trongrid.io",
        hot_wallet_min_native=30.0,
        tokens=(TokenDef("USDT", "TR7NHqjeKQxGTCi8q8ZY4pL8otSzgjLj6t", 6),),
    ),
}

# The networks a user can be offered by default (scanner + RPC configured).
DEFAULT_NETWORKS: tuple[str, ...] = tuple(CHAINS)


def get_chain(key: str) -> ChainDef | None:
    return CHAINS.get(key.strip().lower())


def enabled_chains(settings: Settings) -> list[ChainDef]:
    """Networks the wallet exposes. ``WALLET_NETWORKS`` (comma list) filters; empty = all."""
    raw = (settings.wallet_networks or "").strip()
    if not raw:
        return list(CHAINS.values())
    wanted = {key.strip().lower() for key in raw.split(",") if key.strip()}
    return [chain for key, chain in CHAINS.items() if key in wanted]


def require_chain(key: str) -> ChainDef:
    chain = get_chain(key)
    if chain is None:
        from app.core.exceptions import ValidationFailedError

        raise ValidationFailedError(f"Unsupported network '{key}'. Supported: {', '.join(CHAINS)}")
    return chain


def rpc_url(settings: Settings, chain: ChainDef) -> str:
    """Per-network RPC override (``WALLET_RPC_URL_<CHAIN>``) or the public default."""
    override = getattr(settings, f"wallet_rpc_url_{chain.key}", None)
    return (override or chain.rpc_default).strip()


def explorer_api_url(settings: Settings, chain: ChainDef) -> str:
    return settings.etherscan_api_url


def network_summary(chain: ChainDef) -> dict[str, object]:
    return {
        "key": chain.key,
        "name": chain.name,
        "kind": chain.kind,
        "native_symbol": chain.native_symbol,
        "confirmations": chain.confirmations,
        "explorer": chain.explorer,
        "assets": [
            {"symbol": token.symbol, "contract": token.contract, "decimals": token.decimals} for token in chain.assets
        ],
    }


__all__ = [
    "CHAINS",
    "DEFAULT_NETWORKS",
    "ChainDef",
    "TokenDef",
    "enabled_chains",
    "explorer_api_url",
    "get_chain",
    "network_summary",
    "require_chain",
    "rpc_url",
]
