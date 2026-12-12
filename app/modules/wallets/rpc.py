"""Small EVM JSON-RPC client used to broadcast custodial withdrawals.

Distinct from ``app.integrations.evm`` (which is bound to the Ethereum mainnet
settings for Module 3): this one targets any single RPC URL so each supported
network can send its own transactions.
"""

from __future__ import annotations

import httpx

from app.core.exceptions import ExternalServiceError


def _hex_to_int(value: str | int | None) -> int:
    if value is None:
        return 0
    if isinstance(value, int):
        return value
    return int(value, 16)


class EvmRpc:
    def __init__(self, url: str, *, timeout: float = 20.0) -> None:
        self.url = url
        self._client = httpx.AsyncClient(timeout=timeout)
        self._request_id = 0

    async def aclose(self) -> None:
        await self._client.aclose()

    async def __aenter__(self) -> EvmRpc:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def call(self, method: str, params: list | None = None) -> object:
        self._request_id += 1
        payload = {"jsonrpc": "2.0", "id": self._request_id, "method": method, "params": params or []}
        try:
            response = await self._client.post(self.url, json=payload)
            response.raise_for_status()
            body = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise ExternalServiceError(f"RPC {method} failed: {type(exc).__name__}") from exc
        if "error" in body:
            raise ExternalServiceError(f"RPC {method} error: {str(body['error'].get('message', body['error']))[:160]}")
        return body.get("result")

    async def chain_id(self) -> int:
        return _hex_to_int(await self.call("eth_chainId"))  # type: ignore[arg-type]

    async def nonce(self, address: str) -> int:
        return _hex_to_int(await self.call("eth_getTransactionCount", [address, "pending"]))  # type: ignore[arg-type]

    async def gas_price(self) -> int:
        return _hex_to_int(await self.call("eth_gasPrice"))  # type: ignore[arg-type]

    async def max_priority_fee(self) -> int:
        try:
            return _hex_to_int(await self.call("eth_maxPriorityFeePerGas"))  # type: ignore[arg-type]
        except ExternalServiceError:
            return max(1, await self.gas_price() // 10)

    async def base_fee(self) -> int:
        block = await self.call("eth_getBlockByNumber", ["latest", False])
        if isinstance(block, dict):
            return _hex_to_int(block.get("baseFeePerGas"))  # type: ignore[arg-type]
        return 0

    async def estimate_gas(self, tx: dict) -> int:
        return _hex_to_int(await self.call("eth_estimateGas", [tx]))  # type: ignore[arg-type]

    async def send_raw(self, raw_hex: str) -> str:
        result = await self.call("eth_sendRawTransaction", [raw_hex])
        if not isinstance(result, str) or not result.startswith("0x"):
            raise ExternalServiceError("RPC did not return a transaction hash")
        return result

    async def receipt(self, tx_hash: str) -> dict | None:
        result = await self.call("eth_getTransactionReceipt", [tx_hash])
        return result if isinstance(result, dict) else None


__all__ = ["EvmRpc"]
