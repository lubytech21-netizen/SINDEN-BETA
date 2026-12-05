import os
from typing import Any
import httpx


class EthereumRPCError(RuntimeError):
    pass


class EthereumClient:
    def __init__(self, rpc_url=None, timeout=15.0):
        self.rpc_url = rpc_url or os.getenv("GETBLOCK_ETHEREUM_RPC_URL")
        if not self.rpc_url:
            raise EthereumRPCError("GetBlock URL is missing")
        self.client = httpx.AsyncClient(timeout=timeout)

    async def call(self, method: str, params=None) -> Any:
        payload = {
            "jsonrpc": "2.0",
            "id": 1,
            "method": method,
            "params": params or [],
        }
        try:
            response = await self.client.post(
                self.rpc_url, json=payload
            )
            response.raise_for_status()
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EthereumRPCError(
                f"RPC request failed: {type(exc).__name__}"
            ) from exc

        if "error" in data:
            raise EthereumRPCError(str(data["error"]))
        if "result" not in data:
            raise EthereumRPCError("Invalid JSON-RPC response")
        return data["result"]

    async def verify_network(self):
        chain_id = await self.call("eth_chainId")
        if int(chain_id, 16) != 1:
            raise EthereumRPCError("Not Ethereum Mainnet")

        block = await self.call("eth_blockNumber")
        return {
            "connected": True,
            "network": "ethereum-mainnet",
            "chain_id": 1,
            "block_number": int(block, 16),
        }

    async def get_balance(self, address: str):
        if (
            len(address) != 42
            or not address.startswith("0x")
            or any(c not in "0123456789abcdefABCDEF" for c in address[2:])
        ):
            raise ValueError("Invalid Ethereum address")

        balance = await self.call(
            "eth_getBalance", [address, "latest"]
        )
        wei = int(balance, 16)
        return {
            "address": address,
            "wei": str(wei),
            "eth": str(wei / 10**18),
        }

    async def close(self):
        await self.client.aclose()
