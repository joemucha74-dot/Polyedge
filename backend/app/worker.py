"""Dedicated process entrypoint for the persistent PolyEdge agent worker."""
import asyncio
import logging
from .agent_runtime import serve_forever

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

if __name__ == "__main__":
    asyncio.run(serve_forever())
