import time
from typing import Dict, Tuple
from fastapi import Request
from fastapi.responses import JSONResponse
from server.config import config
from server.logger import logger

class TokenBucket:
    """A simple thread-safe-ish Token Bucket rate limiter for single-worker deployment."""
    def __init__(self, capacity: int, refill_rate_per_sec: float):
        self.capacity = capacity
        self.refill_rate = refill_rate_per_sec
        self.tokens = float(capacity)
        self.last_update = time.monotonic()
        self.last_access = time.monotonic()

    def consume(self, amount: int = 1) -> bool:
        self.last_access = time.monotonic()
        now = time.monotonic()
        time_passed = now - self.last_update
        self.tokens = min(self.capacity, self.tokens + time_passed * self.refill_rate)
        self.last_update = now
        
        if self.tokens >= amount:
            self.tokens -= amount
            return True
        return False

# In-memory dictionary linking API Keys (or IP addresses) to their personal TokenBucket
buckets: Dict[str, TokenBucket] = {}

async def rate_limit_middleware(request: Request, call_next):
    """
    Middleware to rate limit requests based on API Key or IP address.
    Excluded routes: /health, /docs, /openapi.json
    """
    if request.url.path in ["/health", "/docs", "/openapi.json"]:
        return await call_next(request)

    # Determine identity: Use API Key if present, otherwise fallback to IP
    identity = request.headers.get("X-API-Key")
    
    if not identity:
        auth_header = request.headers.get("Authorization")
        if auth_header and auth_header.startswith("Bearer "):
            identity = auth_header.split(" ")[1]
            
    if not identity:
        # Fallback to IP address if no API key is provided
        identity = request.client.host if request.client else "unknown_ip"

    limit_per_min = config.rate_limit_per_minute
    if limit_per_min <= 0:
        # Rate limiting disabled
        return await call_next(request)

    # Lazily create a bucket for this identity
    if identity not in buckets:
        buckets[identity] = TokenBucket(capacity=limit_per_min, refill_rate_per_sec=limit_per_min / 60.0)

    bucket = buckets[identity]
    
    if not bucket.consume():
        logger.warning(f"Rate limit exceeded for {identity}")
        return JSONResponse(
            status_code=429,
            content={"detail": f"Rate limit exceeded. Maximum {limit_per_min} requests per minute allowed."}
        )

    return await call_next(request)

def prune_buckets(ttl_seconds: int = 3600):
    """
    Remove rate-limit buckets that haven't been accessed for ttl_seconds.
    Prevents memory leaks in high-traffic environments.
    """
    now = time.monotonic()
    to_delete = [
        ident for ident, bucket in buckets.items()
        if now - bucket.last_access > ttl_seconds
    ]
    for ident in to_delete:
        del buckets[ident]
    
    if to_delete:
        logger.info(f"Pruned {len(to_delete)} inactive rate-limit buckets.")
