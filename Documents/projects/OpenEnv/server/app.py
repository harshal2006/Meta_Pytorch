"""
FastAPI Application for the AI Code Review Environment.

This wraps the CodeReviewEnvironment in a FastAPI app,
providing HTTP API endpoints for the OpenEnv protocol.
"""

from openenv.core.env_server.http_server import create_app
from openenv.core.env_server.types import Action, Observation
from fastapi import Request
from fastapi.responses import JSONResponse

from server.code_review_env import CodeReviewEnvironment, CodeReviewObservation
from server.config import config
from server.logger import logger
from server.middleware import rate_limit_middleware, prune_buckets
import asyncio
import uvicorn

# Create the FastAPI application
app = create_app(
    env=CodeReviewEnvironment,
    action_cls=Action,
    observation_cls=CodeReviewObservation,
    env_name="code_review_env",
)

# Set OpenAPI metadata
app.title = "AI Code Review Environment"
app.description = "A production-ready OpenEnv RL environment for AI-driven code review, identifying bugs and proposing fixes."
app.version = "1.0.0"

@app.on_event("startup")
async def startup_event():
    """Start background maintenance tasks."""
    logger.info("Starting background maintenance task: prune_buckets")
    asyncio.create_task(cleanup_loop())

async def cleanup_loop():
    """Periodically prune inactive rate-limit buckets to prevent memory leaks."""
    while True:
        await asyncio.sleep(600)  # Run every 10 minutes
        try:
            prune_buckets(ttl_seconds=3600)  # 1 hour TTL
        except Exception as e:
            logger.error(f"Error in cleanup_loop: {e}")


@app.middleware("http")
async def verify_api_key(request: Request, call_next):
    # Allow public access to health check (for Docker/K8s) and OpenAPI docs
    if request.url.path in ["/health", "/docs", "/openapi.json"]:
        return await call_next(request)

    # Only enforce if required AND an API key is actually set.
    # This prevents lock-outs if the user forgets to set a key.
    if config.api_key_required and config.api_key:
        # Check both X-API-Key header and standard Bearer token
        api_key = request.headers.get("X-API-Key")
        auth_header = request.headers.get("Authorization")
        
        if auth_header and auth_header.startswith("Bearer "):
            api_key = auth_header.split(" ")[1]

        if not api_key or api_key != config.api_key:
            logger.warning(f"Unauthorized access attempt to {request.url.path}")
            return JSONResponse(
                status_code=401,
                content={"detail": "Invalid or missing API Key"}
            )
            
    return await call_next(request)

# Register the rate limiting middleware
app.middleware("http")(rate_limit_middleware)

def main():
    """Entry point for the Meta deployment platform."""
    logger.info(f"Starting server on port {config.port}")
    uvicorn.run(
        "server.app:app",
        host="0.0.0.0",
        port=config.port,
        log_level=config.log_level.lower(),
        limit_concurrency=50
    )

if __name__ == "__main__":
    main()
