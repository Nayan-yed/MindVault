"""Aggregates all v1 routers under the /api/v1 prefix."""

from fastapi import APIRouter

from app.api.v1.routes import auth, collections, conversations, documents, health, search, users

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(users.router)
api_router.include_router(documents.router)
api_router.include_router(collections.router)
api_router.include_router(conversations.router)
api_router.include_router(search.router)
