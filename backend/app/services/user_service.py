"""User profile service."""

from sqlalchemy.ext.asyncio import AsyncSession

from app.models.user import User
from app.schemas.user import UserUpdateRequest


async def update_user_profile(
    session: AsyncSession,
    user: User,
    payload: UserUpdateRequest,
) -> User:
    if "display_name" in payload.model_fields_set:
        user.display_name = payload.display_name
    if "settings" in payload.model_fields_set and payload.settings is not None:
        user.settings = dict(payload.settings)
    if "llm_cloud_consent" in payload.model_fields_set and payload.llm_cloud_consent is not None:
        merged = dict(user.settings or {})
        merged["llm_cloud_consent"] = payload.llm_cloud_consent
        user.settings = merged

    await session.commit()
    await session.refresh(user)
    return user
