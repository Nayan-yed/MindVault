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
        user.settings = payload.settings

    await session.commit()
    await session.refresh(user)
    return user
