"""ORM models package.

Importing this module registers every table on ``Base.metadata`` so Alembic
autogenerate and ``alembic check`` see the complete schema.
"""

from app.models.chunk import Chunk
from app.models.chunk_embedding import ChunkEmbedding
from app.models.collection import Collection
from app.models.collection_document import CollectionDocument
from app.models.conversation import Conversation
from app.models.document import Document
from app.models.ingestion_job import IngestionJob
from app.models.llm_daily_usage import LlmDailyUsage
from app.models.message import Message
from app.models.refresh_token import RefreshToken
from app.models.user import User

__all__ = [
    "Chunk",
    "ChunkEmbedding",
    "Collection",
    "CollectionDocument",
    "Conversation",
    "Document",
    "IngestionJob",
    "LlmDailyUsage",
    "Message",
    "RefreshToken",
    "User",
]
