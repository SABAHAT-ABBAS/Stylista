from sqlalchemy import Boolean, Column, DateTime, Integer, String, UniqueConstraint
from sqlalchemy.sql import func

from database import Base


class OutfitFeedback(Base):
    """A user's like / dislike of one suggested combination of their items."""

    __tablename__ = "OutfitFeedback"
    __table_args__ = (
        UniqueConstraint("UserId", "ItemKey", name="UQ_OutfitFeedback_User_Items"),
        {"schema": "dbo"},
    )

    FeedbackId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    # Sorted, comma-separated ItemIds, e.g. "4,9,12".
    ItemKey = Column(String(400), nullable=False)
    Liked = Column(Boolean, nullable=False)
    Occasion = Column(String(50), nullable=True)
    Template = Column(String(100), nullable=True)
    Style = Column(String(20), nullable=True)
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())


class OccasionFeedback(Base):
    """'This outfit is (not) suitable for <occasion>' — learned per user and
    generalised to similar outfits (same template / style / garment types)."""

    __tablename__ = "OccasionFeedback"
    __table_args__ = (
        UniqueConstraint("UserId", "Occasion", "ItemKey", name="UQ_OccasionFeedback"),
        {"schema": "dbo"},
    )

    FeedbackId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    Occasion = Column(String(50), nullable=False)
    ItemKey = Column(String(400), nullable=False)
    Suitable = Column(Boolean, nullable=False)
    Template = Column(String(100), nullable=True)
    Style = Column(String(20), nullable=True)
    CategoryKey = Column(String(300), nullable=True)  # sorted resolved categories
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())


class ItemPreferenceFeedback(Base):
    """A user's item-level dislike, optionally scoped to one occasion."""

    __tablename__ = "ItemPreferenceFeedback"
    __table_args__ = (
        UniqueConstraint(
            "UserId", "ItemId", "Occasion", name="UQ_ItemPreferenceFeedback_User_Item_Occasion"
        ),
        {"schema": "dbo"},
    )

    FeedbackId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    ItemId = Column(Integer, nullable=False)
    Occasion = Column(String(50), nullable=True)
    Disliked = Column(Boolean, nullable=False, default=True)
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
