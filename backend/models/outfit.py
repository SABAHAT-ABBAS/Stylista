from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    String,
    Table,
)
from sqlalchemy.sql import func

from database import Base


outfit_items = Table(
    "OutfitItems",
    Base.metadata,
    Column(
        "OutfitId",
        Integer,
        ForeignKey("dbo.Outfits.OutfitId"),
        primary_key=True,
    ),
    Column(
        "ItemId",
        Integer,
        ForeignKey("dbo.ClothingItems.ItemId"),
        primary_key=True,
    ),
    schema="dbo",
)

outfit_occasions = Table(
    "OutfitOccasions",
    Base.metadata,
    Column(
        "OutfitId",
        Integer,
        ForeignKey("dbo.Outfits.OutfitId"),
        primary_key=True,
    ),
    Column("Occasion", String(100), primary_key=True),
    schema="dbo",
)


class Outfit(Base):
    __tablename__ = "Outfits"
    __table_args__ = {"schema": "dbo"}

    OutfitId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    OutfitName = Column(String(100), nullable=True)
    Occasion = Column(String(1000), nullable=True)
    Description = Column(String(500), nullable=True)
    IsFavorite = Column(Boolean, nullable=False, default=False, server_default="0")
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
