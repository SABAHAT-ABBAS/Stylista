from sqlalchemy import Boolean, Column, DateTime, Integer, String
from sqlalchemy.sql import func

from database import Base


class ClothingCategory(Base):
    __tablename__ = "ClothingCategories"
    __table_args__ = {"schema": "dbo"}

    CategoryId = Column(Integer, primary_key=True, autoincrement=True)
    CategoryName = Column(String(50), nullable=False, unique=True)


class ClothingItem(Base):
    __tablename__ = "ClothingItems"
    __table_args__ = {"schema": "dbo"}

    ItemId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    CategoryId = Column(Integer, nullable=False)
    ItemName = Column(String(100), nullable=True)
    Color = Column(String(50), nullable=True)
    Style = Column(String(50), nullable=True)
    ImagePath = Column(String(500), nullable=True)
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
    IsFavorite = Column(Boolean, nullable=False, default=False, server_default="0")
    Season = Column(String(20), nullable=False, default="all_seasons", server_default="all_seasons")
    IsInLaundry = Column(Boolean, nullable=False, default=False, server_default="0")
    # Fine-grained class from the V4 garment classifier (e.g. "women_kurta").
    ModelLabel = Column(String(50), nullable=True)