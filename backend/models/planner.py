from sqlalchemy import (
    Column,
    Date,
    DateTime,
    ForeignKey,
    Integer,
    String,
    UniqueConstraint,
)
from sqlalchemy.sql import func

from database import Base


class OutfitDateAssignment(Base):
    """One saved outfit assigned to a specific calendar date for one user."""

    __tablename__ = "OutfitDateAssignments"
    __table_args__ = (
        UniqueConstraint(
            "UserId", "AssignedDate", name="UQ_OutfitDateAssignments_User_Date"
        ),
        {"schema": "dbo"},
    )

    AssignmentId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    OutfitId = Column(
        Integer,
        ForeignKey("dbo.Outfits.OutfitId"),
        nullable=False,
        index=True,
    )
    AssignedDate = Column(Date, nullable=False)
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
    UpdatedAt = Column(DateTime, nullable=True, server_default=func.getdate())


class OutfitWeekdayPreference(Base):
    """Reusable Monday–Sunday outfit preference, not tied to one date."""

    __tablename__ = "OutfitWeekdayPreferences"
    __table_args__ = (
        UniqueConstraint(
            "UserId", "Weekday", name="UQ_OutfitWeekdayPreferences_User_Day"
        ),
        {"schema": "dbo"},
    )

    PreferenceId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    Weekday = Column(Integer, nullable=False)  # ISO: 1=Monday ... 7=Sunday
    OutfitId = Column(
        Integer,
        ForeignKey("dbo.Outfits.OutfitId"),
        nullable=False,
        index=True,
    )
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
    UpdatedAt = Column(DateTime, nullable=True, server_default=func.getdate())


class OutfitSituation(Base):
    """Reusable situation/occasion association for a saved outfit."""

    __tablename__ = "OutfitSituations"
    __table_args__ = (
        UniqueConstraint(
            "UserId",
            "OutfitId",
            "SituationName",
            name="UQ_OutfitSituations_User_Outfit_Name",
        ),
        {"schema": "dbo"},
    )

    SituationId = Column(Integer, primary_key=True, autoincrement=True)
    UserId = Column(Integer, nullable=False, index=True)
    OutfitId = Column(
        Integer,
        ForeignKey("dbo.Outfits.OutfitId"),
        nullable=False,
        index=True,
    )
    SituationName = Column(String(80), nullable=False)
    CreatedAt = Column(DateTime, nullable=True, server_default=func.getdate())
