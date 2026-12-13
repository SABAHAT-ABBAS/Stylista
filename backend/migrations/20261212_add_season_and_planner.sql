-- Idempotent SQL Server migration: clothing season + outfit planner tables.
-- Safe to run more than once. Does not drop or recreate user data.

IF COL_LENGTH('dbo.ClothingItems', 'Season') IS NULL
BEGIN
    ALTER TABLE dbo.ClothingItems
        ADD Season nvarchar(20) NOT NULL
            CONSTRAINT DF_ClothingItems_Season DEFAULT N'all_seasons';
END
GO

UPDATE dbo.ClothingItems
SET Season = N'all_seasons'
WHERE Season IS NULL OR LTRIM(RTRIM(Season)) = N'';
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.check_constraints
    WHERE name = N'CK_ClothingItems_Season' AND parent_object_id = OBJECT_ID(N'dbo.ClothingItems')
)
BEGIN
    ALTER TABLE dbo.ClothingItems WITH CHECK
        ADD CONSTRAINT CK_ClothingItems_Season
        CHECK (Season IN (N'summer', N'winter', N'all_seasons'));
END
GO

IF NOT EXISTS (
    SELECT 1 FROM sys.indexes
    WHERE name = N'IX_ClothingItems_User_Season' AND object_id = OBJECT_ID(N'dbo.ClothingItems')
)
BEGIN
    CREATE INDEX IX_ClothingItems_User_Season
        ON dbo.ClothingItems (UserId, Season);
END
GO

IF OBJECT_ID(N'dbo.OutfitDateAssignments', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.OutfitDateAssignments (
        AssignmentId int IDENTITY(1,1) NOT NULL PRIMARY KEY,
        UserId int NOT NULL,
        OutfitId int NOT NULL,
        AssignedDate date NOT NULL,
        CreatedAt datetime NULL CONSTRAINT DF_OutfitDateAssignments_CreatedAt DEFAULT GETDATE(),
        UpdatedAt datetime NULL CONSTRAINT DF_OutfitDateAssignments_UpdatedAt DEFAULT GETDATE(),
        CONSTRAINT UQ_OutfitDateAssignments_User_Date UNIQUE (UserId, AssignedDate),
        CONSTRAINT FK_OutfitDateAssignments_Outfit
            FOREIGN KEY (OutfitId) REFERENCES dbo.Outfits (OutfitId)
    );
    CREATE INDEX IX_OutfitDateAssignments_User ON dbo.OutfitDateAssignments (UserId);
    CREATE INDEX IX_OutfitDateAssignments_Outfit ON dbo.OutfitDateAssignments (OutfitId);
END
GO

IF OBJECT_ID(N'dbo.OutfitWeekdayPreferences', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.OutfitWeekdayPreferences (
        PreferenceId int IDENTITY(1,1) NOT NULL PRIMARY KEY,
        UserId int NOT NULL,
        Weekday int NOT NULL,
        OutfitId int NOT NULL,
        CreatedAt datetime NULL CONSTRAINT DF_OutfitWeekdayPreferences_CreatedAt DEFAULT GETDATE(),
        UpdatedAt datetime NULL CONSTRAINT DF_OutfitWeekdayPreferences_UpdatedAt DEFAULT GETDATE(),
        CONSTRAINT UQ_OutfitWeekdayPreferences_User_Day UNIQUE (UserId, Weekday),
        CONSTRAINT CK_OutfitWeekdayPreferences_Weekday CHECK (Weekday BETWEEN 1 AND 7),
        CONSTRAINT FK_OutfitWeekdayPreferences_Outfit
            FOREIGN KEY (OutfitId) REFERENCES dbo.Outfits (OutfitId)
    );
    CREATE INDEX IX_OutfitWeekdayPreferences_User ON dbo.OutfitWeekdayPreferences (UserId);
END
GO

IF OBJECT_ID(N'dbo.OutfitSituations', N'U') IS NULL
BEGIN
    CREATE TABLE dbo.OutfitSituations (
        SituationId int IDENTITY(1,1) NOT NULL PRIMARY KEY,
        UserId int NOT NULL,
        OutfitId int NOT NULL,
        SituationName nvarchar(80) NOT NULL,
        CreatedAt datetime NULL CONSTRAINT DF_OutfitSituations_CreatedAt DEFAULT GETDATE(),
        CONSTRAINT UQ_OutfitSituations_User_Outfit_Name UNIQUE (UserId, OutfitId, SituationName),
        CONSTRAINT FK_OutfitSituations_Outfit
            FOREIGN KEY (OutfitId) REFERENCES dbo.Outfits (OutfitId)
    );
    CREATE INDEX IX_OutfitSituations_User ON dbo.OutfitSituations (UserId);
    CREATE INDEX IX_OutfitSituations_Outfit ON dbo.OutfitSituations (OutfitId);
END
GO
