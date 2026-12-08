-- Per-user reinforcement-learning taste model (created automatically by init_db.py).
IF OBJECT_ID('dbo.UserTasteModel', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.UserTasteModel (
        UserId int NOT NULL PRIMARY KEY,
        State nvarchar(max) NOT NULL,
        Updates int NOT NULL CONSTRAINT DF_UserTasteModel_Updates DEFAULT (0),
        UpdatedAt datetime NULL CONSTRAINT DF_UserTasteModel_UpdatedAt DEFAULT (getdate())
    );
END;

IF OBJECT_ID('dbo.TasteEvents', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.TasteEvents (
        EventId int IDENTITY(1,1) NOT NULL PRIMARY KEY,
        UserId int NOT NULL,
        ItemKey nvarchar(400) NOT NULL,
        Action nvarchar(30) NOT NULL,
        Reward float NOT NULL,
        Occasion nvarchar(50) NULL,
        Style nvarchar(20) NULL,
        CreatedAt datetime NULL CONSTRAINT DF_TasteEvents_CreatedAt DEFAULT (getdate())
    );
    CREATE INDEX IX_TasteEvents_UserId ON dbo.TasteEvents (UserId);
END;
