IF OBJECT_ID('dbo.ItemPreferenceFeedback', 'U') IS NULL
BEGIN
    CREATE TABLE dbo.ItemPreferenceFeedback (
        FeedbackId int IDENTITY(1,1) NOT NULL PRIMARY KEY,
        UserId int NOT NULL,
        ItemId int NOT NULL,
        Occasion nvarchar(50) NULL,
        Disliked bit NOT NULL CONSTRAINT DF_ItemPreferenceFeedback_Disliked DEFAULT (1),
        CreatedAt datetime NULL CONSTRAINT DF_ItemPreferenceFeedback_CreatedAt DEFAULT (getdate()),
        CONSTRAINT UQ_ItemPreferenceFeedback_User_Item_Occasion
            UNIQUE (UserId, ItemId, Occasion)
    );
    CREATE INDEX IX_ItemPreferenceFeedback_UserId
        ON dbo.ItemPreferenceFeedback (UserId);
END;
