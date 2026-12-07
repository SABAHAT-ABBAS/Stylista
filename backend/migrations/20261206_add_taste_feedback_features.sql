IF OBJECT_ID('dbo.OutfitFeedback', 'U') IS NOT NULL
BEGIN
    IF COL_LENGTH('dbo.OutfitFeedback', 'Template') IS NULL
        ALTER TABLE dbo.OutfitFeedback ADD Template nvarchar(100) NULL;

    IF COL_LENGTH('dbo.OutfitFeedback', 'Style') IS NULL
        ALTER TABLE dbo.OutfitFeedback ADD Style nvarchar(20) NULL;
END;
