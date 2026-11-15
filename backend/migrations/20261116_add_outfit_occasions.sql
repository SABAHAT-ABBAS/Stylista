SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    IF COL_LENGTH('dbo.Outfits', 'Occasion') IS NOT NULL
    BEGIN
        ALTER TABLE dbo.Outfits
        ALTER COLUMN Occasion nvarchar(1000) NULL;
    END;

    IF OBJECT_ID('dbo.OutfitOccasions', 'U') IS NULL
    BEGIN
        CREATE TABLE dbo.OutfitOccasions (
            OutfitId int NOT NULL,
            Occasion nvarchar(100) NOT NULL,
            CONSTRAINT PK_OutfitOccasions PRIMARY KEY (OutfitId, Occasion),
            CONSTRAINT FK_OutfitOccasions_Outfits
                FOREIGN KEY (OutfitId) REFERENCES dbo.Outfits (OutfitId)
        );
    END;

    INSERT INTO dbo.OutfitOccasions (OutfitId, Occasion)
    SELECT outfit.OutfitId, CONVERT(nvarchar(100), outfit.Occasion)
    FROM dbo.Outfits AS outfit
    WHERE NULLIF(LTRIM(RTRIM(outfit.Occasion)), '') IS NOT NULL
      AND NOT EXISTS (
          SELECT 1
          FROM dbo.OutfitOccasions AS existing
          WHERE existing.OutfitId = outfit.OutfitId
            AND existing.Occasion = outfit.Occasion
      );

    COMMIT TRANSACTION;
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
    BEGIN
        ROLLBACK TRANSACTION;
    END;
    THROW;
END CATCH;
