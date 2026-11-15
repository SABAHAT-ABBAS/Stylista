SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    IF COL_LENGTH('dbo.Outfits', 'Description') IS NULL
    BEGIN
        ALTER TABLE dbo.Outfits
        ADD Description nvarchar(500) NULL;
    END;

    IF COL_LENGTH('dbo.Outfits', 'IsFavorite') IS NULL
    BEGIN
        ALTER TABLE dbo.Outfits
        ADD IsFavorite bit NOT NULL
            CONSTRAINT DF_Outfits_IsFavorite DEFAULT (0) WITH VALUES;
    END;

    COMMIT TRANSACTION;
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
    BEGIN
        ROLLBACK TRANSACTION;
    END;
    THROW;
END CATCH;
