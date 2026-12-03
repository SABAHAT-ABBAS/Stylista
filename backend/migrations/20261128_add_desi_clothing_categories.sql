SET XACT_ABORT ON;

BEGIN TRY
    BEGIN TRANSACTION;

    IF OBJECT_ID('dbo.ClothingCategories', 'U') IS NULL
    BEGIN
        THROW 50000, 'dbo.ClothingCategories does not exist.', 1;
    END;

    MERGE dbo.ClothingCategories AS target
    USING (VALUES
        ('Kurti'),
        ('Kameez'),
        ('Shalwar'),
        ('Dupatta'),
        ('Shalwar Kameez')
    ) AS source (CategoryName)
    ON target.CategoryName = source.CategoryName
    WHEN NOT MATCHED THEN
        INSERT (CategoryName) VALUES (source.CategoryName);

    COMMIT TRANSACTION;
END TRY
BEGIN CATCH
    IF @@TRANCOUNT > 0
    BEGIN
        ROLLBACK TRANSACTION;
    END;
    THROW;
END CATCH;
