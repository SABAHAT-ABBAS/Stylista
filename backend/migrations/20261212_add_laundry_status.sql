-- Idempotent SQL Server migration. Existing wardrobe items remain Available.

IF COL_LENGTH('dbo.ClothingItems', 'IsInLaundry') IS NULL
BEGIN
    ALTER TABLE dbo.ClothingItems
        ADD IsInLaundry bit NOT NULL
            CONSTRAINT DF_ClothingItems_IsInLaundry DEFAULT (0) WITH VALUES;
END
GO
