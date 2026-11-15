IF COL_LENGTH('dbo.ClothingItems', 'IsFavorite') IS NULL
BEGIN
    ALTER TABLE dbo.ClothingItems
    ADD IsFavorite bit NOT NULL
        CONSTRAINT DF_ClothingItems_IsFavorite DEFAULT (0) WITH VALUES;
END;
