```sql
-- Delete duplicate rows from a table
CREATE TABLE #TempTable (
    -- Define columns of the table
    id INT,
    column1 VARCHAR(255),
    column2 VARCHAR(255)
);

-- Insert data into the temporary table
INSERT INTO #TempTable (id, column1, column2)
SELECT DISTINCT id, column1, column2
FROM YourTableName;

-- Truncate the original table
TRUNCATE TABLE YourTableName;

-- Insert data from the temporary table into the original table
INSERT INTO YourTableName (id, column1, column2)
SELECT id, column1, column2
FROM #TempTable;

-- Drop the temporary table
DROP TABLE #TempTable;
```