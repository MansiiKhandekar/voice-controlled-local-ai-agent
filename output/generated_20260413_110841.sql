```sql
-- Delete duplicate rows from a table
CREATE OR REPLACE FUNCTION delete_duplicate_rows(
    table_name text,
    column_name text
)
RETURNS void AS $$
BEGIN
    EXECUTE format('
        DELETE FROM %I
        WHERE %I IN (
            SELECT %I
            FROM %I
            GROUP BY %I
            HAVING COUNT(*) > 1
        ) AND ctid NOT IN (
            SELECT MIN(ctid)
            FROM %I
            GROUP BY %I
        )', 
        table_name, column_name, column_name, table_name, column_name, table_name, column_name
    );
END;
$$ LANGUAGE plpgsql;

-- Example usage:
-- delete_duplicate_rows('my_table', 'my_column');

-- Alternatively, if you want to delete duplicates based on all columns
CREATE OR REPLACE FUNCTION delete_duplicate_rows_all_columns(
    table_name text
)
RETURNS void AS $$
BEGIN
    EXECUTE format('
        DELETE FROM %I
        WHERE ctid NOT IN (
            SELECT MIN(ctid)
            FROM %I
            GROUP BY *
        )', 
        table_name, table_name
    );
END;
$$ LANGUAGE plpgsql;

-- Example usage:
-- delete_duplicate_rows_all_columns('my_table');
```