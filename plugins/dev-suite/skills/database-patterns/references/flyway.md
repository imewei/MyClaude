# Flyway

Plain-SQL migrations applied by one CLI. Pick it when SQL is the source of truth or several services or
languages share a database. When one ORM owns the schema, use that ORM's migration tool (Alembic,
Prisma, TypeORM) and do not run two tools against the same tables.

## Naming

| File | Behaviour |
|------|-----------|
| `V2__add_full_name.sql` | Versioned: runs once, in version order; its checksum is recorded |
| `R__user_directory.sql` | Repeatable: reruns whenever its checksum changes, after all pending versioned files; must be safe to rerun (`CREATE OR REPLACE`) |
| `B10__schema.sql` | Baseline migration: an empty database starts here and skips `V1`-`V10` |

Two underscores separate version and description. A misnamed file such as `V3_add_index.sql` is
skipped without an error, so set `FLYWAY_VALIDATE_MIGRATION_NAMING=true`. Timestamp versions
(`V202612251200__...`) avoid two branches claiming the same number. A lower version merged after a
higher one has run fails validation: renumber it, or allow it deliberately with `outOfOrder=true`.

## Running it

```bash
# $PWD/sql holds the migrations; FLYWAY_USER and FLYWAY_PASSWORD come from the secret store
docker run --rm -v "$PWD/sql:/flyway/migrations:ro" \
  -e FLYWAY_LOCATIONS=filesystem:/flyway/migrations \
  -e FLYWAY_URL=jdbc:postgresql://db.internal:5432/app \
  -e FLYWAY_USER -e FLYWAY_PASSWORD \
  -e FLYWAY_VALIDATE_MIGRATION_NAMING=true \
  -e FLYWAY_POSTGRESQL_TRANSACTIONAL_LOCK=false \
  flyway/flyway:13-alpine migrate      # also: info, validate, repair, baseline
```

`FLYWAY_POSTGRESQL_TRANSACTIONAL_LOCK=false` is needed for `CREATE INDEX CONCURRENTLY`: by default
Flyway holds a transaction open for its own lock, and the index build waits on it forever.

## Expand-contract (rename a column with no downtime)

A direct `RENAME COLUMN` breaks every instance of the old version still running during the deploy.
Split it: expand (old and new code both work), deploy the new code, then contract in a later release.

```sql
-- sql/V1__create_users.sql
CREATE TABLE users (
  id   bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
  name text NOT NULL
);
INSERT INTO users (name) VALUES ('Ada'), ('Grace');
```

```sql
-- sql/V2__add_full_name.sql
SET LOCAL lock_timeout = '5s';  -- fail fast instead of queueing every query behind the ALTER
ALTER TABLE users ADD COLUMN full_name text;

CREATE FUNCTION users_sync_name() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
  IF TG_OP = 'INSERT' THEN
    NEW.full_name := COALESCE(NEW.full_name, NEW.name);
    NEW.name := COALESCE(NEW.name, NEW.full_name);
  ELSIF NEW.full_name IS DISTINCT FROM OLD.full_name THEN
    NEW.name := NEW.full_name;       -- written by new code
  ELSE
    NEW.full_name := NEW.name;       -- written by old code
  END IF;
  RETURN NEW;
END $$;
CREATE TRIGGER users_sync_name BEFORE INSERT OR UPDATE ON users
  FOR EACH ROW EXECUTE FUNCTION users_sync_name();

-- shortcut: one UPDATE locks every row it touches; batch it as a separate job for large tables
UPDATE users SET full_name = name WHERE full_name IS NULL;
```

```sql
-- sql/R__user_directory.sql
CREATE OR REPLACE VIEW user_directory AS SELECT id, full_name FROM users;
```

```sql
-- sql/V3__index_full_name.sql
CREATE INDEX CONCURRENTLY idx_users_full_name ON users (full_name);
```

Ship `V4` only after no running code reads or writes `name`:

```sql
-- sql/V4__drop_name.sql
SET LOCAL lock_timeout = '5s';
DROP TRIGGER users_sync_name ON users;
DROP FUNCTION users_sync_name();
ALTER TABLE users ADD CONSTRAINT chk_users_full_name CHECK (full_name IS NOT NULL);
ALTER TABLE users DROP COLUMN name;
```

On a large table, add the check as `NOT VALID` in one migration and `VALIDATE CONSTRAINT` in the
next, so the scan does not run under the exclusive lock. A concurrent index build that fails leaves an
`INVALID` index behind: drop it before rerunning.

## Adopting an existing database

1. Put the current schema in `V1__...sql` (`pg_dump --schema-only`, minus ownership noise), so new
   environments build the same thing.
2. On each existing database run `flyway baseline -baselineVersion=1` once, then `migrate`. `V1` is
   marked as already applied and skipped.

Avoid leaving `baselineOnMigrate=true` in shared config: a URL pointing at the wrong non-empty
database gets adopted and migrated instead of rejected.

## validate and repair

`migrate` validates first and stops on a checksum mismatch (an applied file was edited) or a missing
file. The usual fix is to restore the file and put the change in a new version.

`repair` rewrites the history table to match the files: it realigns checksums, marks missing files as
deleted and removes failed entries. It runs none of the edited SQL, so use it only when the database
already matches the file (a comment or formatting edit), or after fixing the database by hand.
PostgreSQL rolls back a failed transactional migration, so there is usually no failed entry to remove.

`clean` drops every object in the managed schemas. It is disabled by default; leave it disabled outside
throwaway databases.

## Not in the free (Community) edition

| Feature | Edition |
|---------|---------|
| `undo` (`U2__...sql` files) | Teams and Enterprise |
| Dry run (`-dryRunOutput`), `cherryPick` | Teams and Enterprise |
| Drift detection, generating undo or baseline scripts | Enterprise |

The `flyway/flyway` image is the open-source build, which rejects these. Plan rollbacks as a new forward migration. `flyway info` lists what is pending but not the SQL.
