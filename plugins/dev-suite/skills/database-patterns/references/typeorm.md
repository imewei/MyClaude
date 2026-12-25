# TypeORM

Tested with TypeORM 1.1.4, TypeScript 5.9 and 7.1, and PostgreSQL 18. Keep it where it is already in use
(common with NestJS); it maps classes to tables with decorators. Check the major first: most older
examples are 0.3 or earlier, and `npx @typeorm/codemod v1 src/` handles much of the upgrade.

## What 1.x changed

- `find`/`findOne` with `null` or `undefined` in `where` now throws. In 0.3 the condition was dropped,
  so `findOneBy({ id: undefined })` returned an arbitrary row. Use `IsNull()` to match null.
- `Connection`, the global `getRepository`/`createConnection` helpers and `TYPEORM_*` env or
  `ormconfig.env` configuration are gone: export a `DataSource` and read the environment yourself.
- `findByIds` is removed (`findBy({ id: In(ids) })`), and `select`/`relations` take objects, not arrays.
- A `nullable: false` many-to-one now joins with `INNER JOIN`, so orphaned rows vanish from results.

## Example

```json
// tsconfig.json
{
  "compilerOptions": {
    "target": "ES2022", "module": "commonjs", "strict": true,
    "experimentalDecorators": true, "emitDecoratorMetadata": true,
    "rootDir": "src", "outDir": "dist", "skipLibCheck": true, "types": ["node"]
  },
  "include": ["src"]
}
```

```ts
// src/entity/User.ts
import { Column, Entity, PrimaryGeneratedColumn } from "typeorm";

@Entity("users")
export class User {
  @PrimaryGeneratedColumn()
  id!: number;

  @Column({ type: "varchar", length: 100 })
  name!: string;
}
```

```ts
// src/data-source.ts
import "reflect-metadata";
import { DataSource } from "typeorm";
import { User } from "./entity/User";

export const AppDataSource = new DataSource({
  type: "postgres",
  url: process.env.DATABASE_URL,
  entities: [User],
  migrations: [__dirname + "/migrations/*.js"],
  synchronize: false,
  migrationsTransactionMode: "each", // lets one migration opt out of its transaction
});
```

```ts
// src/main.ts
import { AppDataSource } from "./data-source";
import { User } from "./entity/User";

async function main() {
  await AppDataSource.initialize();
  const users = AppDataSource.getRepository(User);
  const saved = await users.save({ name: "Ada" });
  console.log(await users.findOneBy({ id: saved.id }));
  await AppDataSource.destroy();
}
main();
```

## Migrations

```bash
npm install typeorm@1 pg reflect-metadata && npm install -D typescript @types/node
npx tsc && npx typeorm migration:generate src/migrations/CreateUsers -d dist/data-source.js
# read the generated file, then:
npx tsc && npx typeorm migration:run -d dist/data-source.js     # deploy step
node dist/main.js
npx typeorm migration:revert -d dist/data-source.js             # undoes the last one; can lose data
```

The CLI runs against compiled JavaScript here, so it behaves the same in production. Runners built on
esbuild (`tsx`) do not emit decorator metadata, which TypeORM needs when a column has no explicit type.

For an index without blocking writes, opt the migration out of its transaction:

```ts
// src/migrations/1900000000000-IndexUserName.ts
import { MigrationInterface, QueryRunner } from "typeorm";

export class IndexUserName1900000000000 implements MigrationInterface {
  transaction = false as const;

  async up(queryRunner: QueryRunner): Promise<void> {
    await queryRunner.query(`CREATE INDEX CONCURRENTLY idx_users_name ON users (name)`);
  }

  async down(queryRunner: QueryRunner): Promise<void> {
    await queryRunner.query(`DROP INDEX CONCURRENTLY idx_users_name`);
  }
}
```

`revert` ignores the per-migration flag: undo this one with `npx typeorm migration:revert -t none -d
dist/data-source.js`.

## Why `synchronize` must stay off in production

`synchronize: true` diffs entities against the live database on every start and applies the result,
with no review and no history. The diff does not know your intent:

- changing only `length: 100` to `length: 200` produces `DROP COLUMN "name"` followed by
  `ADD "name"`: a nullable column comes back empty, a `NOT NULL` one fails to start on a non-empty
  table;
- renaming a property while also changing its type drops the old column and its values;
- a lone rename becomes `RENAME COLUMN`, which breaks instances still running the old code.

`migration:generate` uses the same diff, so read each file and hand-write the in-place change:
`ALTER TABLE "users" ALTER COLUMN "name" TYPE varchar(200)`. `npx typeorm schema:log -d
dist/data-source.js` prints what synchronize would run, without running it. For renames under live
traffic use expand-contract (see [flyway.md](flyway.md); the SQL is the same in a TypeORM migration).
