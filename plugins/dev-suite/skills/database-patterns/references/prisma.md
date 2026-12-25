# Prisma ORM

Tested with Prisma 7.10.1 and 8.0.1 on PostgreSQL 18, Node.js 24.

## Which major

Check first: `npm ls prisma @prisma/client`.

- **Prisma 8** (released 22 December 2026) is what `npm install prisma` and bare `npx prisma` now
  give you. It is a different tool: no `schema.prisma` generator, no `PrismaClient`, no `generate` or
  `migrate dev`. In a Prisma 7 project, or its CI, write `prisma@7` explicitly.
- **Prisma 7** (`@prisma/client` latest is still 7) gets fixes until 22 June 2028. Stay on it in an
  existing app unless the task is the upgrade, and for anything 8.0 lacks: filtering inside JSON
  columns, nested `upsert`, relation `set`, `P2002`-style error codes, `$extends`.

## Prisma 7

What older examples get wrong: the generator is `prisma-client` with a required `output`; you import
from that path, not from `@prisma/client`; a driver adapter is required; the connection URL lives in
`prisma.config.ts`; `.env` is not loaded unless you import `dotenv`; `migrate dev` no longer runs
`generate` or the seed.

```bash
npm install @prisma/client@7 @prisma/adapter-pg@7 dotenv
npm install -D prisma@7 tsx
```

```ts
// prisma.config.ts
import "dotenv/config";
import { defineConfig, env } from "prisma/config";

export default defineConfig({
  schema: "prisma/schema.prisma",
  migrations: { path: "prisma/migrations" },
  datasource: { url: env("DATABASE_URL") },
});
```

```prisma
// prisma/schema.prisma
generator client {
  provider = "prisma-client"
  output   = "../src/generated/prisma"
}

datasource db {
  provider = "postgresql"
}

model User {
  id    Int    @id @default(autoincrement())
  email String @unique
  posts Post[]
}

model Post {
  id       Int    @id @default(autoincrement())
  title    String
  authorId Int
  author   User   @relation(fields: [authorId], references: [id])

  @@index([authorId])
}
```

```ts
// src/db.ts
import "dotenv/config";
import { PrismaPg } from "@prisma/adapter-pg";
import { PrismaClient } from "./generated/prisma/client";

const adapter = new PrismaPg({
  connectionString: process.env.DATABASE_URL,
  max: 10,
  connectionTimeoutMillis: 5_000, // pg's default 0 waits forever for a connection
});
export const prisma = new PrismaClient({ adapter }); // one per process
```

```ts
// src/app.ts
import { prisma } from "./db";

// nested writes run in one transaction
const user = await prisma.user.create({
  data: { email: `a${Date.now()}@example.com`, posts: { create: { title: "Hello" } } },
});
const rows = await prisma.user.findMany({ where: { id: user.id }, include: { posts: true } });
console.log(JSON.stringify(rows));
await prisma.$disconnect();
```

```bash
npx prisma migrate dev --name init   # development only; stops at data loss unless a terminal can confirm
npx prisma generate                  # after every schema change
npx tsx src/app.ts
npx prisma migrate deploy            # CI and production: applies committed migrations, nothing else
```

- Set `"type": "module"` in `package.json`: the script uses top-level `await`.
- `migrate dev` plans a field rename as drop plus add. Use `--create-only` and change the SQL to
  `RENAME COLUMN`, or keep the column name with `@map("title")`.
- The `pg` adapter verifies TLS certificates, which Prisma 6 did not. Give it the CA
  (`ssl: { ca }` or `NODE_EXTRA_CA_CERTS`) rather than turning verification off.

## Prisma 8

Needs Node.js 22.18+, 24.11+ or 26+ (not 23 or 25), TypeScript 5.9+, PostgreSQL 15+.

```bash
npx prisma@8 orm init --yes --target postgres --authoring psl   # writes config, contract, db.ts
export DATABASE_URL=...                                         # or put it in .env
npx prisma contract emit          # replaces generate; commit contract.json and contract.d.ts
npx prisma migration plan --name init   # writes migrations/app/<timestamp>_init/; review and commit
npx prisma db migrate             # applies committed migrations (the deploy step)
```

Run TypeScript entry points with `npx tsx src/app.ts` (`npm install -D tsx`).

`prisma db update` changes a development database directly, without a migration file. To rename, pass
`--rename User.username:User.handle`; `migration plan` refuses a drop until you pass `--rename` or
`--delete`.

The models stay in Prisma schema syntax, in `src/prisma/contract.prisma`, whose first line must be
`// use prisma-8`. Queries go through `db` from the generated `src/prisma/db.ts`. With the `User` and
`Post` models that `orm init` scaffolds:

```ts
// src/app.ts
import { db } from "./prisma/db";

const stamp = Date.now();
const author = await db.transaction(async (tx) => {
  const user = await tx.orm.public.User.create({ email: `a${stamp}@example.com`, name: "Ada" });
  await tx.orm.public.Post.create({ title: "Hello", authorId: user.id });
  return user;
});

const users = await db.orm.public.User.where({ id: author.id })
  .select("id", "email")
  .include("posts", (posts) => posts.where({ title: "Hello" }))
  .orderBy((u) => u.id.desc())
  .limit(10)
  .all();
console.log(JSON.stringify(users));
await db.close();
```

Unique violations surface as `error.sqlState === "23505"`, a missing row from `firstOrThrow()` as
`error.code === "RUNTIME.NO_ROWS"`. For an existing Prisma 7 app, follow Prisma's "upgrade from
Prisma ORM 7" guide: it runs both versions side by side against the same database.
