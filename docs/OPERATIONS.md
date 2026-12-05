# OPERATIONS — local stack procedures

## 1 TimescaleDB image upgrade
Applies to the light image `timescale/timescaledb:<version>-pg18` used by service `postgres` in compose.yaml. PostgreSQL major upgrades are a different procedure and are not covered here.

The light image ships only the current extension library. After the image changes, connecting to a database whose extension is older fails with `could not access file "timescaledb-<old>"` until the extension is updated in that database (D-043).

1. Read the release notes of the target version. Non-patch releases may need extra steps.
2. Change the image tag and digest in compose.yaml (normal PR flow).
3. Start only the database: `docker compose up -d postgres`.
4. In every connectable database (`edgeproof`, `postgres`, `template1`), run the update as the only command of a fresh psql session:
   `docker compose exec postgres psql -X -U edgeproof -d <name> -c 'ALTER EXTENSION timescaledb UPDATE;'`
5. Verify in each database; the output is the new version:
   `docker compose exec postgres psql -X -U edgeproof -d <name> -tAc "SELECT extversion FROM pg_extension WHERE extname = 'timescaledb';"`
6. Start the rest of the stack: `make up`.

Source: https://www.tigerdata.com/docs/deploy/self-hosted/upgrades/upgrade-docker

## 2 Python and pnpm upgrades

- Update every Python base image tag and digest in `docker/python.Dockerfile`
  together with `.python-version`. The scripts test checks every Python image
  version against the interpreter pin.
- For pnpm, update `web/package.json` and regenerate `web/pnpm-lock.yaml` with the
  new version. The web image checks the SHA-512 digests in the lockfile's
  package-manager section before extracting the pnpm executable and its
  supporting files.
