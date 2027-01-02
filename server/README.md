# `@finity/server` — Backend Scaffold (Planned)

`@finity/server` is the planned backend workspace for Finity AI Playground. It is currently a **directory and dependency scaffold**—the live browser playground (`packages/client`) runs 100% client-side and does not yet require this server.

## Current Status

The workspace manifest (`server/package.json`) and TypeScript config (`server/tsconfig.json`) are in place, and the source tree under `server/src/` is stubbed with `.gitkeep` placeholders for six planned subsystems:

| Directory | Planned Responsibility |
| :--- | :--- |
| `server/src/relay/` | Real-time multiplayer match relay over WebSockets (`@fastify/websocket` / `socket.io`) to power the client's `Remote Human` seat option. |
| `server/src/sandbox/` | Isolated execution environment for user-submitted custom AI scripts (`Custom AI` seat option). |
| `server/src/agents/` | Server-side agent registry, metadata, and match orchestration hooks. |
| `server/src/games/` | Authoritative game validation (reusing `@finity/engine`) and match persistence. |
| `server/src/db/migrations/` | PostgreSQL (`pg`) schema migrations for users, matches, and agent leaderboards. |
| `server/src/auth/` | User authentication and session management. |

## Declared Tech Stack (`package.json`)

- **HTTP / WebSocket framework:** Fastify (`^4.28.0`), `@fastify/websocket`, `socket.io`
- **Game rules validation:** `@finity/engine`
- **Storage:** PostgreSQL (`pg`) and S3-compatible object storage (`@aws-sdk/client-s3`) for archived `GameRecord` files
- **Runtime / Tooling:** TypeScript (`tsx watch` for development), Vitest

## Scripts

Once `server/src/index.ts` is implemented, the workspace exposes:

```bash
npm run server:dev           # Start in watch mode (tsx watch src/index.ts)
npm run build --workspace=server
npm run start --workspace=server
npm run test:server
```
