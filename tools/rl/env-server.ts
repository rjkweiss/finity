/**
 * @file Serve a two-player environment over newline-delimited JSON on standard input and output for
 * Python clients.
 *
 * Use one JSON object per line in each direction. Wait for ready, then use init, reset and step.
 * Keep diagnostics on standard error. See tools/rl/README.md for the protocol.
 */

import { createInterface } from 'node:readline';
import { EpisodeFinishedError, FinityEnv, IllegalActionError, OPPONENT_KINDS, type EnvConfig, type OpponentKind } from './finity-env';
import { describeObservation } from './rl-encoding';
import { SHAPING_VARIANTS, createShaping } from './race-shaping';
import type { PlayerColor } from '@finity/engine';

const PROTOCOL = 1;

let env = new FinityEnv();

/**
 * Emit one JSON response followed by a newline.
 *
 * @param message - Serializable response object.
 * @returns No value.
 */
const send = (message: unknown): void => {
    process.stdout.write(JSON.stringify(message) + '\n');
};

/**
 * Convert a typed observation for transmission.
 *
 * @param a - Float32 values to serialize.
 * @returns Ordinary array rounded to six decimal places.
 */
const round6 = (a: Float32Array): number[] => Array.from(a, (v) => Math.round(v * 1e6) / 1e6);

/**
 * Describe the active protocol, encoder and environment limits.
 *
 * @returns Observation and action metadata, opponent kinds, shaping variants and move cap.
 */
const spec = () => ({
    protocol: PROTOCOL,
    ...describeObservation(env.layout),
    opponents: OPPONENT_KINDS,
    shapingVariants: SHAPING_VARIANTS,
    maxMoves: env.maxMoves,
});

class BadRequest extends Error {}

/**
 * Check a numeric request field against its lower bound.
 *
 * @param v - Untrusted field value.
 * @param name - Field name used in the error.
 * @param min - Inclusive minimum, default zero.
 * @returns Validated integer.
 * @throws BadRequest for a noninteger or too small a value.
 */
const asInt = (v: unknown, name: string, min = 0): number => {
    if (typeof v !== 'number' || !Number.isInteger(v) || v < min) throw new BadRequest(`${name} must be an integer >= ${min}`);
    return v;
};

/**
 * Validate client settings and compile an optional reward hook.
 *
 * @param raw - Decoded configuration supplied to init.
 * @returns Recognized environment options or an empty object if omitted.
 * @throws BadRequest for invalid configuration, opponents or shaping settings.
 */
function parseConfig(raw: unknown): EnvConfig {
    if (raw === undefined) return {};
    if (typeof raw !== 'object' || raw === null) throw new BadRequest('config must be an object');
    const c = raw as Record<string, unknown>;
    const out: EnvConfig = {};
    if (c.maxMoves !== undefined) out.maxMoves = asInt(c.maxMoves, 'maxMoves', 2);
    if (c.repetitionLimit !== undefined) out.repetitionLimit = asInt(c.repetitionLimit, 'repetitionLimit', 2);
    if (c.seed !== undefined) out.seed = asInt(c.seed, 'seed');
    if (c.opponents !== undefined) {
        if (!Array.isArray(c.opponents) || c.opponents.length === 0) throw new BadRequest('opponents must be a non-empty array');
        out.opponents = c.opponents.map((entry: unknown) => {
            const o = entry as { kind?: unknown; weight?: unknown } | null;
            if (!o || !OPPONENT_KINDS.includes(o.kind as OpponentKind)) throw new BadRequest(`unknown opponent kind "${o?.kind}"`);
            if (o.weight !== undefined && !(typeof o.weight === 'number' && o.weight > 0)) throw new BadRequest('opponent weight must be > 0');
            return { kind: o.kind as OpponentKind, ...(o.weight !== undefined ? { weight: o.weight } : {}) };
        });
    }
    if (c.drawReward !== undefined) {
        if (typeof c.drawReward !== 'number' || !(c.drawReward >= -1 && c.drawReward <= 1)) {
            throw new BadRequest('drawReward must be a number from -1 to 1');
        }
        out.drawReward = c.drawReward;
    }

    if (c.shaping !== undefined) {
        try {
            out.shaping = createShaping(c.shaping);
        } catch (err) {
            throw new BadRequest(err instanceof Error ? err.message : String(err));
        }
    }
    return out;
}

/**
 * Dispatch spec, init, reset, step and close requests.
 *
 * @param req - Decoded request with a cmd field.
 * @returns Promise of a response payload and an optional shutdown flag.
 * @throws Rejects invalid commands, bad fields and failed environment operations.
 */
async function handle(req: Record<string, unknown>): Promise<{ reply: unknown; exit?: boolean }> {
    switch (req.cmd) {
        case 'spec':
            return { reply: { ok: true, spec: spec() } };

        case 'init':
            env.close();
            env = new FinityEnv(parseConfig(req.config));
            return { reply: { ok: true, spec: spec() } };

        case 'reset': {
            const seat = req.seat as PlayerColor | undefined;
            if (seat !== undefined && seat !== 'cyan' && seat !== 'yellow') throw new BadRequest('seat must be cyan or yellow');
            const opponent = req.opponent as OpponentKind | undefined;
            if (opponent !== undefined && !OPPONENT_KINDS.includes(opponent)) throw new BadRequest(`unknown opponent "${opponent}"`);
            const seed = req.seed === undefined ? undefined : asInt(req.seed, 'seed');
            const r = await env.reset({ seed, seat, opponent });
            return { reply: { obs: round6(r.obs), legal: r.legal, info: r.info } };
        }

        case 'step': {
            const action = asInt(req.action, 'action');
            const t = await env.step(action);
            return {
                reply: {
                    obs: round6(t.obs),
                    legal: t.legal,
                    reward: t.reward,
                    terminated: t.terminated,
                    truncated: t.truncated,
                    info: t.info,
                },
            };
        }

        case 'close':
            env.close();
            return { reply: { ok: true }, exit: true };

        default:
            throw new BadRequest(`unknown cmd "${String(req.cmd)}"`);
    }
}

// Requests are handled strictly one at a time, in arrival order.
let queue: Promise<void> = Promise.resolve();

const rl = createInterface({ input: process.stdin });
rl.on('line', (line) => {
    queue = queue.then(async () => {
        if (!line.trim()) return;
        try {
            const req = JSON.parse(line) as Record<string, unknown>;
            const { reply, exit } = await handle(req);
            send(reply);
            if (exit) process.exit(0);
        } catch (err) {
            const message = err instanceof Error ? err.message : String(err);
            const kind = err instanceof BadRequest ? 'bad_request'
                : err instanceof IllegalActionError ? 'illegal_action'
                : err instanceof EpisodeFinishedError ? 'episode_over'
                : 'internal';
            if (kind === 'internal') process.stderr.write(`[env-server] ${err instanceof Error ? err.stack : message}\n`);
            send({ error: message, kind });
        }
    });
});
rl.on('close', () => {
    queue.then(() => {
        env.close();
        process.exit(0);
    });
});

send({ ready: true, protocol: PROTOCOL });
