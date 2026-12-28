/**
 * Finity RL — stdio bridge
 *
 * Exposes one FinityEnv to a Python learner over stdin/stdout. One JSON object
 * per line in, one per line out, strictly in order. stdout carries ONLY
 * protocol lines; anything human-readable goes to stderr.
 *
 * Start:   npx tsx tools/rl/env-server.ts
 *
 * Requests                                   Reply
 *   {"cmd":"spec"}                           {"ok":true,"spec":{...layout, sizes, feature names...}}
 *   {"cmd":"init","config":{...}}            {"ok":true,"spec":{...}}   (replaces the env)
 *   {"cmd":"reset","seed":1,"seat":"cyan","opponent":"easy"}
 *                                            {"obs":[...],"legal":[...],"info":{...}}
 *   {"cmd":"step","action":17}               {"obs","legal","reward","terminated","truncated","info"}
 *   {"cmd":"close"}                          {"ok":true}  then the process exits
 *
 * Failures reply {"error":"...","kind":"..."} and keep the process alive, so
 * the client decides whether a bad request is fatal. The first line printed is
 * {"ready":true,"protocol":1}, so the client knows when startup has finished.
 *
 * `legal` is a list of legal action indices rather than a 0/1 mask: about 150
 * integers instead of 448 flags, and the client builds the mask in one line.
 * Observations are JSON arrays rounded to 6 decimals; most entries are 0 or 1,
 * so a message stays near 1 KB and needs no binary framing.
 */

import { createInterface } from 'node:readline';
import { EpisodeFinishedError, FinityEnv, IllegalActionError, OPPONENT_KINDS, type EnvConfig, type OpponentKind } from './finity-env';
import { describeObservation } from './rl-encoding';
import { SHAPING_VARIANTS, createShaping } from './race-shaping';
import type { PlayerColor } from '@finity/engine';

const PROTOCOL = 1;

let env = new FinityEnv();

const send = (message: unknown): void => {
    process.stdout.write(JSON.stringify(message) + '\n');
};

const round6 = (a: Float32Array): number[] => Array.from(a, (v) => Math.round(v * 1e6) / 1e6);

const spec = () => ({
    protocol: PROTOCOL,
    ...describeObservation(env.layout),
    opponents: OPPONENT_KINDS,
    shapingVariants: SHAPING_VARIANTS,
    maxMoves: env.maxMoves,
});

class BadRequest extends Error {}

const asInt = (v: unknown, name: string, min = 0): number => {
    if (typeof v !== 'number' || !Number.isInteger(v) || v < min) throw new BadRequest(`${name} must be an integer >= ${min}`);
    return v;
};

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
        out.opponents = c.opponents.map((o: any) => {
            if (!OPPONENT_KINDS.includes(o?.kind)) throw new BadRequest(`unknown opponent kind "${o?.kind}"`);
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
