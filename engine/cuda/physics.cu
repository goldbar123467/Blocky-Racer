// Batched arcade drift physics: one CUDA thread per environment (SPEC 4.2).
//
// Model (units: tiles, seconds, radians)
//   steering  the yaw rate follows the stick (faster while drifting); some yaw is
//             available at standstill so a kart nosed into a wall can turn away
//   grip      the velocity vector swings round to the heading at a surface-dependent
//             rate; the angle between them is the slip. Slip scrubs speed.
//   drift     drift-brake + steer at speed: low grip, more yaw, no thrust. It charges a
//             3-tier boost that is paid out when the drift ends.
//   surfaces  asphalt, curb (more grip), grass (slow, slippery), shortcut dirt (slow),
//             boost pad (impulse along the heading), coin (pickup, once per lap)
//   walls     circle vs wall tiles: pushed out, bounce damped, sliding speed scrubbed
//   progress  nearest centreline point searched in a small window around the last one,
//             so a kart can never claim progress by being close to another part of the
//             lap. The only legal jump is a shortcut: while on shortcut dirt, progress
//             is interpolated between the two ends the shortcut joins.
//   episodes  respawn after stuck_limit steps without a new checkpoint, or after
//             max_steps. A finished env is reset in the same step (new track from the
//             bank), so resets cost nothing extra.
#include <cuda_runtime.h>

#include <cmath>

#include "bloxy.h"

#define HD __host__ __device__ __forceinline__

namespace {

const float PI = 3.14159265358979f;

// ---- Philox4x32-10 (Salmon et al. 2011), the project's counter-based RNG ----------
HD void philox4x32(uint32_t c0, uint32_t c1, uint32_t c2, uint32_t c3, uint32_t k0, uint32_t k1,
                   uint32_t out[4]) {
    for (int r = 0; r < 10; ++r) {
        const uint64_t p0 = (uint64_t)0xD2511F53u * c0;
        const uint64_t p1 = (uint64_t)0xCD9E8D57u * c2;
        const uint32_t n0 = (uint32_t)(p1 >> 32) ^ c1 ^ k0;
        const uint32_t n1 = (uint32_t)p1;
        const uint32_t n2 = (uint32_t)(p0 >> 32) ^ c3 ^ k1;
        const uint32_t n3 = (uint32_t)p0;
        c0 = n0; c1 = n1; c2 = n2; c3 = n3;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0; out[1] = c1; out[2] = c2; out[3] = c3;
}

HD float wrap_pi(float a) {
    a = fmodf(a + PI, 2.0f * PI);
    if (a < 0.0f) a += 2.0f * PI;
    return a - PI;
}

HD float wrap_len(float d, float len) {  // into (-len/2, len/2]
    if (d > 0.5f * len) d -= len;
    else if (d <= -0.5f * len) d += len;
    return d;
}

HD float clampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }

HD float toward_zero(float v, float amount) {
    return v > 0.0f ? fmaxf(0.0f, v - amount) : fminf(0.0f, v + amount);
}

#define SF(name) p.sf[(size_t)BLOXY_SF_##name * n + i]
#define SI(name) p.si[(size_t)BLOXY_SI_##name * n + i]

__device__ void write_aux(int i, const BloxyIParams& ip, const BloxyFParams& fp, const BloxyEnvPtrs& p) {
    const size_t n = (size_t)ip.n;
    const int slot = SI(track_slot);
    const float len = p.tlen[slot];
    const float h = SF(heading), vx = SF(vel_x), vy = SF(vel_y);
    const float c = cosf(h), s = sinf(h);
    const int per_gate = ip.m / ip.ncp;
    const int next = (SI(spawn_idx) + ((SI(checkpoint_idx) + 1) % ip.ncp) * per_gate) % ip.m;
    const float* q = p.cl + ((size_t)slot * ip.m + next) * 2;
    const float dx = q[0] - SF(pos_x), dy = q[1] - SF(pos_y);
    float* a = p.aux + (size_t)i * BLOXY_NAUX;
    a[0] = sqrtf(vx * vx + vy * vy) / fp.vmax;                    // speed
    a[1] = (-vx * s + vy * c) / fp.vmax;                          // lateral slip velocity
    a[2] = SF(ang_vel) / (fp.turn_rate * fp.drift_turn);          // yaw rate
    a[3] = SF(drift_charge);                                      // drift charge
    a[4] = wrap_pi(atan2f(dy, dx) - h) / PI;                      // bearing of next gate (+ = left)
    a[5] = fminf(1.0f, sqrtf(dx * dx + dy * dy) * ip.ncp / (2.0f * len));  // distance to it
}

__device__ void reset_env(int i, const BloxyIParams& ip, const BloxyEnvPtrs& p, bool stagger) {
    const size_t n = (size_t)ip.n;
    const int episode = SI(episode) + 1;
    uint32_t r[4];
    philox4x32((uint32_t)i, (uint32_t)episode, 0x52535431u, 0u, (uint32_t)ip.seed_lo, (uint32_t)ip.seed_hi, r);
    const int slot = (int)(r[0] % (uint32_t)ip.bank);
    const int per_gate = ip.m / ip.ncp;
    const int idx = ip.random_start ? (int)(r[1] % (uint32_t)ip.ncp) * per_gate : 0;
    const float* c0 = p.cl + ((size_t)slot * ip.m + idx) * 2;
    const float* c1 = p.cl + ((size_t)slot * ip.m + (idx + 1) % ip.m) * 2;

    SF(pos_x) = c0[0];
    SF(pos_y) = c0[1];
    SF(vel_x) = 0.0f;
    SF(vel_y) = 0.0f;
    SF(heading) = atan2f(c1[1] - c0[1], c1[0] - c0[0]);
    SF(ang_vel) = 0.0f;
    SF(drift_charge) = 0.0f;
    SF(track_s) = idx * (p.tlen[slot] / ip.m);
    SF(lap_prog) = 0.0f;
    SF(ep_return) = 0.0f;

    for (int f = 0; f < BLOXY_NSI; ++f) p.si[(size_t)f * n + i] = 0;
    SI(episode) = episode;
    SI(track_slot) = slot;
    SI(cl_idx) = idx;
    SI(spawn_idx) = idx;
    // Staggered start (SPEC 4.2): the time-limit clock starts at a random offset so
    // that envs do not all hit max_steps on the same frame.
    SI(step_count) = stagger ? (int)(r[2] % (uint32_t)ip.max_steps) : 0;
    // Same for the stuck clock: karts that never reach a gate would otherwise all
    // respawn on the same frame, every stuck_limit steps.
    SI(stuck_steps) = stagger ? (int)(r[3] % (uint32_t)ip.stuck_limit) : 0;
}

__global__ void reset_kernel(BloxyIParams ip, BloxyFParams fp, BloxyEnvPtrs p, int stagger) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ip.n) return;
    reset_env(i, ip, p, stagger != 0);
    p.reward[i] = 0.0f;
    p.done[i] = 0;
    write_aux(i, ip, fp, p);
}

__global__ void step_kernel(BloxyIParams ip, BloxyFParams fp, BloxyEnvPtrs p, int repeat) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ip.n) return;
    const size_t n = (size_t)ip.n;
    const int G = ip.grid, M = ip.m;
    const float dt = fp.dt;

    float px = SF(pos_x), py = SF(pos_y), vx = SF(vel_x), vy = SF(vel_y);
    float h = SF(heading), w = SF(ang_vel), charge = SF(drift_charge);
    float track_s = SF(track_s), lap_prog = SF(lap_prog), ep_return = SF(ep_return);
    int cp = SI(checkpoint_idx), step_count = SI(step_count), best_ms = SI(best_lap_ms);
    int last_ms = SI(last_lap_ms), cl_idx = SI(cl_idx), lap_steps = SI(lap_steps);
    int stuck = SI(stuck_steps), laps = SI(lap_count), boost_cd = SI(boost_cd);
    int ep_len = SI(ep_len), lap_walls = SI(lap_wall_hits), coin_mask = SI(coin_mask);
    int sc_side = SI(sc_side);
    int n_wall = SI(n_wall), n_boost = SI(n_boost), n_drift = SI(n_drift), n_coin = SI(n_coin);
    int n_shortcut = SI(n_shortcut), n_clean = SI(n_clean);
    const int slot = SI(track_slot), episode = SI(episode);

    const uint8_t* tiles = p.tiles + (size_t)slot * G * G;
    const float* cl = p.cl + (size_t)slot * M * 2;
    const float len = p.tlen[slot];
    const float ds = len / M;

    float reward = 0.0f;
    uint8_t done = 0;

    for (int k = 0; k < repeat && !done; ++k) {
        int a;
        if (p.actions) {
            a = (int)p.actions[i];
            a = a < 0 ? 0 : (a > 8 ? 8 : a);
        } else {
            uint32_t r[4];
            philox4x32((uint32_t)i, (uint32_t)ep_len, (uint32_t)episode, 0x41435431u,
                       (uint32_t)ip.seed_lo, (uint32_t)ip.seed_hi, r);
            a = (int)(r[0] % 9u);
        }
        const float steer = (float)(1 - a % 3);  // +1 left, 0 straight, -1 right
        const int mode = a / 3;                  // 0 throttle, 1 coast, 2 drift-brake

        // ---- surface under the kart -----------------------------------------------
        int tx = (int)px, ty = (int)py;
        tx = tx < 0 ? 0 : (tx >= G ? G - 1 : tx);
        ty = ty < 0 ? 0 : (ty >= G ? G - 1 : ty);
        const uint8_t tile = tiles[(size_t)ty * G + tx];
        float grip = fp.grip, drag = 0.0f;
        if (tile == BLOXY_GRASS) { grip = fp.grip_grass; drag = fp.grass_drag; }
        else if (tile == BLOXY_SHORTCUT) { grip = fp.grip_dirt; drag = fp.dirt_drag; }
        else if (tile == BLOXY_CURB) { grip = fp.grip_curb; }

        // ---- yaw ---------------------------------------------------------------------
        float c = cosf(h), s = sinf(h);
        float vf = vx * c + vy * s;
        const bool drifting = mode == 2 && steer != 0.0f && vf > fp.drift_min_speed;
        const float tf = fp.turn_low + (1.0f - fp.turn_low) * fminf(1.0f, fabsf(vf) / fp.v_turn);
        const float target = steer * fp.turn_rate * tf * (drifting ? fp.drift_turn : 1.0f);
        w += (target - w) * fminf(1.0f, fp.yaw_resp * dt);
        h = wrap_pi(h + w * dt);
        c = cosf(h);
        s = sinf(h);
        vf = vx * c + vy * s;
        float vl = -vx * s + vy * c;

        // ---- drift charge and payout --------------------------------------------------
        if (drifting) {
            charge = fminf(1.0f, charge + fp.drift_charge_rate * dt);
        } else if (charge > 0.0f) {
            const int tier = (int)(charge * 3.0f + 1e-4f);  // 0..3
            if (tier > 0) {
                vf += fp.drift_boost * tier / 3.0f;
                reward += fp.r_drift * tier;
                n_drift += tier;
            }
            charge = 0.0f;
        }

        // ---- thrust, brake, drag -------------------------------------------------------
        if (mode == 0) {
            vf += fp.accel * (1.0f - vf / fp.vmax) * dt;
        } else {
            // Drift-brake with the wheel straight is the brake; with steer but too slow
            // to drift it just coasts (so an untrained policy is not braking a third of the time).
            if (mode == 2 && steer == 0.0f) vf = toward_zero(vf, fp.brake * dt);
            if (!drifting) vf = toward_zero(vf, fp.roll * dt);
            drag += fp.drag;
        }
        if (vf > fp.vmax && mode != 0) vf -= (vf - fp.vmax) * fminf(1.0f, fp.overspeed * dt);

        // ---- grip: swing the velocity round to the heading, scrub by slip ---------------
        float speed = sqrtf(vf * vf + vl * vl);
        if (speed > 1e-4f) {
            float th = atan2f(vl, vf);  // velocity direction relative to the heading
            const bool reversing = fabsf(th) > 0.5f * PI;
            if (reversing) th = wrap_pi(th - PI);
            const float g = drifting ? fp.grip_drift : grip;
            const float sc = drifting ? fp.scrub_drift : fp.scrub;
            speed *= fmaxf(0.0f, 1.0f - (sc * fabsf(sinf(th)) + drag) * dt);
            th *= fmaxf(0.0f, 1.0f - g * dt);
            if (reversing) th += PI;
            vf = speed * cosf(th);
            vl = speed * sinf(th);
        }

        // ---- boost pad ---------------------------------------------------------------------
        if (boost_cd > 0) --boost_cd;
        if (tile == BLOXY_BOOST && boost_cd == 0 && vf > 0.0f) {
            vf += fp.boost_impulse;
            boost_cd = ip.boost_cooldown;
            reward += fp.r_boost;
            ++n_boost;
        }
        if (tile == BLOXY_CURB && vf > 0.5f * fp.vmax) reward += fp.r_curb;

        // ---- coin (once per lap) ------------------------------------------------------------
        if (tile == BLOXY_COIN) {
            const float* coins = p.coins + (size_t)slot * BLOXY_KCOIN * 2;
            for (int j = 0; j < BLOXY_KCOIN; ++j) {
                if (coins[2 * j] < 0.0f || (coin_mask >> j & 1)) continue;
                const float dx = coins[2 * j] - px, dy = coins[2 * j + 1] - py;
                if (dx * dx + dy * dy < 1.0f) {
                    coin_mask |= 1 << j;
                    reward += fp.r_coin;
                    ++n_coin;
                    break;
                }
            }
        }

        // ---- integrate ----------------------------------------------------------------------
        vx = vf * c - vl * s;
        vy = vf * s + vl * c;
        px += vx * dt;
        py += vy * dt;

        // ---- walls: circle vs wall tiles (the map edge counts as wall) ------------------------
        float impact = 0.0f;
        const float R = fp.radius;
        for (int pass = 0; pass < 2; ++pass) {
            const int x0 = (int)floorf(px - R), x1 = (int)floorf(px + R);
            const int y0 = (int)floorf(py - R), y1 = (int)floorf(py + R);
            for (int yy = y0; yy <= y1; ++yy) {
                for (int xx = x0; xx <= x1; ++xx) {
                    const bool inside = xx >= 0 && xx < G && yy >= 0 && yy < G;
                    if (inside && tiles[(size_t)yy * G + xx] != BLOXY_WALL) continue;
                    const float qx = clampf(px, (float)xx, (float)xx + 1.0f);
                    const float qy = clampf(py, (float)yy, (float)yy + 1.0f);
                    float dx = px - qx, dy = py - qy;
                    const float d2 = dx * dx + dy * dy;
                    if (d2 >= R * R) continue;
                    float nx, ny, pen;
                    if (d2 > 1e-10f) {
                        const float d = sqrtf(d2);
                        nx = dx / d; ny = dy / d; pen = R - d;
                    } else {  // centre inside the tile: leave through the nearest face
                        const float fx = px - (float)xx, fy = py - (float)yy;
                        const float l = fx, r = 1.0f - fx, b = fy, t = 1.0f - fy;
                        const float mn = fminf(fminf(l, r), fminf(b, t));
                        nx = mn == l ? -1.0f : (mn == r ? 1.0f : 0.0f);
                        ny = nx != 0.0f ? 0.0f : (mn == b ? -1.0f : 1.0f);
                        pen = mn + R;
                    }
                    px += nx * pen;
                    py += ny * pen;
                    const float vn = vx * nx + vy * ny;
                    if (vn < 0.0f) {
                        impact = fmaxf(impact, -vn);
                        const float vtx = vx - vn * nx, vty = vy - vn * ny;
                        const float keep = 1.0f - fp.wall_friction;
                        vx = vtx * keep - fp.wall_restitution * vn * nx;
                        vy = vty * keep - fp.wall_restitution * vn * ny;
                    }
                }
            }
        }
        if (impact > 0.0f) {
            reward -= fp.r_wall * impact;
            ++n_wall;
            ++lap_walls;
        }

        // ---- progress -------------------------------------------------------------------------
        int nx_t = (int)px, ny_t = (int)py;
        nx_t = nx_t < 0 ? 0 : (nx_t >= G ? G - 1 : nx_t);
        ny_t = ny_t < 0 ? 0 : (ny_t >= G ? G - 1 : ny_t);
        const bool on_shortcut = tiles[(size_t)ny_t * G + nx_t] == BLOXY_SHORTCUT;
        float s_new = track_s;
        bool located = false;
        if (on_shortcut) {
            const float* sc = p.shortcuts + (size_t)slot * BLOXY_KSC * BLOXY_NSC;
            float best = 1e30f, best_t = 0.0f;
            int best_j = -1;
            for (int j = 0; j < BLOXY_KSC; ++j) {
                const float* q = sc + j * BLOXY_NSC;
                if (q[5] <= 0.0f) continue;
                const float ex = q[2] - q[0], ey = q[3] - q[1];
                const float t = clampf(((px - q[0]) * ex + (py - q[1]) * ey) / fmaxf(ex * ex + ey * ey, 1e-9f), 0.0f, 1.0f);
                const float dx = px - (q[0] + t * ex), dy = py - (q[1] + t * ey);
                const float d2 = dx * dx + dy * dy;
                if (d2 < best) { best = d2; best_t = t; best_j = j; }
            }
            if (best_j >= 0) {
                const float* q = sc + best_j * BLOXY_NSC;
                s_new = fmodf(q[4] + best_t * q[5], len);
                cl_idx = (int)(s_new / ds + 0.5f) % M;
                if (sc_side == 0) sc_side = best_t < 0.5f ? 1 : 2;  // which end we came in by
                else if (sc_side == 1 && best_t > 0.9f) { ++n_shortcut; sc_side = 3; }
                located = true;
            }
        } else {
            sc_side = 0;
        }
        if (!located) {
            int best_j = cl_idx;
            float best = 1e30f;
            for (int o = -3; o <= 5; ++o) {
                const int j = ((cl_idx + o) % M + M) % M;
                const float dx = px - cl[2 * j], dy = py - cl[2 * j + 1];
                const float d2 = dx * dx + dy * dy;
                if (d2 < best) { best = d2; best_j = j; }
            }
            cl_idx = best_j;
            const int j1 = (best_j + 1) % M;
            const float ex = cl[2 * j1] - cl[2 * best_j], ey = cl[2 * j1 + 1] - cl[2 * best_j + 1];
            const float t = clampf(((px - cl[2 * best_j]) * ex + (py - cl[2 * best_j + 1]) * ey) / fmaxf(ex * ex + ey * ey, 1e-9f),
                                   -0.6f, 0.6f);
            s_new = (best_j + t) * ds;
            if (s_new < 0.0f) s_new += len;
        }
        const float dprog = wrap_len(s_new - track_s, len);
        track_s = s_new;
        lap_prog = fmaxf(lap_prog + dprog, -len);
        reward += fp.r_progress * dprog - fp.r_time;

        ++step_count;
        ++ep_len;
        ++lap_steps;
        ++stuck;

        // ---- checkpoints and laps ----------------------------------------------------------------
        if (lap_prog >= len) {
            const float lap_time = lap_steps * dt;
            last_ms = (int)(lap_time * 1000.0f + 0.5f);
            if (best_ms == 0 || last_ms < best_ms) best_ms = last_ms;
            reward += fp.r_lap * (len / fp.v_ref) / lap_time;
            if (lap_walls == 0) { reward += fp.r_clean; ++n_clean; }
            ++laps;
            lap_prog -= len;
            lap_steps = 0;
            lap_walls = 0;
            coin_mask = 0;
            cp = 0;
            stuck = 0;
        }
        const int cp_now = (int)(fmaxf(lap_prog, 0.0f) * ip.ncp / len);
        if (cp_now > cp) { cp = cp_now; stuck = 0; }

        if (stuck >= ip.stuck_limit) done |= BLOXY_DONE_STUCK;
        if (step_count >= ip.max_steps) done |= BLOXY_DONE_TIME;
    }

    ep_return += reward;
    p.reward[i] = reward;
    p.done[i] = done;

    if (done) {
        float* info = p.info + (size_t)i * BLOXY_NINFO;
        info[BLOXY_INFO_ep_return] = ep_return;
        info[BLOXY_INFO_ep_len] = (float)ep_len;
        info[BLOXY_INFO_laps] = (float)laps;
        info[BLOXY_INFO_best_lap_s] = best_ms * 0.001f;
        info[BLOXY_INFO_track_slot] = (float)slot;
        info[BLOXY_INFO_done_flag] = (float)done;
        info[BLOXY_INFO_n_wall] = (float)n_wall;
        info[BLOXY_INFO_n_boost] = (float)n_boost;
        info[BLOXY_INFO_n_drift] = (float)n_drift;
        info[BLOXY_INFO_n_coin] = (float)n_coin;
        info[BLOXY_INFO_n_shortcut] = (float)n_shortcut;
        info[BLOXY_INFO_n_clean] = (float)n_clean;
        SI(episode) = episode;
        reset_env(i, ip, p, false);
    } else {
        SF(pos_x) = px; SF(pos_y) = py; SF(vel_x) = vx; SF(vel_y) = vy;
        SF(heading) = h; SF(ang_vel) = w; SF(drift_charge) = charge;
        SF(track_s) = track_s; SF(lap_prog) = lap_prog; SF(ep_return) = ep_return;
        SI(checkpoint_idx) = cp; SI(step_count) = step_count; SI(best_lap_ms) = best_ms;
        SI(last_lap_ms) = last_ms; SI(cl_idx) = cl_idx; SI(lap_steps) = lap_steps;
        SI(stuck_steps) = stuck; SI(lap_count) = laps; SI(boost_cd) = boost_cd;
        SI(ep_len) = ep_len; SI(lap_wall_hits) = lap_walls; SI(coin_mask) = coin_mask;
        SI(sc_side) = sc_side;
        SI(n_wall) = n_wall; SI(n_boost) = n_boost; SI(n_drift) = n_drift; SI(n_coin) = n_coin;
        SI(n_shortcut) = n_shortcut; SI(n_clean) = n_clean;
    }
    write_aux(i, ip, fp, p);
}

}  // namespace

int bloxy_launch_reset(const BloxyIParams& ip, const BloxyFParams& fp, const BloxyEnvPtrs& p, int stagger) {
    if (ip.n <= 0) return 0;
    const int block = 128;
    reset_kernel<<<(ip.n + block - 1) / block, block>>>(ip, fp, p, stagger);
    return (int)cudaGetLastError();
}

int bloxy_launch_step(const BloxyIParams& ip, const BloxyFParams& fp, const BloxyEnvPtrs& p, int repeat) {
    if (ip.n <= 0 || repeat <= 0) return 0;
    const int block = 128;
    step_kernel<<<(ip.n + block - 1) / block, block>>>(ip, fp, p, repeat);
    return (int)cudaGetLastError();
}

void bloxy_philox_host(const uint32_t ctr[4], const uint32_t key[2], uint32_t out[4]) {
    philox4x32(ctr[0], ctr[1], ctr[2], ctr[3], key[0], key[1], out);
}
