// Shared declarations between the CUDA kernels (.cu) and the C ABI (binding.cpp).
//
// Every launcher takes raw device pointers into memory that PyTorch owns, runs on
// the default CUDA stream (the one PyTorch uses), and returns a cudaError_t as int
// (0 = success). Nothing here allocates or copies: the tensors are edited in place.
#pragma once

#include <cstdint>

// ---- tile vocabulary (SPEC 4.1, plus 7 and 8) -----------------------------------------
enum BloxyTile : uint8_t {
    BLOXY_GRASS = 0, BLOXY_ASPHALT = 1, BLOXY_CURB = 2, BLOXY_WALL = 3,
    BLOXY_BOOST = 4, BLOXY_GATE = 5, BLOXY_START = 6,
    BLOXY_SHORTCUT = 7,  // dirt cut-through between two parts of the lap
    BLOXY_COIN = 8,      // asphalt with a pickup on it
};

// ---- parameter and state tables ------------------------------------------------------
// One X-macro list per table is the single source of truth: the structs, the default
// values and the name lists that Python reads (bloxy_names) all come from these.
// Units: tiles, seconds, radians.

// Integer parameters.
#define BLOXY_IPARAMS(X) \
    X(n)              /* environments */ \
    X(grid)           /* tile map is grid x grid */ \
    X(m)              /* centreline points per track (equal arc length) */ \
    X(ncp)            /* checkpoint gates per lap */ \
    X(bank)           /* tracks in the bank */ \
    X(max_steps)      /* episode is cut after this many steps */ \
    X(stuck_limit)    /* respawn after this many steps without a new checkpoint */ \
    X(boost_cooldown) /* steps before a boost pad can fire again */ \
    X(random_start)   /* 1: spawn at a random gate, 0: at the start line */ \
    X(seed_lo) X(seed_hi)

// Float parameters with their defaults.
#define BLOXY_FPARAMS(X) \
    X(dt, 1.0f / 30.0f) \
    X(radius, 0.40f)         /* kart collision circle */ \
    X(accel, 9.0f)           /* thrust at rest; tapers to 0 at vmax */ \
    X(vmax, 11.0f) \
    X(brake, 10.0f)          /* drift-brake with the wheel straight */ \
    X(roll, 1.0f)            /* constant deceleration off throttle */ \
    X(drag, 0.3f)            /* linear drag off throttle, 1/s */ \
    X(overspeed, 1.6f)       /* extra drag on speed above vmax, 1/s */ \
    X(grass_drag, 1.2f)      /* extra linear drag on grass, 1/s */ \
    X(dirt_drag, 1.6f)       /* extra linear drag on a shortcut, 1/s */ \
    X(grip, 10.0f)           /* rate the velocity swings round to the heading, 1/s */ \
    X(grip_curb, 13.0f) \
    X(grip_grass, 5.0f) \
    X(grip_dirt, 6.0f) \
    X(grip_drift, 4.5f) \
    X(scrub, 1.0f)           /* speed loss per second per unit sin(slip) */ \
    X(scrub_drift, 0.35f) \
    X(turn_rate, 2.6f)       /* yaw rate at full steer, rad/s */ \
    X(turn_low, 0.3f)        /* share of the yaw rate available at standstill */ \
    X(v_turn, 3.0f)          /* speed at which full yaw rate is reached */ \
    X(yaw_resp, 12.0f)       /* how fast yaw rate follows the stick, 1/s */ \
    X(drift_turn, 1.5f)      /* yaw rate multiplier while drifting */ \
    X(drift_min_speed, 4.0f) \
    X(drift_charge_rate, 0.9f) /* charge per second of drifting (full = 1, 3 tiers) */ \
    X(drift_boost, 4.5f)     /* speed added on release at the top tier */ \
    X(boost_impulse, 6.0f)   /* speed added by a boost pad */ \
    X(wall_restitution, 0.3f) \
    X(wall_friction, 0.25f)  /* share of sliding speed lost per wall contact */ \
    X(r_progress, 1.0f)      /* reward per tile of lap progress (a shortcut pays its full gain) */ \
    X(r_time, 0.02f)         /* penalty per step */ \
    X(r_curb, 0.01f)         /* per step on a curb at more than half vmax */ \
    X(r_boost, 0.5f)         /* per boost pad taken */ \
    X(r_drift, 0.3f)         /* per drift-boost tier paid out */ \
    X(r_coin, 0.5f)          /* per coin */ \
    X(r_wall, 0.05f)         /* penalty per unit of wall impact speed */ \
    X(r_lap, 20.0f)          /* lap bonus = r_lap * reference lap time / lap time */ \
    X(r_clean, 5.0f)         /* extra for a lap without wall contact */ \
    X(v_ref, 9.0f)           /* reference lap time = track length / v_ref */

// Per-environment float state, stored as rows of an (NSF, n) float32 tensor.
#define BLOXY_SF(X) \
    X(pos_x) X(pos_y) X(vel_x) X(vel_y) X(heading) X(ang_vel) X(drift_charge) \
    X(track_s)   /* position along the centreline, 0 .. track length */ \
    X(lap_prog)  /* distance covered in the current lap */ \
    X(ep_return)

// Per-environment int state, stored as rows of an (NSI, n) int32 tensor.
#define BLOXY_SI(X) \
    X(checkpoint_idx) X(step_count) X(best_lap_ms) X(last_lap_ms) X(track_slot) \
    X(cl_idx) X(spawn_idx) X(lap_steps) X(stuck_steps) X(lap_count) X(boost_cd) \
    X(episode) X(ep_len) X(lap_wall_hits) X(coin_mask) X(sc_side) \
    /* per-episode event counters (the broadcast's points come from these) */ \
    X(n_wall) X(n_boost) X(n_drift) X(n_coin) X(n_shortcut) X(n_clean)

// Episode summary, one (n, NINFO) float row per env, written when the episode ends.
#define BLOXY_INFO(X) \
    X(ep_return) X(ep_len) X(laps) X(best_lap_s) X(track_slot) X(done_flag) \
    X(n_wall) X(n_boost) X(n_drift) X(n_coin) X(n_shortcut) X(n_clean)

struct BloxyIParams {
#define X(name) int32_t name;
    BLOXY_IPARAMS(X)
#undef X
};
struct BloxyFParams {
#define X(name, def) float name;
    BLOXY_FPARAMS(X)
#undef X
};
enum BloxySF : int {
#define X(name) BLOXY_SF_##name,
    BLOXY_SF(X)
#undef X
    BLOXY_NSF
};
enum BloxySI : int {
#define X(name) BLOXY_SI_##name,
    BLOXY_SI(X)
#undef X
    BLOXY_NSI
};

enum BloxyInfo : int {
#define X(name) BLOXY_INFO_##name,
    BLOXY_INFO(X)
#undef X
    BLOXY_NINFO
};

enum {
    BLOXY_NAUX = 6,   // policy side inputs (SPEC 5.1)
    BLOXY_KSC = 4,    // shortcut slots per track
    BLOXY_NSC = 6,    // floats per shortcut: ax, ay, bx, by, s at a, lap distance gained
    BLOXY_KCOIN = 16, // coin slots per track
};
enum { BLOXY_DONE_STUCK = 1, BLOXY_DONE_TIME = 2 };

// Device pointers for one batch of environments (all memory owned by PyTorch).
struct BloxyEnvPtrs {
    const uint8_t* tiles;    // (bank, grid, grid) tile ids, [slot][y][x]
    const float* cl;         // (bank, m, 2) centreline points
    const float* tlen;       // (bank,) track length
    const float* shortcuts;  // (bank, KSC, NSC); gain <= 0 marks an unused slot
    const float* coins;      // (bank, KCOIN, 2) positions; x < 0 marks an unused slot
    float* sf;               // (NSF, n)
    int32_t* si;             // (NSI, n)
    const int64_t* actions;  // (n,) 0..8, or null: uniform random actions in the kernel
    float* reward;           // (n,) summed over the repeated steps
    uint8_t* done;           // (n,) BLOXY_DONE_* bits; the env is already reset
    float* aux;              // (n, NAUX) for the state after the step
    float* info;             // (n, NINFO) written when done
};

// hello.cu
int bloxy_launch_hello_axpb(float* x, int64_t n, float a, float b);

// physics.cu
int bloxy_launch_reset(const BloxyIParams& ip, const BloxyFParams& fp, const BloxyEnvPtrs& p, int stagger);
int bloxy_launch_step(const BloxyIParams& ip, const BloxyFParams& fp, const BloxyEnvPtrs& p, int repeat);
void bloxy_philox_host(const uint32_t ctr[4], const uint32_t key[2], uint32_t out[4]);

// iso_raster.cu: obs is (n, 4, height, width) uint8; seg is (bank, grid, grid) uint8
int bloxy_launch_raster(const BloxyIParams& ip, const BloxyEnvPtrs& p, const uint8_t* seg, uint8_t* obs,
                        int width, int height, int ego, float ppt, float car_row);

// util (hello.cu)
int bloxy_cuda_sync();
int bloxy_cuda_wait(int poll_us);
const char* bloxy_cuda_error_string(int code);
