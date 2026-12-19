// Fused isometric observation rasterizer: one CUDA thread per output pixel (SPEC 4.3).
//
// Output: (n, 4, H, W) uint8, planar. Channels 0-2 are an isometric view centred on the
// kart; channel 3 is the tactical mask.
//
// Camera: orthographic, 30 degrees above the ground. With ego = 1 the view is turned so
// the kart always drives up the screen (and sits below the centre, to see further
// ahead); with ego = 0 the camera is fixed at 45 degrees like the broadcast view.
//
// For each pixel the view ray is followed from the top of the wall layer down to the
// ground: a wall under the ray's entry point shows its top face, a wall met on the way
// down shows its camera-facing side, otherwise the ground tile is drawn. That is a
// handful of tile lookups per pixel and no per-tile sprite memory.
//
// Tactical mask (channel 3): 0 wall, 24 off-road, road = 128 + 6 per tile of lap
// distance ahead of the kart (so it brightens in the direction to drive), 255 on boost
// pads and coins that are still there.
#include <cuda_runtime.h>

#include <cmath>

#include "bloxy.h"

namespace {

struct Rgb { uint8_t r, g, b; };

// Voxel-look palette (art/blender/palette.py), top faces.
__device__ __forceinline__ Rgb tile_rgb(uint8_t t, int tx, int ty, float fx, float fy) {
    const bool alt = ((tx + ty) & 1) != 0;
    switch (t) {
        case BLOXY_GRASS:    return alt ? Rgb{99, 171, 68} : Rgb{109, 182, 74};
        case BLOXY_ASPHALT:  return Rgb{75, 78, 89};
        case BLOXY_CURB:     return alt ? Rgb{241, 236, 224} : Rgb{216, 64, 44};
        case BLOXY_WALL:     return alt ? Rgb{207, 203, 192} : Rgb{233, 228, 214};
        case BLOXY_BOOST:    return Rgb{255, 210, 63};
        case BLOXY_GATE:     return Rgb{120, 124, 138};
        case BLOXY_START:    return (((int)(fx * 2.0f) + (int)(fy * 2.0f)) & 1) ? Rgb{244, 241, 232} : Rgb{37, 39, 46};
        case BLOXY_SHORTCUT: return alt ? Rgb{169, 123, 75} : Rgb{185, 138, 86};
        case BLOXY_COIN:     return Rgb{75, 78, 89};
        default:             return Rgb{255, 0, 255};
    }
}

__device__ __forceinline__ Rgb scale(Rgb c, float k) {
    return Rgb{(uint8_t)(c.r * k), (uint8_t)(c.g * k), (uint8_t)(c.b * k)};
}

__device__ __forceinline__ uint8_t tile_at(const uint8_t* tiles, int G, float x, float y, int* tx, int* ty) {
    const int ix = (int)floorf(x), iy = (int)floorf(y);
    *tx = ix;
    *ty = iy;
    if (ix < 0 || iy < 0 || ix >= G || iy >= G) return 255;  // outside the map
    return tiles[(size_t)iy * G + ix];
}

const float WALL_H = 0.625f;  // wall block height, tiles
const float KART_H = 0.40f;
const float KART_HALF_L = 0.62f, KART_HALF_W = 0.40f;  // drawn a little large so it reads at 64 px
const float COS_PITCH = 0.8660254f;  // screen-up per unit height (30 degree camera)
const float SIN_PITCH = 0.5f;        // screen-up per unit of ground depth

__global__ void raster_kernel(BloxyIParams ip, BloxyEnvPtrs p, const uint8_t* seg, uint8_t* obs,
                              int W, int H, int ego, float ppt, float car_row) {
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    const long long per_env = (long long)W * H;
    if (idx >= per_env * ip.n) return;
    const int i = (int)(idx / per_env);
    const int v = (int)((idx % per_env) / W), u = (int)(idx % W);
    const size_t n = (size_t)ip.n;
    const int G = ip.grid, M = ip.m;

    const float px = p.sf[(size_t)BLOXY_SF_pos_x * n + i], py = p.sf[(size_t)BLOXY_SF_pos_y * n + i];
    const float heading = p.sf[(size_t)BLOXY_SF_heading * n + i];
    const int slot = p.si[(size_t)BLOXY_SI_track_slot * n + i];
    const int cl_idx = p.si[(size_t)BLOXY_SI_cl_idx * n + i];
    const int coin_mask = p.si[(size_t)BLOXY_SI_coin_mask * n + i];
    const uint8_t* tiles = p.tiles + (size_t)slot * G * G;

    // Ground axes of the view: d points up the screen, r to the right.
    const float view = ego ? heading : 0.7853982f + 1.5707963f;
    const float dx = cosf(view), dy = sinf(view);
    const float rx = dy, ry = -dx;

    // Screen position of this pixel relative to the kart, in tiles.
    const float sx = (u + 0.5f - 0.5f * W) / ppt;
    const float sy = (car_row - (v + 0.5f)) / ppt;

    // Ground depth b where the ray is at height z: sy = SIN_PITCH * b + COS_PITCH * z.
    const float b_top = (sy - COS_PITCH * WALL_H) / SIN_PITCH;
    const float b_gnd = sy / SIN_PITCH;

    Rgb col;
    uint8_t mask = 0;
    int tx, ty;
    bool hit = false;

    // The kart (drawn first: it is never behind a wall from this camera unless hidden).
    {
        const float bk = (sy - COS_PITCH * KART_H) / SIN_PITCH;
        // Offsets in the kart's own frame (forward, left).
        const float wx = sx * rx + bk * dx, wy = sx * ry + bk * dy;
        const float ch = cosf(heading), sh = sinf(heading);
        const float f = wx * ch + wy * sh, l = -wx * sh + wy * ch;
        if (fabsf(f) < KART_HALF_L && fabsf(l) < KART_HALF_W) {
            col = f > 0.15f ? Rgb{255, 255, 255} : Rgb{28, 200, 255};  // white nose shows the heading
            hit = true;
        }
    }

    // Walls: top face, then the camera-facing side.
    if (!hit) {
        uint8_t t = tile_at(tiles, G, px + sx * rx + b_top * dx, py + sx * ry + b_top * dy, &tx, &ty);
        if (t == BLOXY_WALL) {
            col = tile_rgb(t, tx, ty, 0.0f, 0.0f);
            hit = true;
        } else {
            for (int k = 1; k <= 4 && !hit; ++k) {
                const float b = b_top + (b_gnd - b_top) * (k * 0.25f);
                t = tile_at(tiles, G, px + sx * rx + b * dx, py + sx * ry + b * dy, &tx, &ty);
                if (t == BLOXY_WALL) {
                    col = scale(tile_rgb(t, tx, ty, 0.0f, 0.0f), 0.62f);
                    hit = true;
                }
            }
        }
    }

    // Ground.
    const float gx = px + sx * rx + b_gnd * dx, gy = py + sx * ry + b_gnd * dy;
    const uint8_t gt = tile_at(tiles, G, gx, gy, &tx, &ty);
    if (!hit) {
        if (gt == 255) {
            col = Rgb{188, 217, 242};  // sky beyond the island
        } else {
            col = tile_rgb(gt, tx, ty, gx - tx, gy - ty);
            if (gt == BLOXY_COIN) {
                const float* coins = p.coins + (size_t)slot * BLOXY_KCOIN * 2;
                for (int j = 0; j < BLOXY_KCOIN; ++j) {
                    if ((int)coins[2 * j] == tx && (int)coins[2 * j + 1] == ty) {
                        const float cx = gx - coins[2 * j], cy = gy - coins[2 * j + 1];
                        if (!(coin_mask >> j & 1) && cx * cx + cy * cy < 0.12f) col = Rgb{255, 203, 46};
                        break;
                    }
                }
            }
            // A wall block one tile toward the sun shades the ground.
            int qx, qy;
            if (tile_at(tiles, G, gx + 0.75f, gy - 0.55f, &qx, &qy) == BLOXY_WALL) col = scale(col, 0.72f);
        }
    }

    // Tactical mask, from the ground tile under the pixel (walls included via their base).
    if (gt == 255 || gt == BLOXY_WALL) {
        mask = 0;
    } else if (gt == BLOXY_GRASS) {
        mask = 24;
    } else if (gt == BLOXY_BOOST) {
        mask = 255;
    } else {
        int ahead = (int)seg[(size_t)slot * G * G + (size_t)ty * G + tx] - cl_idx;
        if (ahead > M / 2) ahead -= M;
        else if (ahead < -M / 2) ahead += M;
        const float tiles_ahead = ahead * (p.tlen[slot] / M);
        float m = 128.0f + 6.0f * tiles_ahead;
        m = m < 40.0f ? 40.0f : (m > 230.0f ? 230.0f : m);
        mask = (uint8_t)m;
        if (gt == BLOXY_COIN) {
            const float* coins = p.coins + (size_t)slot * BLOXY_KCOIN * 2;
            for (int j = 0; j < BLOXY_KCOIN; ++j)
                if ((int)coins[2 * j] == tx && (int)coins[2 * j + 1] == ty && !(coin_mask >> j & 1)) mask = 255;
        }
    }

    uint8_t* o = obs + (size_t)i * 4 * per_env + (size_t)v * W + u;
    o[0] = col.r;
    o[per_env] = col.g;
    o[2 * per_env] = col.b;
    o[3 * per_env] = mask;
}

}  // namespace

int bloxy_launch_raster(const BloxyIParams& ip, const BloxyEnvPtrs& p, const uint8_t* seg, uint8_t* obs,
                        int width, int height, int ego, float ppt, float car_row) {
    if (ip.n <= 0) return 0;
    const long long total = (long long)ip.n * width * height;
    const int block = 256;
    raster_kernel<<<(unsigned)((total + block - 1) / block), block>>>(ip, p, seg, obs, width, height, ego, ppt, car_row);
    return (int)cudaGetLastError();
}
