// SPDX-License-Identifier: AGPL-3.0-only
// Raster2D against closed-form answers: coverage of rectangles with fractional sides, source-over, planes,
// gradients and tiles. Skips (exit 0 with a message) when no usable GPU exists.
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "vkc/context.hh"
#include "vkc/raster.hh"

using vkc::blocks::RasterEdge;
using vkc::blocks::RasterPaint;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("%s:%d FAILED: %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

static void rect(std::vector<RasterEdge>& e, float x0, float y0, float x1, float y1) {   // per-row vertical pieces
    for (int y = (int)y0; y < y1; ++y) {
        const float a = y0 > y ? y0 : (float)y, b = y1 < y + 1 ? y1 : (float)(y + 1);
        e.push_back({x0, b, x0, a});
        e.push_back({x1, a, x1, b});
    }
}

int main() {
    auto ctx = vkc::Context::create();
    if (!ctx) { std::printf("SKIP: %s\n", ctx.status().message.c_str()); return 0; }
    auto dev = ctx.value()->create_device({});
    if (!dev) { std::printf("SKIP: %s\n", dev.status().message.c_str()); return 0; }
    auto made = vkc::blocks::Raster2D::create(*dev.value());
    if (!made) { std::printf("FAILED: %s\n", made.status().message.c_str()); return 1; }
    auto& r = *made.value();

    const int root = r.surface(16, 8, 0).value();
    std::vector<RasterEdge> e;
    rect(e, 2.5f, 2.0f, 5.5f, 3.25f);
    RasterPaint white;
    white.solid = 0xFFFFFFFFu;
    CHECK(r.fill(root, 0, 0, 16, 8, e.data(), e.size(), white, 0, 0).ok());
    std::vector<std::uint32_t> px(16 * 8);
    CHECK(r.read(root, px.data()).ok());
    auto a = [&](int x, int y) { return (int)(px[y * 16 + x] >> 24); };
    CHECK(a(2, 2) == 128 && a(3, 2) == 255 && a(5, 2) == 128 && a(3, 3) == 64 && a(2, 3) == 32 && a(6, 2) == 0 && a(3, 4) == 0);

    // source over: half-transparent red on opaque blue, then a layer through a coverage plane
    r.reset();
    const int base = r.surface(4, 4, 0xFFFF0000u).value();
    e.clear();
    rect(e, 0, 0, 4, 4);
    RasterPaint red;
    red.solid = 0x80000080u;
    CHECK(r.fill(base, 0, 0, 4, 4, e.data(), e.size(), red, 0, 0).ok());
    const int layer = r.surface(2, 1, 0xFF00FF00u).value();
    const std::uint8_t plane[2] = {255, 0};
    CHECK(r.blend(layer, base, 1, 2, 255, plane).ok());
    px.assign(16, 0);
    CHECK(r.read(base, px.data()).ok());
    CHECK(px[0] == 0xFF7F0080u);
    CHECK(px[2 * 4 + 1] == 0xFF00FF00u && px[2 * 4 + 2] == 0xFF7F0080u);

    // linear gradient over 4 pixels with a two-entry table, and a wrapping tile
    r.reset();
    const int g = r.surface(4, 2, 0).value();
    e.clear();
    rect(e, 0, 0, 4, 1);
    const std::uint32_t lut[2] = {0xFF000000u, 0xFFFFFFFFu};
    RasterPaint lin;
    lin.kind = RasterPaint::Kind::Linear;
    lin.lut = lut;
    lin.lut_size = 2;
    lin.params[2] = 4;
    CHECK(r.fill(g, 0, 0, 4, 1, e.data(), e.size(), lin, 0, 0).ok());
    const std::uint32_t tile[2] = {0xFF0000FFu, 0xFF00FF00u};
    RasterPaint t;
    t.kind = RasterPaint::Kind::Tile;
    t.tile = tile;
    t.tile_width = 2;
    t.tile_height = 1;
    CHECK(r.fill(g, 0, 1, 4, 1, e.data(), e.size(), t, 0, 0).ok());
    px.assign(8, 0);
    CHECK(r.read(g, px.data()).ok());
    CHECK(px[0] == 0xFF000000u && px[1] == 0xFF000000u && px[2] == 0xFFFFFFFFu && px[3] == 0xFFFFFFFFu);
    CHECK(px[4] == 0xFF0000FFu && px[5] == 0xFF00FF00u && px[6] == 0xFF0000FFu);

    CHECK(!r.fill(g, 3, 0, 4, 1, e.data(), e.size(), white, 0, 0).ok());
    std::printf(fails ? "%d failures\n" : "ok\n", fails);
    return fails ? 1 : 0;
}
