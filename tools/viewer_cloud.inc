/* viewer_cloud.inc - included by viper_viewer.c after viewer_fx.inc: the cloud dive.  The density of the volumetric deck
 * is evaluated on the CPU at the camera (the same functions as CLOUD_FS), and drives mist streaks past the screen edges,
 * airframe turbulence and a swell of wind noise. */

static float cl_fract(float x) { return x - floorf(x); }
static float cl_hash(float x, float y, float z) {
    x = cl_fract(x * .1031f); y = cl_fract(y * .1031f); z = cl_fract(z * .1031f);
    float d = x * (z + 31.32f) + y * (y + 31.32f) + z * (x + 31.32f);
    x += d; y += d; z += d;
    return cl_fract((x + y) * z);
}
static float cl_noise(float x, float y, float z) {
    float ix = floorf(x), iy = floorf(y), iz = floorf(z), fx = x - ix, fy = y - iy, fz = z - iz;
    fx = fx * fx * (3 - 2 * fx); fy = fy * fy * (3 - 2 * fy); fz = fz * fz * (3 - 2 * fz);
    float v[8];
    for (int j = 0; j < 8; j++) v[j] = cl_hash(ix + (j & 1), iy + ((j >> 1) & 1), iz + ((j >> 2) & 1));
    float a = v[0] + (v[1] - v[0]) * fx, b = v[2] + (v[3] - v[2]) * fx, c = v[4] + (v[5] - v[4]) * fx, d = v[6] + (v[7] - v[6]) * fx;
    float e = a + (b - a) * fy, f = c + (d - c) * fy;
    return e + (f - e) * fz;
}
static float cl_cell(float x, float y, float z) {
    float ix = floorf(x), iy = floorf(y), iz = floorf(z), fx = x - ix, fy = y - iy, fz = z - iz, best = 1.0f;
    for (int j = 0; j < 8; j++) {
        float ox = (float)(j & 1) - (fx <= .5f), oy = (float)((j >> 1) & 1) - (fy <= .5f), oz = (float)((j >> 2) & 1) - (fz <= .5f);
        float kx = ix + ox, ky = iy + oy, kz = iz + oz;
        float vx = ox + .2f + .6f * cl_hash(kx, ky, kz) - fx, vy = oy + .2f + .6f * cl_hash(kx + 19, ky + 19, kz + 19) - fy;
        float vz = oz + .2f + .6f * cl_hash(kx + 37, ky + 37, kz + 37) - fz;
        best = fminf(best, vx * vx + vy * vy + vz * vz);
    }
    return sqrtf(best);
}
static float cl_perlin(float x, float y, float z) {
    float ix = floorf(x), iy = floorf(y), iz = floorf(z), f[3] = { x - ix, y - iy, z - iz }, s[3], v = 0;
    for (int a = 0; a < 3; a++) s[a] = f[a] * f[a] * f[a] * (f[a] * (f[a] * 6 - 15) + 10);
    for (int j = 0; j < 8; j++) {
        int k[3] = { j & 1, (j >> 1) & 1, (j >> 2) & 1 };
        float h = cl_hash(ix + k[0], iy + k[1], iz + k[2]);
        float gx = cl_fract(h) * 2 - 1, gy = cl_fract(h * 7.31f) * 2 - 1, gz = cl_fract(h * 19.17f) * 2 - 1;
        float w = (k[0] ? s[0] : 1 - s[0]) * (k[1] ? s[1] : 1 - s[1]) * (k[2] ? s[2] : 1 - s[2]);
        v += w * (gx * (f[0] - k[0]) + gy * (f[1] - k[1]) + gz * (f[2] - k[2]));
    }
    return v;
}
static float cl_smooth(float a, float b, float x) { float t = vclampf((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); }

static float cloud_density_at(Vector3 p, float time) {
    const float R = 6371000.0f;
    float len = sqrtf(p.x * p.x + (p.y + R) * (p.y + R) + p.z * p.z);
    float alt = (2.0f * R * p.y + p.x * p.x + p.y * p.y + p.z * p.z) / (len + R);
    if (g_cloud_base <= 0.0f) return 0;
    float h = (alt - g_cloud_base) / g_cloud_thick;
    if (h <= 0 || h >= 1) return 0;
    float qx = p.x * .00032f + time * .003f, qy = p.y * .00032f, qz = p.z * .00032f + time * .001f;
    float wx = qx * .47f, wy = qz * .47f, wz = 2.0f, weather = 0, amp = .55f;
    for (int i = 0; i < 3; i++) { weather += amp * cl_noise(wx, wy, wz); wx = wx * 2.03f + 17.1f; wy = wy * 2.03f + 9.2f; wz = wz * 2.03f + 13.7f; amp *= .48f; }
    float profile = cl_smooth(0, .09f, h) * (1 - cl_smooth(.50f, 1, h));
    float d = profile * cl_smooth(.541f, .741f, weather * .72f + cl_noise(qx * 1.7f, qy * 1.7f, qz * 1.7f) * .31f +
                                  cl_noise(qx * 4.3f + 7, qy * 4.3f + 7, qz * 4.3f + 7) * .14f);
    if (d < .055f) return 0;
    float x = p.x * .0015f + time * .014f, y = p.y * .0015f, z = p.z * .0015f;
    float billows = cl_perlin(x * .63f, y * .63f, z * .63f) * .36f + (1 - cl_cell(x * .58f, y * .58f, z * .58f)) * .24f;
    float erosion = cl_cell(x * 2, y * 2, z * 2) * .16f + cl_cell(x * 5.1f, y * 5.1f, z * 5.1f) * (.08f + .12f * h);
    return cl_smooth(.08f, .53f, d + billows - erosion);
}

#define NSTREAK 96
static struct { float angle, r, speed, len, bright; } streaks[NSTREAK];
static float g_cloud_speed = 1.0f;

static void cloud_update(float dt, Camera3D cam) {
    float raw = fx_ready ? cloud_density_at(cam.position, fx_time) : 0.0f;
    float want = vclampf(raw * 1.5f, 0, 1);
    g_cloud_density += (want - g_cloud_density) * (1.0f - expf(-dt / (want > g_cloud_density ? 0.12f : 0.35f)));
    for (int i = 0; i < NSTREAK; i++) {
        if (streaks[i].speed <= 0 || streaks[i].r > 1.12f) {
            int first = streaks[i].speed <= 0;
            streaks[i].angle = frnd(0, 6.2831853f); streaks[i].r = first ? frnd(.35f, 1.05f) : frnd(.34f, .62f);
            streaks[i].speed = frnd(1.2f, 2.8f); streaks[i].len = frnd(.10f, .26f); streaks[i].bright = frnd(.35f, 1.0f);
        }
        streaks[i].r += dt * streaks[i].speed * g_cloud_speed * (streaks[i].r * .85f);
    }
}

static void cloud_overlay(void) {
    float d = g_cloud_density;
    if (d < 0.02f) return;
    int W = GetScreenWidth(), H = GetScreenHeight();
    float half = .5f * sqrtf((float)W * W + (float)H * H);
    unsigned char veil = (unsigned char)(105 * d);
    Color edge = { 214, 226, 238, veil }, none = { 214, 226, 238, 0 };
    DrawRectangle(0, 0, W, H, (Color){ 206, 219, 234, (unsigned char)(30 * d) });
    DrawRectangleGradientH(0, 0, W / 4, H, edge, none); DrawRectangleGradientH(W - W / 4, 0, W / 4, H, none, edge);
    DrawRectangleGradientV(0, 0, W, H / 4, edge, none); DrawRectangleGradientV(0, H - H / 4, W, H / 4, none, edge);
    /* each streak is a soft sliver: clear at both ends, strongest in the middle */
    rlBegin(RL_TRIANGLES);
    for (int i = 0; i < NSTREAK; i++) {
        float r = streaks[i].r, c = cosf(streaks[i].angle), s = sinf(streaks[i].angle);
        float ramp = vclampf((r - .34f) / .3f, 0, 1);
        int shade_ = i % 3 == 0;                                       /* some darker wisps so they read against white cloud */
        unsigned char a = (unsigned char)((shade_ ? 105 : 190) * d * ramp * streaks[i].bright);
        float len = 1.5f * streaks[i].len, w = 1.0f + 5.0f * ramp * streaks[i].bright;
        Vector2 p0 = { W * .5f + c * half * r, H * .5f + s * half * r };
        Vector2 p1 = { W * .5f + c * half * r * (1 + len), H * .5f + s * half * r * (1 + len) };
        Vector2 m = { p0.x + (p1.x - p0.x) * .6f, p0.y + (p1.y - p0.y) * .6f };
        Vector2 l = { m.x + s * w, m.y - c * w }, q = { m.x - s * w, m.y + c * w };
        Color ink = shade_ ? (Color){ 98, 124, 160, a } : (Color){ 250, 252, 255, a };
        #define SV(p, alpha) do { rlColor4ub(ink.r, ink.g, ink.b, alpha); rlVertex2f((p).x, (p).y); } while (0)
        SV(p0, 0); SV(l, 0); SV(m, a);  SV(p0, 0); SV(m, a); SV(q, 0);
        SV(p1, 0); SV(m, a); SV(l, 0);  SV(p1, 0); SV(q, 0); SV(m, a);
        SV(p0, 0); SV(m, a); SV(l, 0);  SV(p0, 0); SV(q, 0); SV(m, a);
        SV(p1, 0); SV(l, 0); SV(m, a);  SV(p1, 0); SV(m, a); SV(q, 0);
        #undef SV
    }
    rlEnd();
}
