/* Viewer geometry in body coordinates: +X nose, +Y right, +Z down. */
typedef struct { Model model; Vector3 center; float normalize; int long_axis; } ShowcaseModel;
static ShowcaseModel showcase_blue, showcase_red;

static int airframe_try_load(ShowcaseModel* out, const char* path) {
    if (!FileExists(path)) return 0;
    Model model = LoadModel(path);
    if (!IsModelValid(model)) { UnloadModel(model); return 0; }
    BoundingBox b = GetModelBoundingBox(model);
    Vector3 extent = Vector3Subtract(b.max, b.min);
    int axis = extent.x >= extent.y && extent.x >= extent.z ? 0 : extent.y >= extent.z ? 1 : 2;
    float length = axis == 0 ? extent.x : axis == 1 ? extent.y : extent.z;
    out->model = model; out->center = Vector3Scale(Vector3Add(b.min, b.max), .5f);
    out->normalize = 15.0f / fmaxf(length, .01f); out->long_axis = axis;
    return 1;
}

static void airframe_load(void) {
    const char* paths[] = { "assets/models/f16.glb", "assets/models/f16.obj" };
    for (int i = 0; i < 2; i++) {
        if (airframe_try_load(&showcase_blue, paths[i])) break;
    }
    if (!airframe_try_load(&showcase_red, "assets/models/aggressor.glb") && IsModelValid(showcase_blue.model))
        airframe_try_load(&showcase_red, paths[0]);
}

static void airframe_unload(void) {
    if (IsModelValid(showcase_blue.model)) UnloadModel(showcase_blue.model);
    if (IsModelValid(showcase_red.model)) UnloadModel(showcase_red.model);
}

static void airframe_quad(Vector3 a, Vector3 b, Vector3 c, Vector3 d, Color color, int two_sided) {
    tri(a, b, c, color); tri(a, c, d, color);
    if (two_sided) {
        Color underside = shade(color, .76f);
        tri(c, b, a, underside); tri(d, c, a, underside);
    }
}

static Vector3 airframe_section(const Pose* p, float s, float x, float y, float z, float w, float h, int facet) {
    float angle = (float)facet * PI_F / 6.0f;
    return body2r(p, x, y + w * cosf(angle), z + h * sinf(angle), s);
}

/* paint: top, belly, panel accent, tail / wingtip flash, radome, splinter tones */
typedef struct { Color top, lower, accent, flash, radome; int splinter; Color tone[2]; } Livery;
static const Livery LIVERIES[LIV_COUNT] = {
    /* VIPER-1  */ { { 103, 112, 121, 255 }, { 164, 171, 175, 255 }, { 88, 99, 110, 255 }, { 57, 106, 190, 255 }, { 60, 65, 72, 255 }, 0, { { 0 } } },
    /* VIPER-2  */ { { 110, 121, 130, 255 }, { 172, 181, 186, 255 }, { 78, 96, 110, 255 }, { 38, 205, 224, 255 }, { 52, 66, 76, 255 }, 0, { { 0 } } },
    /* CRIMSON  */ { { 55, 65, 77, 255 }, { 83, 95, 108, 255 }, { 39, 46, 54, 255 }, { 234, 70, 36, 255 }, { 60, 65, 72, 255 }, 0, { { 0 } } },
    /* KESTREL  */ { { 166, 142, 104, 255 }, { 190, 176, 148, 255 }, { 122, 98, 66, 255 }, { 232, 166, 40, 255 }, { 88, 72, 54, 255 }, 0, { { 0 } } },
    /* SPLINTER */ { { 62, 70, 82, 255 }, { 78, 88, 100, 255 }, { 34, 40, 50, 255 }, { 150, 168, 190, 255 }, { 30, 34, 42, 255 }, 1, { { 98, 108, 122, 255 }, { 30, 36, 46, 255 } } },
    /* SOL      */ { { 27, 27, 31, 255 }, { 212, 210, 204, 255 }, { 150, 16, 30, 255 }, { 255, 32, 48, 255 }, { 176, 12, 30, 255 }, 2, { { 168, 18, 34, 255 }, { 17, 17, 20, 255 } } },
    /* CHARRED  */ { { 30, 26, 24, 255 }, { 44, 36, 30, 255 }, { 18, 15, 14, 255 }, { 120, 44, 16, 255 }, { 20, 17, 16, 255 }, 0, { { 0 } } },
};
static int g_livery_override = -1;             /* wrecks and replays paint a jet that is not a live sim slot */

static void airframe_shell(const Pose* p, float s, float y, const float (*sections)[4], int count,
                          Color top, Color bottom, Color accent, int panel_style) {
    for (int i = 0; i < count - 1; i++) {
        const float* a = sections[i];
        const float* b = sections[i + 1];
        for (int k = 0; k < 12; k++) {
            Color c = k < 6 ? bottom : top;
            if (panel_style && ((i + k / 2) % 4 == 0)) c = accent;
            if (panel_style == 2) { int h = (i * 7 + k * 3 + (k / 3) * 5) % 7; if (h == 1 || h == 4) c = LIVERIES[LIV_SPLINTER].tone[h == 4]; }
            c = shade(c, .87f + .22f * fabsf(sinf((k + .5f) * PI_F / 6.0f)));
            Vector3 a0 = airframe_section(p, s, a[0], y, a[1], a[2], a[3], k);
            Vector3 a1 = airframe_section(p, s, a[0], y, a[1], a[2], a[3], k + 1);
            Vector3 b0 = airframe_section(p, s, b[0], y, b[1], b[2], b[3], k);
            Vector3 b1 = airframe_section(p, s, b[0], y, b[1], b[2], b[3], k + 1);
            airframe_quad(a0, b0, b1, a1, c, 0);
        }
    }
}

static void draw_jet(const Pose* p, float scale, const JetState* jet) {
    #define B(x,y,z) body2r(p, x, y, z, scale)
    int slot_ = jet && jet >= env.jets && jet < env.jets + VIPER_MAX_JETS ? (int)(jet - env.jets) : -1;
    int livery = g_livery_override >= 0 ? g_livery_override : slot_ >= 0 ? g_livery[slot_] : jet && jet->team != 0 ? LIV_CRIMSON : LIV_VIPER;
    const Livery* L = &LIVERIES[livery];
    int red = livery != LIV_VIPER && livery != LIV_WING;
    Color top = L->top, lower = L->lower, accent = L->accent, flash = L->flash, radome = L->radome, frame = { 42, 47, 54, 255 };
    int hull_style = L->splinter == 1 ? 2 : 1;
    ShowcaseModel* sm = red ? &showcase_red : &showcase_blue;
    if (IsModelValid(sm->model)) {
        /* Normalize arbitrary artist units to a 15 m fighter and align the longest source axis to body-forward. */
        float ns = sm->normalize;
        Vector3 origin = B(0,0,0), sx, sy, sz;
        if (sm->long_axis == 2) { /* common glTF convention: nose -Z, Y up */
            sx=Vector3Scale(Vector3Subtract(B(0,1,0),origin),ns);
            sy=Vector3Scale(Vector3Subtract(B(0,0,-1),origin),ns);
            sz=Vector3Scale(Vector3Subtract(B(-1,0,0),origin),ns);
        } else { /* common aerospace convention: nose +X, Z up */
            sx=Vector3Scale(Vector3Subtract(B(1,0,0),origin),ns);
            sy=Vector3Scale(Vector3Subtract(B(0,-1,0),origin),ns);
            sz=Vector3Scale(Vector3Subtract(B(0,0,-1),origin),ns);
        }
        Vector3 o = Vector3Subtract(origin, Vector3Add(Vector3Scale(sx,sm->center.x),
                    Vector3Add(Vector3Scale(sy,sm->center.y),Vector3Scale(sz,sm->center.z))));
        Matrix world = { .m0=sx.x, .m1=sx.y, .m2=sx.z, .m4=sy.x, .m5=sy.y, .m6=sy.z,
                         .m8=sz.x, .m9=sz.y, .m10=sz.z, .m12=o.x, .m13=o.y, .m14=o.z, .m15=1 };
        Matrix transform = MatrixMultiply(sm->model.transform, world);
        for (int i = 0; i < sm->model.meshCount; i++)
            DrawMesh(sm->model.meshes[i], sm->model.materials[sm->model.meshMaterial[i]], transform);
    } else {
        static const float hull[][4] = {
            { 4.65f, .03f, .55f, .56f }, { 2.75f, .02f, .78f, .80f }, { .6f, .06f, .96f, .97f },
            { -2.25f, .05f, .93f, .88f }, { -4.8f, 0, .73f, .71f }, { -6.2f, 0, .63f, .61f }
        };
        static const float nose[][4] = { { 7.75f,.21f,0,0 }, { 6.1f,.14f,.28f,.28f }, { 4.65f,.03f,.55f,.56f } };
        static const float spine[][4] = { { 1.0f,-.85f,.44f,.14f }, { -.65f,-.85f,.42f,.31f }, { -4.7f,-.61f,.28f,.20f } };
        static const float canopy[][4] = {
            { 4.25f,-.49f,.14f,.12f }, { 3.15f,-.80f,.45f,.53f }, { 1.85f,-.91f,.54f,.69f },
            { .75f,-.77f,.48f,.55f }, { -.45f,-.68f,.37f,.13f }
        };
        static const float lip[][4] = { { 2.7f,.91f,.65f,.37f }, { 1.9f,1.11f,.70f,.44f }, { -.85f,.79f,.69f,.38f } };
        static const float duct[][4] = { { 1.96f,.99f,.03f,.02f }, { 2.72f,.91f,.54f,.27f } };
        static const float nozzle[][4] = { { -6.1f,0,.65f,.64f }, { -6.65f,0,.63f,.62f }, { -7.32f,0,.55f,.55f } };
        Color metal = { 91, 89, 88, 255 }, dark_metal = { 53, 53, 55, 255 };
        airframe_shell(p, scale, 0, hull, 6, top, lower, accent, hull_style);
        airframe_shell(p, scale, 0, nose, 3, radome, shade(radome,.82f), radome, 0);
        airframe_shell(p, scale, 0, spine, 3, top, accent, accent, 0);
        airframe_shell(p, scale, 0, canopy, 5, (Color){ 73, 104, 121, 255 }, frame, frame, 0);
        airframe_shell(p, scale, 0, lip, 3, top, lower, accent, 0);
        airframe_shell(p, scale, 0, duct, 2, (Color){ 16, 21, 24, 255 }, frame, frame, 0);
        airframe_shell(p, scale, 0, nozzle, 3, metal, dark_metal, shade(metal,.63f), 1);
        float ab = jet ? jet->ab : 0;
        const float recess[][4] = { { -7.32f,0,.55f,.55f }, { -6.9f,0,.41f,.41f }, { -6.85f,0,0,0 } };
        Color glow = shade((Color){ 251, 115, 43, 255 }, .16f + .84f * ab);
        airframe_shell(p, scale, 0, recess, 3, glow, glow, glow, 0);
        airframe_quad(B(-2.5f,0,-.75f), B(-5.45f,0,-3.55f), B(-7.02f,0,-3.55f), B(-7.13f,0,-.6f), top, 1);
        for (int side = -1; side <= 1; side += 2) {
            float y = .012f * side;
            airframe_quad(B(-5.33f,y,-3.44f), B(-5.63f,y,-3.15f), B(-7.00f,y,-3.15f), B(-7.00f,y,-3.44f), flash, 1);
            if (livery == LIV_VIPER) airframe_quad(B(-5.64f,y,-3.15f), B(-5.73f,y,-3.07f), B(-7.00f,y,-3.07f), B(-7.00f,y,-3.15f), RAYWHITE, 1);
        }
        DrawCylinderEx(B(-5.25f,0,-3.56f), B(-7.32f,0,-3.56f), .12f*scale, .12f*scale, 6, frame);
        for (int side = -1; side <= 1; side += 2) {
            float d = (float)side;
            airframe_quad(B(2.3f,.67f*d,.12f), B(-.5f,1.55f*d,.16f), B(-3.8f,1.48f*d,.17f), B(-3.8f,.62f*d,.12f), accent, 1);
            airframe_quad(B(.2f,1.05f*d,.15f), B(-3.0f,4.55f*d,.24f), B(-4.18f,4.55f*d,.24f), B(-4.45f,1.02f*d,.16f), top, 1);
            airframe_quad(B(-2.83f,4.36f*d,.21f), B(-3.0f,4.55f*d,.22f), B(-4.18f,4.55f*d,.22f), B(-4.20f,4.36f*d,.21f), flash, 1);
            if (L->splinter == 1) {          /* splinter wedges across the wing */
                tri(B(-.6f,1.4f*d,.12f), B(-3.4f,3.4f*d,.19f), B(-2.9f,1.3f*d,.12f), L->tone[0]); tri(B(-2.9f,1.3f*d,.12f), B(-3.4f,3.4f*d,.19f), B(-.6f,1.4f*d,.12f), L->tone[0]);
                tri(B(-2.2f,2.9f*d,.17f), B(-4.1f,4.1f*d,.21f), B(-4.2f,2.2f*d,.15f), L->tone[1]); tri(B(-4.2f,2.2f*d,.15f), B(-4.1f,4.1f*d,.21f), B(-2.2f,2.9f*d,.17f), L->tone[1]);
            }
            if (L->splinter == 2) {          /* boss: broad crimson leading-edge chevrons, both surfaces */
                airframe_quad(B(.25f,1.1f*d,.12f), B(-2.9f,4.45f*d,.2f), B(-3.55f,4.45f*d,.2f), B(-.75f,1.1f*d,.12f), L->tone[0], 1);
                airframe_quad(B(-5.0f,.9f*d,.15f), B(-6.45f,2.65f*d,.3f), B(-7.0f,2.6f*d,.3f), B(-5.75f,.85f*d,.15f), L->tone[0], 1);
            }
            float roll = jet ? .65f * sinf(jet->da * d) : 0;
            airframe_quad(B(-4.36f,1.45f*d,.17f), B(-4.20f,4.25f*d,.24f), B(-4.7f,4.25f*d,.24f+roll), B(-5.06f,1.45f*d,.17f+roll), accent, 1);
            float pitch = jet ? 1.5f * sinf(jet->de) : 0;
            airframe_quad(B(-4.85f,.64f*d,.18f), B(-6.5f,2.8f*d,.34f), B(-7.72f,2.55f*d,.35f+pitch), B(-7.49f,.62f*d,.18f+pitch), lower, 1);
            tri(B(-4.45f,.52f*d,.49f), B(-6.52f,.63f*d,1.28f), B(-6.72f,.62f*d,.53f), accent);
            tri(B(-6.72f,.62f*d,.53f), B(-6.52f,.63f*d,1.28f), B(-4.45f,.52f*d,.49f), accent);
        }
    }
    if (jet) {
        for (int kind = 0; kind < 2; kind++) {
            int count = kind ? jet->n_amraam : jet->n_aim9;
            for (int slot = 0; slot < count && slot < 4; slot++) {
                float side = slot % 2 ? 1.0f : -1.0f;
                float y = side * (kind ? (slot < 2 ? 1.55f : 2.30f) : (slot < 2 ? 4.60f : 3.32f));
                float x = kind ? -.6f : -1.4f;
                float z = slot < 2 && !kind ? .31f : .66f;
                Color missile = { 184, 186, 178, 255 };
                DrawCylinderEx(B(x,y,z), B(x-2.37f,y,z), .11f*scale, .11f*scale, 6, missile);
                DrawCylinderEx(B(x+.38f,y,z), B(x,y,z), 0, .11f*scale, 6, frame);
                tri(B(x-1.7f,y,z), B(x-2.25f,y,z-.28f), B(x-2.31f,y,z), missile);
                tri(B(x-2.31f,y,z), B(x-2.25f,y,z-.28f), B(x-1.7f,y,z), missile);
            }
        }
    }
    #undef B
}
