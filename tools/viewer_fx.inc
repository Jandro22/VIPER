/* viewer_fx.inc - included by viper_viewer.c: the visual layer of the duel showcase (GLSL 330, no texture files).
 *   * sky: zenith / horizon gradient, sun disc, Mie halo; three lighting presets (Alpine Noon, Golden Hour, Dusk Overcast);
 *   * terrain: see TERRAIN_FS in viper_viewer.c (forest -> slate cliffs -> snow, micro grit, aerial perspective);
 *   * clouds: a layer of soft procedural puffs between 3,000 and 5,500 m around the camera;
 *   * particles: instanced camera-facing quads with a procedural FBM shader - smoke, fire, sparks (blackbody cooling),
 *     tracers (velocity-stretched), nav lights and afterburner shock diamonds; data packed in the instance matrix;
 *   * ribbons: camera-aligned triangle strips - long-lived missile smoke and high-G wingtip vortices;
 *   * bloom: scene -> RenderTexture -> threshold -> separable blur ping-pong at half resolution -> additive composite. */

/* ------------------------------------------------------------------ lighting presets */
typedef struct { const char* name; Vector3 sun; Vector3 sun_col, zenith, horizon, fog, ambient_sky, ambient_ground; float cloud_dark; } Preset;
static const Preset PRESETS[3] = {
    { "ALPINE NOON",   { -0.38f, 0.62f, -0.68f }, { 1.00f, 0.95f, 0.86f }, { 0.052f, 0.16f, 0.49f }, { 0.38f, 0.58f, 0.77f }, { 0.28f, 0.44f, 0.63f }, { 0.20f, 0.28f, 0.40f }, { 0.36f, 0.31f, 0.24f }, 0.0f },
    { "LATE AFTERNOON", { -0.80f, 0.27f, -0.54f }, { 1.00f, 0.80f, 0.61f }, { 0.045f, 0.13f, 0.41f }, { 0.41f, 0.52f, 0.69f }, { 0.26f, 0.39f, 0.55f }, { 0.20f, 0.22f, 0.34f }, { 0.40f, 0.28f, 0.18f }, 0.08f },
    { "DUSK OVERCAST", { -0.50f, 0.13f, 0.86f }, { 0.72f, 0.62f, 0.60f }, { 0.05f, 0.09f, 0.19f }, { 0.31f, 0.34f, 0.49f }, { 0.21f, 0.27f, 0.40f }, { 0.14f, 0.15f, 0.22f }, { 0.18f, 0.15f, 0.14f }, 0.37f },
};
static int preset_i = 1;
static Vector3 fx_sun(void) { return norm3(PRESETS[preset_i].sun); }

/* ------------------------------------------------------------------ shaders */
static const char* SKY_FS =
    "#version 330\n in vec2 fragTexCoord; out vec4 finalColor;\n"
    "uniform vec3 uFwd, uRight, uUp, uSun, uZenith, uHorizon, uSunCol; uniform vec2 uTan;\n"
    "void main(){ vec2 p=fragTexCoord*2.0-1.0; p.y=-p.y; vec3 d=normalize(uFwd+p.x*uTan.x*uRight+p.y*uTan.y*uUp);\n"
    " float h=max(d.y,0.0); vec3 c=mix(uHorizon,uZenith,pow(h,0.55));\n"
    " if(d.y<0.0) c=mix(uHorizon,uHorizon*0.82,min(-d.y*3.0,1.0));\n"
    " float s=max(dot(d,normalize(uSun)),0.0);\n"
    " c=min(c+uSunCol*(pow(s,8.0)*0.18+pow(s,64.0)*0.3),vec3(0.96));\n"   /* Mie halo, kept under the bloom threshold */
    " c+=uSunCol*smoothstep(0.9993,0.9997,s)*6.0;\n"             /* sun core: the only sky pixel that blooms */
    " finalColor=vec4(c,1.0);}\n";

static const char* BB_VS =
    "#version 330\n in vec3 vertexPosition; in vec2 vertexTexCoord; in mat4 instanceTransform;\n"
    "uniform mat4 mvp; uniform vec3 uCamRight, uCamUp, uCamPos;\n"
    "out vec2 uv; out vec4 p0; out vec4 p1; out vec3 wpos;\n"
    "void main(){ p0=instanceTransform[0]; p1=instanceTransform[1]; vec3 c=instanceTransform[3].xyz; vec4 st=instanceTransform[2];\n"
    " uv=vertexTexCoord; vec2 q=vertexTexCoord*2.0-1.0; float size=p0.x;\n"
    " vec3 r=uCamRight, u=uCamUp;\n"
    " if(length(st.xyz)>0.001){ vec3 ax=normalize(st.xyz); vec3 sd=normalize(cross(ax,normalize(uCamPos-c))); r=sd; u=ax; q.y*=st.w; }\n"  /* stretched (tracers) */
    " else { q.x*=max(st.w,1.0); r=normalize(vec3(r.x,0.0,r.z)+1e-4); }\n"   /* wide, horizon-aligned (clouds) */
    " wpos=c+(r*q.x+u*q.y)*size; gl_Position=mvp*vec4(wpos,1.0);}\n";
static const char* BB_FS =
    "#version 330\n in vec2 uv; in vec4 p0; in vec4 p1; in vec3 wpos; out vec4 finalColor;\n"
    "uniform vec3 uSun, uSunCol, uAmbSky, uFog, uCamPos; uniform float uTime;\n"
    "float h(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n"
    "float n2(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f); return mix(mix(h(i),h(i+vec2(1,0)),f.x),mix(h(i+vec2(0,1)),h(i+vec2(1,1)),f.x),f.y); }\n"
    "float fbm(vec2 p){ float a=0.5, s=0.0; for(int k=0;k<4;k++){ s+=a*n2(p); p=p*2.03+17.0; a*=0.5; } return s; }\n"
    "vec2 h22(vec2 p){ p=vec2(dot(p,vec2(127.1,311.7)),dot(p,vec2(269.5,183.3))); return fract(sin(p)*43758.5453); }\n"
    "float worley(vec2 p){ vec2 i=floor(p), f=fract(p); float d=1.0; for(int y=-1;y<=1;y++) for(int x=-1;x<=1;x++){ vec2 o=vec2(x,y); d=min(d,length(o+h22(i+o)-f)); } return d; }\n"
    "vec3 blackbody(float t){ return mix(vec3(0.9,0.12,0.02),mix(vec3(1.0,0.55,0.12),vec3(1.0,0.97,0.85),smoothstep(0.55,1.0,t)),smoothstep(0.0,0.55,t)); }\n"
    "void main(){ float age=p0.y, kind=p0.z, seed=p0.w; vec2 q=uv*2.0-1.0; float r=length(q);\n"
    " float n=fbm(q*2.3+vec2(seed*7.1,uTime*0.15+seed));\n"
    " if(kind<0.5){ /* smoke / cloud: soft lit puff, FBM dissolve edge */\n"
    "  float edge=1.0-smoothstep(0.35+0.35*n,1.0,r); float a=edge*p1.w*smoothstep(0.0,0.08,age)*(1.0-smoothstep(0.6,1.0,age));\n"
    "  vec3 nrm=normalize(vec3(q*0.8,0.6)); float lit=0.55+0.45*clamp(dot(nrm,normalize(uSun))*0.5+0.5,0.0,1.0)+0.15*n;\n"
    "  vec3 c=p1.rgb*(uAmbSky*1.2+uSunCol*lit*0.85);\n"
    "  float d=distance(wpos,uCamPos); c=mix(c,uFog,smoothstep(12000.0,60000.0,d)); a*=(1.0-smoothstep(40000.0,70000.0,d))*smoothstep(8.0,45.0,d);\n"
    "  if(a<0.004) discard; finalColor=vec4(min(c,vec3(0.94)),a); }\n"
    " else if(kind<1.5){ /* fire: hot core, flickering FBM edge, additive */\n"
    "  float t=1.0-age; float core=1.0-smoothstep(0.0,0.7+0.25*n,r); if(core<0.01) discard; vec3 c=blackbody(clamp(t*core*1.3,0.0,1.0))*core*(1.6*t+0.3);\n"
    "  finalColor=vec4(c*p1.w,1.0); }\n"
    " else if(kind<2.5){ /* spark / flare: blackbody cooling point */\n"
    "  float t=1.0-age; float g=exp(-r*r*9.0); if(g<0.01) discard; finalColor=vec4(blackbody(t)*g*(2.5*t+0.2)*p1.w,1.0); }\n"
    " else if(kind<3.5){ /* glow (tracer, nav light, shock diamond): tinted soft point */\n"
    "  float g=exp(-r*r*6.0); if(g<0.01) discard; finalColor=vec4(p1.rgb*g*p1.w,1.0); }\n"
    " else { /* sculpted cumulus: domain-warped FBM + Worley carve an irregular edge, flat shadowed base, lit top */\n"
    "  vec2 w=q*vec2(1.6,1.6)+vec2(seed*3.7,seed*1.3);\n"
    "  vec2 wp=w+0.55*vec2(fbm(w+vec2(1.7,9.2)+uTime*0.004),fbm(w+vec2(8.3,2.8)));\n"
    "  float n=fbm(wp*1.25), wv=worley(wp*2.1+seed);\n"
    "  float shape=1.0-length(q*vec2(1.0,1.45))+0.55*(n-0.5)+0.40*(0.55-wv)+0.25*q.y;\n"
    "  float base=smoothstep(-0.62,-0.38,q.y+0.08*(n-0.5));\n"
    "  float dens=smoothstep(0.0,0.23,shape)*base*(1.-smoothstep(.77,.99,max(abs(q.x),abs(q.y))));\n"
    "  float d=distance(wpos,uCamPos); float a=dens*p1.w*smoothstep(120.0,420.0,d)*(1.0-smoothstep(42000.0,70000.0,d));\n"
    "  if(a<0.004) discard;\n"
    "  float top=clamp(0.5+0.9*q.y+0.6*(n-0.5)+0.25*dot(normalize(uSun).xz,q),0.0,1.0);\n"
    "  vec3 under=vec3(.20,.29,.43)*p1.rgb, lit=p1.rgb*(uAmbSky*.55+uSunCol*.94);\n"
    "  float silver=top*(1.-smoothstep(.04,.29,shape));"
    "  vec3 c=mix(under,lit,top)*(.87+.22*n)+vec3(.40,.43,.46)*silver;"
    "  c=mix(c,uFog,smoothstep(18000.,68000.,d)*.8);\n"
    "  finalColor=vec4(c,a); }\n"
    "}\n";

static const char* BRIGHT_FS =
    "#version 330\n in vec2 fragTexCoord; uniform sampler2D texture0; uniform float uThreshold; out vec4 finalColor;\n"
    "void main(){ vec3 c=texture(texture0,fragTexCoord).rgb; float l=max(max(c.r,c.g),c.b); finalColor=vec4(c*smoothstep(uThreshold,uThreshold+0.6,l),1.0);}\n";
static const char* BLUR_FS =
    "#version 330\n in vec2 fragTexCoord; uniform sampler2D texture0; uniform vec2 uDir; out vec4 finalColor;\n"
    "void main(){ float w[5]=float[](0.227027,0.1945946,0.1216216,0.054054,0.016216); vec3 c=texture(texture0,fragTexCoord).rgb*w[0];\n"
    " for(int i=1;i<5;i++){ c+=texture(texture0,fragTexCoord+uDir*float(i)*1.15).rgb*w[i]; c+=texture(texture0,fragTexCoord-uDir*float(i)*1.15).rgb*w[i]; }\n"
    " finalColor=vec4(c,1.0);}\n";

static const char* COMP_FS =
    "#version 330\n in vec2 fragTexCoord; uniform sampler2D texture0; uniform sampler2D uBloom; uniform float uBloomK, uExposure; out vec4 finalColor;\n"
    "vec3 aces(vec3 x){ return clamp((x*(2.51*x+0.03))/(x*(2.43*x+0.59)+0.14),0.0,1.0); }\n"
    "void main(){ vec3 c=texture(texture0,fragTexCoord).rgb+texture(uBloom,fragTexCoord).rgb*uBloomK;"
    " c=aces(c*uExposure); vec3 graded=c+.12*c*(1.-c)*(2.*c-1.);"
    " float luma=dot(graded,vec3(.2126,.7152,.0722)); finalColor=vec4(clamp(mix(vec3(luma),graded,1.16),0.,1.),1.);}\n";
static Shader sky_sh, bb_sh, bright_sh, blur_sh, comp_sh; static int L_bloomtex, L_bloomk, L_expo, fx_hdr;
static Mesh quad_mesh; static Material bb_mat;
static RenderTexture2D scene_rt, bloom_a, bloom_b;
static int fx_ready, fx_w, fx_h, bloom_on = 1;
static int L_sky[8], L_bb[8], L_thr, L_dir, L_ribbon_time;
static Shader ribbon_sh;
static const char* RIBBON_FS =
    "#version 330\n"
    "in vec2 fragTexCoord; in vec4 fragColor; out vec4 finalColor; uniform float uTime;\n"
    "float hash(vec2 p){return fract(sin(dot(p,vec2(127.1,311.7)))*43758.5453);}\n"
    "float noise(vec2 p){vec2 i=floor(p), f=fract(p); f=f*f*(3.-2.*f);"
    "return mix(mix(hash(i),hash(i+vec2(1,0)),f.x),mix(hash(i+vec2(0,1)),hash(i+1.),f.x),f.y);}\n"
    "void main(){vec2 p=vec2(fragTexCoord.x*3.,fragTexCoord.y-uTime*.55);"
    "float n=.57*noise(p)+.29*noise(p*2.07)+.14*noise(p*4.13);"
    "float edge=abs(fragTexCoord.x*2.-1.);"
    "float alpha=(1.-smoothstep(.18,.76+.24*n,edge))*mix(.75,1.,n);"
    "finalColor=vec4(fragColor.rgb,fragColor.a*alpha);}\n";

/* half-float colour target (values above 1 survive for bloom and tone mapping), optional depth renderbuffer */
static RenderTexture2D load_rt_hdr(int w, int h, int depth) {
    RenderTexture2D t = { 0 };
    t.id = rlLoadFramebuffer();
    if (!t.id) return LoadRenderTexture(w, h);
    rlEnableFramebuffer(t.id);
    t.texture.id = rlLoadTexture(NULL, w, h, PIXELFORMAT_UNCOMPRESSED_R16G16B16A16, 1);
    t.texture.width = w; t.texture.height = h; t.texture.mipmaps = 1; t.texture.format = PIXELFORMAT_UNCOMPRESSED_R16G16B16A16;
    rlFramebufferAttach(t.id, t.texture.id, RL_ATTACHMENT_COLOR_CHANNEL0, RL_ATTACHMENT_TEXTURE2D, 0);
    if (depth) {
        t.depth.id = rlLoadTextureDepth(w, h, true); t.depth.width = w; t.depth.height = h; t.depth.mipmaps = 1; t.depth.format = 19;
        rlFramebufferAttach(t.id, t.depth.id, RL_ATTACHMENT_DEPTH, RL_ATTACHMENT_RENDERBUFFER, 0);
    }
    int ok = rlFramebufferComplete(t.id);
    rlDisableFramebuffer();
    if (!ok) { fprintf(stderr, "HDR target unsupported: falling back to 8-bit\n"); UnloadRenderTexture(t); fx_hdr = 0; return LoadRenderTexture(w, h); }
    return t;
}
static void fx_targets(void) {
    int w = GetScreenWidth(), h = GetScreenHeight();
    if (w == fx_w && h == fx_h) return;
    if (fx_w) { UnloadRenderTexture(scene_rt); UnloadRenderTexture(bloom_a); UnloadRenderTexture(bloom_b); }
    fx_hdr = 1;
    scene_rt = load_rt_hdr(w, h, 1); bloom_a = load_rt_hdr(w / 2, h / 2, 0); bloom_b = load_rt_hdr(w / 2, h / 2, 0);
    SetTextureFilter(bloom_a.texture, TEXTURE_FILTER_BILINEAR); SetTextureFilter(bloom_b.texture, TEXTURE_FILTER_BILINEAR);
    fx_w = w; fx_h = h;
}

static void fx_init(void) {
    sky_sh = LoadShaderFromMemory(NULL, SKY_FS);
    bb_sh = LoadShaderFromMemory(BB_VS, BB_FS);
    bright_sh = LoadShaderFromMemory(NULL, BRIGHT_FS);
    blur_sh = LoadShaderFromMemory(NULL, BLUR_FS);
    comp_sh = LoadShaderFromMemory(NULL, COMP_FS);
    ribbon_sh = LoadShaderFromMemory(NULL, RIBBON_FS);
    L_ribbon_time = GetShaderLocation(ribbon_sh, "uTime");
    if (!IsShaderValid(sky_sh) || !IsShaderValid(bb_sh) || !IsShaderValid(bright_sh) || !IsShaderValid(blur_sh) || !IsShaderValid(comp_sh)) { fprintf(stderr, "fx shader compile failed: effects off\n"); return; }
    const char* sk[8] = { "uFwd", "uRight", "uUp", "uSun", "uZenith", "uHorizon", "uSunCol", "uTan" };
    for (int k = 0; k < 8; k++) L_sky[k] = GetShaderLocation(sky_sh, sk[k]);
    const char* bk[8] = { "uCamRight", "uCamUp", "uCamPos", "uSun", "uSunCol", "uAmbSky", "uFog", "uTime" };
    for (int k = 0; k < 8; k++) L_bb[k] = GetShaderLocation(bb_sh, bk[k]);
    bb_sh.locs[SHADER_LOC_MATRIX_MVP] = GetShaderLocation(bb_sh, "mvp");
    bb_sh.locs[SHADER_LOC_MATRIX_MODEL] = GetShaderLocationAttrib(bb_sh, "instanceTransform");
    L_thr = GetShaderLocation(bright_sh, "uThreshold"); L_dir = GetShaderLocation(blur_sh, "uDir");
    L_bloomtex = GetShaderLocation(comp_sh, "uBloom"); L_bloomk = GetShaderLocation(comp_sh, "uBloomK"); L_expo = GetShaderLocation(comp_sh, "uExposure");
    quad_mesh = GenMeshPlane(1, 1, 1, 1);
    bb_mat = LoadMaterialDefault(); bb_mat.shader = bb_sh;
    fx_targets();
    fx_ready = 1;
}
static void fx_unload(void) {
    if (!fx_ready) return;
    UnloadRenderTexture(scene_rt); UnloadRenderTexture(bloom_a); UnloadRenderTexture(bloom_b);
    UnloadShader(sky_sh); UnloadShader(bright_sh); UnloadShader(blur_sh); UnloadShader(comp_sh); UnloadShader(bb_sh); UnloadMesh(quad_mesh);
    UnloadShader(ribbon_sh);
}

static void set3(Shader s, int loc, Vector3 v) { float f[3] = { v.x, v.y, v.z }; SetShaderValue(s, loc, f, SHADER_UNIFORM_VEC3); }

static void fx_sky(Camera3D cam) {
    const Preset* P = &PRESETS[preset_i];
    Vector3 f = norm3(Vector3Subtract(cam.target, cam.position)), r = norm3(Vector3CrossProduct(f, cam.up)), u = Vector3CrossProduct(r, f);
    float th = tanf(cam.fovy * 0.5f * DEG2RAD), tw = th * (float)GetScreenWidth() / (float)GetScreenHeight();
    float tn[2] = { tw, th };
    set3(sky_sh, L_sky[0], f); set3(sky_sh, L_sky[1], r); set3(sky_sh, L_sky[2], u); set3(sky_sh, L_sky[3], fx_sun());
    set3(sky_sh, L_sky[4], P->zenith); set3(sky_sh, L_sky[5], P->horizon); set3(sky_sh, L_sky[6], P->sun_col);
    SetShaderValue(sky_sh, L_sky[7], tn, SHADER_UNIFORM_VEC2);
    BeginShaderMode(sky_sh);
    Texture2D white = { rlGetTextureIdDefault(), 1, 1, 1, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8 };
    DrawTexturePro(white, (Rectangle){ 0, 0, 1, 1 }, (Rectangle){ 0, 0, (float)GetScreenWidth(), (float)GetScreenHeight() }, (Vector2){ 0, 0 }, 0, WHITE);
    EndShaderMode();
}

/* ------------------------------------------------------------------ billboard particles */
#define NBB 9000
enum { BK_SMOKE = 0, BK_FIRE, BK_SPARK, BK_GLOW };
typedef struct { Vector3 p, v, dir; float age, life, size, size_end, alpha, seed, stretch; Color col; uint8_t kind, alive, alpha_blend; } Bill;
static Bill bills[NBB]; static int bill_next;
static Matrix bb_xf[2][NBB]; static int bb_n[2];

static float frnd(float a, float b) { return a + (b - a) * (float)rand() / (float)RAND_MAX; }
static Bill* fx_emit(int kind, Vector3 p, Vector3 v, float life, float size, float size_end, Color col, float alpha) {
    Bill* b = &bills[bill_next]; bill_next = (bill_next + 1) % NBB;
    *b = (Bill){ p, v, { 0, 0, 0 }, 0, life, size, size_end, alpha, frnd(0, 100), 1, col, (uint8_t)kind, 1, (uint8_t)(kind == BK_SMOKE) };
    return b;
}
static void fx_explosion(Vector3 p, float s) {
    for (int k = 0; k < 26; k++) fx_emit(BK_FIRE, p, (Vector3){ frnd(-30, 30) * s, frnd(-10, 40) * s, frnd(-30, 30) * s }, frnd(0.6f, 1.4f), 10 * s, 26 * s, WHITE, 1.0f);
    for (int k = 0; k < 30; k++) fx_emit(BK_SMOKE, p, (Vector3){ frnd(-12, 12) * s, frnd(2, 20) * s, frnd(-12, 12) * s }, frnd(6, 12), 14 * s, 60 * s, (Color){ 70, 66, 62, 255 }, 0.9f);
    for (int k = 0; k < 40; k++) fx_emit(BK_SPARK, p, (Vector3){ frnd(-90, 90), frnd(-40, 110), frnd(-90, 90) }, frnd(0.8f, 2.2f), 2.5f, 1.0f, WHITE, 1.0f);
}

/* push one instance: matrix columns = (size, age01, kind, seed) (r, g, b, alpha) (stretch dir, stretch) (pos, 1) */
static void bb_push(int batch, Vector3 p, float size, float age01, int kind, float seed, Vector3 rgb, float alpha, Vector3 dir, float stretch) {
    if (bb_n[batch] >= NBB) return;
    Matrix m = { 0 };
    m.m0 = size; m.m1 = age01; m.m2 = (float)kind; m.m3 = seed;
    m.m4 = rgb.x; m.m5 = rgb.y; m.m6 = rgb.z; m.m7 = alpha;
    m.m8 = dir.x; m.m9 = dir.y; m.m10 = dir.z; m.m11 = stretch;
    m.m12 = p.x; m.m13 = p.y; m.m14 = p.z; m.m15 = 1;
    bb_xf[batch][bb_n[batch]++] = m;
}

/* ------------------------------------------------------------------ ribbons */
#define NRIB 64
#define RIBPTS 220
typedef struct { Vector3 p[RIBPTS]; float t[RIBPTS]; int n, head, active, owner, kind; float last_t, life, width0, width1; Color col; } Ribbon;
enum { RB_SMOKE = 0, RB_VORTEX };
static Ribbon ribs[NRIB];
static float fx_time;
static int rib_new(int owner, int kind, Color col, float life, float w0, float w1) {
    int best = -1; float oldest = 1e30f;
    for (int i = 0; i < NRIB; i++) {
        if (!ribs[i].n && !ribs[i].active) { best = i; break; }      /* free: empty AND not just handed out (was the zig-zag) */
        if (!ribs[i].active && ribs[i].last_t < oldest) { oldest = ribs[i].last_t; best = i; }
    }
    if (best < 0) return -1;
    Ribbon* r = &ribs[best]; memset(r, 0, sizeof(*r));
    r->active = 1; r->owner = owner; r->kind = kind; r->col = col; r->life = life; r->width0 = w0; r->width1 = w1; r->last_t = fx_time;
    return best;
}
static void rib_push(int i, Vector3 p) {
    if (i < 0) return;
    Ribbon* r = &ribs[i];
    r->p[r->head] = p; r->t[r->head] = fx_time; r->head = (r->head + 1) % RIBPTS; if (r->n < RIBPTS) r->n++; r->last_t = fx_time;
}
static void rib_vertex(Vector3 p, Color color, float side, float along) {
    rlColor4ub(color.r, color.g, color.b, color.a);
    rlTexCoord2f(side, along);
    rlVertex3f(p.x, p.y, p.z);
}
/* One continuous camera-facing strip per ribbon, oldest point to newest.  Each vertex has its own side vector from the
 * averaged tangent of its two segments (so neighbouring quads share edges: no sawtooth), the strip is cut where two points
 * are further apart than any aircraft can fly in one sample (a teleport / reset), and width and alpha taper with age. */
static void rib_draw(const Ribbon* r, Vector3 cam) {
    if (r->n < 2) return;
    static Vector3 P[RIBPTS]; static float A[RIBPTS];
    int n = 0;
    for (int k = r->n - 1; k >= 0; k--) {                                   /* oldest -> newest, no wrap from tail to head */
        int i = (r->head - 1 - k + 2 * RIBPTS) % RIBPTS;
        float age = (fx_time - r->t[i]) / r->life;
        if (age >= 1.0f) continue;
        Vector3 p = r->p[i];
        if (r->kind == RB_SMOKE) { float dt = fx_time - r->t[i]; p.y += 2.0f * dt; p.x += 3.0f * dt; }   /* drifts with the wind */
        P[n] = p; A[n] = age; n++;
    }
    rlBegin(RL_TRIANGLES);
    Vector3 pl = { 0 }, pr = { 0 }; Color pc = { 0 }; int have = 0;
    float prev_along = 0;
    for (int k = 0; k < n; k++) {
        Vector3 t0 = k > 0 ? Vector3Subtract(P[k], P[k - 1]) : Vector3Subtract(P[k + 1 < n ? k + 1 : k], P[k]);
        Vector3 t1 = k + 1 < n ? Vector3Subtract(P[k + 1], P[k]) : t0;
        int gap = k > 0 && Vector3Length(t0) > 400.0f;
        if (gap) have = 0;
        Vector3 tg = norm3(Vector3Add(norm3(t0), norm3(t1)));
        Vector3 sd = norm3(Vector3CrossProduct(tg, norm3(Vector3Subtract(cam, P[k]))));
        float w = r->width0 + (r->width1 - r->width0) * sqrtf(A[k]);
        float fade = (1.0f - A[k]) * (k == n - 1 ? 0.0f : 1.0f);              /* newest point fades in */
        Color c = r->col; c.a = (unsigned char)(r->col.a * fade * fade);
        Vector3 L = Vector3Add(P[k], Vector3Scale(sd, w)), Rr = Vector3Subtract(P[k], Vector3Scale(sd, w));
        float along = (fx_time - A[k] * r->life) * 9.0f;
        if (have) {
            rib_vertex(pl, pc, 0, prev_along);
            rib_vertex(pr, pc, 1, prev_along);
            rib_vertex(L, c, 0, along);
            rib_vertex(pr, pc, 1, prev_along);
            rib_vertex(Rr, c, 1, along);
            rib_vertex(L, c, 0, along);
        }
        pl = L; pr = Rr; pc = c; prev_along = along; have = 1;
    }
    rlEnd();
}

/* ------------------------------------------------------------------ per-frame emitters (read the simulation) */
static int msl_rib[VIPER_MAX_MISSILES], msl_was[VIPER_MAX_MISSILES];
static Vector3 msl_smoke_prev[VIPER_MAX_MISSILES];
static float msl_smoke_until[VIPER_MAX_MISSILES];
static int vortex_rib[VIPER_MAX_JETS][2], gun_was[VIPER_MAX_JETS], cm_was[VIPER_MAX_JETS], fx_primed;
static float rib_clock, gun_clock[VIPER_MAX_JETS], salvo_t[VIPER_MAX_JETS]; static int salvo_left[VIPER_MAX_JETS];

static void fx_reset(void) {
    memset(bills, 0, sizeof(bills)); memset(ribs, 0, sizeof(ribs)); memset(msl_was, 0, sizeof(msl_was));
    memset(salvo_left, 0, sizeof(salvo_left)); memset(viper_sc_flares, 0, sizeof(viper_sc_flares)); bb_n[0] = bb_n[1] = 0;
    for (int i = 0; i < VIPER_MAX_JETS; i++) vortex_rib[i][0] = vortex_rib[i][1] = -1;
    fx_primed = 0; rib_clock = 0;
}

static void fx_missile_smoke(int m, Vector3 p, int sample) {
    const float spacing = 8.0f;
    if (!msl_was[m]) {
        msl_rib[m] = rib_new(m, RB_SMOKE, (Color){ 235, 235, 238, 170 }, 6.0f, 0.9f, 5.5f);
        rib_push(msl_rib[m], p);
        msl_smoke_prev[m] = p;
        msl_smoke_until[m] = spacing;
        return;
    }
    Vector3 prev = msl_smoke_prev[m], delta = Vector3Subtract(p, prev);
    float length = Vector3Length(delta);
    msl_smoke_prev[m] = p;
    if (length > 400.0f) {
        rib_push(msl_rib[m], p);
        msl_smoke_until[m] = spacing;
        return;
    }
    if (sample) rib_push(msl_rib[m], p);
    float distance = msl_smoke_until[m];
    for (; distance <= length; distance += spacing) {
        Vector3 sp = Vector3Lerp(prev, p, distance / length);
        sp = Vector3Add(sp, (Vector3){ frnd(-0.8f, 0.8f), frnd(-0.8f, 0.8f), frnd(-0.8f, 0.8f) });
        fx_emit(BK_SMOKE, sp, (Vector3){ frnd(-1.0f, 1.0f), frnd(0.5f, 2.0f), frnd(-1.0f, 1.0f) },
                frnd(2.0f, 3.5f), 1.4f, frnd(3.5f, 5.0f), (Color){ 215, 215, 218, 255 }, 0.13f);
    }
    msl_smoke_until[m] = distance - length;
}

static void fx_update(float dt) {
    if (dt <= 0.0f) return;
    fx_time += dt;
    if (!fx_primed) { for (int i = 0; i < VIPER_MAX_JETS; i++) { gun_was[i] = env.jets[i].gun_rounds; cm_was[i] = env.jets[i].cm_charges; vortex_rib[i][0] = vortex_rib[i][1] = -1; } fx_primed = 1; }
    rib_clock += dt;
    int sample = rib_clock > 0.05f; if (sample) rib_clock = 0;
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) {
        const MissileState* ms = &env.missiles[m];
        if (ms->active && ms->type != MSL_BOMB) {
            Vector3 p = ned2r(g_mrender[m]), d = norm3(ned2r(ms->vel));
            fx_missile_smoke(m, Vector3Subtract(p, Vector3Scale(d, 2.5f)), sample);
            bb_push(1, Vector3Subtract(p, Vector3Scale(d, 2.5f)), 2.8f, 0.1f, BK_FIRE, (float)m, (Vector3){ 1, 1, 1 }, 1.2f, (Vector3){ 0 }, 1);   /* motor */
        } else if (msl_was[m] && msl_rib[m] >= 0) ribs[msl_rib[m]].active = 0;
        msl_was[m] = ms->active && ms->type != MSL_BOMB;
    }
    for (int i = 0; i < env.n_jets; i++) {
        const JetState* j = &env.jets[i];
        int on = j->alive && (j->nz > 5.0f || fabsf(j->alpha) > 16.0f * DEG2RAD);
        for (int s = 0; s < 2; s++) {
            if (on && vortex_rib[i][s] < 0) vortex_rib[i][s] = rib_new(100 + i, RB_VORTEX, (Color){ 255, 255, 255, 67 }, 1.5f, 0.06f, 0.24f);
            if (!on && vortex_rib[i][s] >= 0) { ribs[vortex_rib[i][s]].active = 0; vortex_rib[i][s] = -1; }
            if (on && sample) rib_push(vortex_rib[i][s], ned2r(v3add(j->rb.pos, qrot(j->rb.q, v3(-4.0f, s ? 4.7f : -4.7f, 0.1f)))));
        }
        if (!j->alive) continue;
        /* cannon: tracers when the round count drops */
        gun_clock[i] -= dt;
        if (j->gun_rounds < gun_was[i]) {
            Vec3 nose = qrot(j->rb.q, v3(1, 0, 0));
            for (int k = 0; k < 4; k++) {
                Vec3 v = v3add(j->rb.vel, v3scale(nose, 1030.0f + frnd(-20, 20)));
                Bill* b = fx_emit(BK_GLOW, ned2r(v3add(j->rb.pos, v3scale(nose, 8.0f + k * 25.0f))), ned2r(v), 1.4f, 1.1f, 1.1f, (Color){ 255, 200, 90, 255 }, 1.6f);
                b->dir = norm3(ned2r(v)); b->stretch = 9.0f;
            }
        }
        gun_was[i] = j->gun_rounds;
        /* flare program: every release becomes a 3-flare salvo 0.3 s apart (showcase), counted for the flare model */
        viper_sc_flare_age[i] += dt;
        if (viper_sc_flare_age[i] > 2.0f) viper_sc_flares[i] = 0;
        if (j->cm_charges < cm_was[i]) {
            if (viper_sc_flares[i] == 0) viper_sc_flare_age[i] = 0.0f;
            viper_sc_flares[i] += cm_was[i] - j->cm_charges;
            if (!salvo_left[i]) { salvo_left[i] = 2; salvo_t[i] = 0.3f; }
        }
        if (salvo_left[i]) {
            salvo_t[i] -= dt;
            if (salvo_t[i] <= 0.0f && env.jets[i].cm_charges > 0) {
                env.jets[i].cm_charges--; viper_sc_flares[i]++; salvo_left[i]--; salvo_t[i] = 0.3f;
            }
        }
        /* flares and chaff: cascading blackbody sparks */
        if (j->cm_charges < cm_was[i]) {
            Vector3 tail = ned2r(v3add(j->rb.pos, qrot(j->rb.q, v3(-6, 0, 1))));
            Vector3 vel = ned2r(j->rb.vel);
            for (int k = 0; k < 8; k++) {
                Vector3 v = Vector3Add(Vector3Scale(vel, 0.6f), (Vector3){ frnd(-40, 40), frnd(-60, 10), frnd(-40, 40) });
                fx_emit(BK_SPARK, tail, v, frnd(2.5f, 4.0f), 5.0f, 3.0f, WHITE, 1.4f);
                fx_emit(BK_SMOKE, tail, Vector3Scale(v, 0.8f), 6.0f, 2.0f, 9.0f, (Color){ 230, 230, 230, 255 }, 0.6f);
            }
        }
        cm_was[i] = j->cm_charges;
        /* damage smoke */
        if (j->health < 0.5f && frnd(0, 1) < dt * 30) fx_emit(BK_SMOKE, ned2r(v3add(j->rb.pos, qrot(j->rb.q, v3(-7, 0, 0)))), (Vector3){ 0, 3, 0 }, 7.0f, 4.0f, 19.0f, (Color){ 35, 34, 33, 255 }, 0.82f);
        if (j->health < 0.35f && frnd(0, 1) < dt * 40) fx_emit(BK_FIRE, ned2r(v3add(j->rb.pos, qrot(j->rb.q, v3(-7, 0, 0)))), (Vector3){ 0 }, 0.4f, 3.0f, 6.0f, WHITE, 1.0f);
    }
    for (int i = 0; i < NBB; i++) {
        Bill* b = &bills[i];
        if (!b->alive) continue;
        b->age += dt; if (b->age >= b->life) { b->alive = 0; continue; }
        float drag = b->kind == BK_GLOW ? 0.0f : (b->kind == BK_SPARK ? 0.5f : 1.0f);
        b->v = Vector3Scale(b->v, expf(-drag * dt));
        if (b->kind == BK_SPARK) b->v.y -= 9.8f * dt;
        if (b->kind == BK_SMOKE) b->v.y += 1.2f * dt;
        b->p = Vector3Add(b->p, Vector3Scale(b->v, dt));
    }
}

/* afterburner plume (shock diamonds) and nav lights: immediate glow instances, re-made every frame */
static void fx_jet_glows(const JetState* j, int team) {
    if (!j->alive) return;
    Vec3 ax = qrot(j->rb.q, v3(-1, 0, 0));
    float ab = j->ab, flick = 0.85f + 0.15f * sinf(fx_time * 47.0f + team * 3.0f);
    if (ab > 0.05f) {
        for (int k = 0; k < 5; k++) {
            Vec3 p = v3add(j->rb.pos, v3scale(ax, 7.5f + k * (1.6f + 1.4f * ab)));
            float s = (1.6f - 0.22f * k) * (0.7f + 0.6f * ab) * flick;
            bb_push(1, ned2r(p), s, 0.1f + 0.15f * k, BK_FIRE, k + team * 9.0f, (Vector3){ 1, 1, 1 }, (1.3f - 0.2f * k) * ab, (Vector3){ 0 }, 1);
        }
    } else if (j->power > 0.6f) bb_push(1, ned2r(v3add(j->rb.pos, v3scale(ax, 7.2f))), 0.9f, 0.6f, BK_GLOW, 0, (Vector3){ 1.0f, 0.5f, 0.25f }, 0.7f, (Vector3){ 0 }, 1);
    for (int s = -1; s <= 1; s += 2) {
        Vec3 tip = v3add(j->rb.pos, qrot(j->rb.q, v3(-4.4f, 4.7f * s, 0.15f)));
        float blink = (fmodf(fx_time + team * 0.37f, 1.2f) < 0.08f) ? 2.5f : 1.0f;
        bb_push(1, ned2r(tip), 0.14f, 0, BK_GLOW, 0, s < 0 ? (Vector3){ 1.0f, 0.15f, 0.1f } : (Vector3){ 0.15f, 1.0f, 0.3f }, (preset_i == 2 ? .35f : .025f) * blink, (Vector3){ 0 }, 1);
    }
}

/* ------------------------------------------------------------------ clouds: hashed cells around the camera */
static unsigned hash2(int x, int y) { unsigned h = (unsigned)x * 73856093u ^ (unsigned)y * 19349663u ^ (unsigned)(seed * 83492791u); h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15; return h; }
static void fx_clouds(Vector3 cam) {
    const float cell = 7000.0f; const int R = 6;
    int cx = (int)floorf(cam.x / cell), cz = (int)floorf(cam.z / cell);
    float dark = PRESETS[preset_i].cloud_dark;
    Vector3 tint = { 1.0f - 0.45f * dark, 1.0f - 0.45f * dark, 1.0f - 0.4f * dark };
    for (int a = -R; a <= R; a++) for (int b = -R; b <= R; b++) {
        unsigned h = hash2(cx + a, cz + b);
        if ((h & 7u) < 5u) continue;                                            /* scattered: ~3/8 of cells */                                                     /* a quarter of the cells stay clear */
        float x0 = (cx + a + (float)((h >> 4) & 255) / 255.0f) * cell, z0 = (cz + b + (float)((h >> 12) & 255) / 255.0f) * cell;
        float y0 = 3000.0f + (float)((h >> 20) & 255) / 255.0f * 2500.0f;
        int puffs = 3 + (int)(h >> 29);
        for (int k = 0; k < puffs; k++) {
            unsigned g = hash2((int)h + k, k * 7);
            Vector3 p = { x0 + ((float)(g & 1023) / 1023.0f - 0.5f) * 3000.0f, y0 + ((float)((g >> 10) & 255) / 255.0f) * 300.0f, z0 + ((float)((g >> 18) & 1023) / 1023.0f - 0.5f) * 3000.0f };
            float s = 380.0f + (float)(g >> 28) * 40.0f, aspect = 2.2f + (float)((g >> 24) & 15) / 15.0f;
            bb_push(0, p, s, 0.5f, 4, (float)(g & 63), tint, 0.9f, (Vector3){ 0 }, aspect);
        }
    }
}

static void fx_draw(Camera3D cam) {
    if (!fx_ready) return;
    const Preset* P = &PRESETS[preset_i];
    Vector3 f = norm3(Vector3Subtract(cam.target, cam.position)), r = norm3(Vector3CrossProduct(f, cam.up)), u = Vector3CrossProduct(r, f);
    for (int i = 0; i < NBB; i++) {
        const Bill* b = &bills[i];
        if (!b->alive) continue;
        float a = b->age / b->life, s = b->size + (b->size_end - b->size) * a;
        bb_push(b->kind == BK_SMOKE ? 0 : 1, b->p, s, a, b->kind, b->seed, (Vector3){ b->col.r / 255.0f, b->col.g / 255.0f, b->col.b / 255.0f }, b->alpha * (b->kind == BK_GLOW ? 1.0f - a : 1.0f), b->dir, b->stretch);
    }
    for (int i = 0; i < env.n_jets; i++) fx_jet_glows(&env.jets[i], env.jets[i].team);
    fx_clouds(cam.position);
    set3(bb_sh, L_bb[0], r); set3(bb_sh, L_bb[1], u); set3(bb_sh, L_bb[2], cam.position); set3(bb_sh, L_bb[3], fx_sun());
    set3(bb_sh, L_bb[4], P->sun_col); set3(bb_sh, L_bb[5], P->ambient_sky); set3(bb_sh, L_bb[6], P->fog);
    SetShaderValue(bb_sh, L_bb[7], &fx_time, SHADER_UNIFORM_FLOAT);
    rlDrawRenderBatchActive();
    rlDisableBackfaceCulling(); rlDisableDepthMask();
    /* ribbons (alpha) */
    BeginBlendMode(BLEND_ALPHA);
    SetShaderValue(ribbon_sh, L_ribbon_time, &fx_time, SHADER_UNIFORM_FLOAT);
    BeginShaderMode(ribbon_sh);
    for (int i = 0; i < NRIB; i++) if (ribs[i].n) rib_draw(&ribs[i], cam.position);
    EndShaderMode();
    /* smoke and clouds (alpha), then hot things (additive) */
    if (bb_n[0]) DrawMeshInstanced(quad_mesh, bb_mat, bb_xf[0], bb_n[0]);
    EndBlendMode();
    BeginBlendMode(BLEND_ADDITIVE);
    if (bb_n[1]) DrawMeshInstanced(quad_mesh, bb_mat, bb_xf[1], bb_n[1]);
    EndBlendMode();
    rlDrawRenderBatchActive();
    rlEnableDepthMask();
    bb_n[0] = bb_n[1] = 0;
}

/* ------------------------------------------------------------------ bloom post-process */
static void fx_bloom_composite(void) {
    Rectangle src = { 0, 0, (float)fx_w, (float)-fx_h };
    if (bloom_on) {
        float thr = fx_hdr ? 1.05f : 0.9f;
        SetShaderValue(bright_sh, L_thr, &thr, SHADER_UNIFORM_FLOAT);
        BeginTextureMode(bloom_a); ClearBackground(BLACK);
        BeginShaderMode(bright_sh); DrawTexturePro(scene_rt.texture, src, (Rectangle){ 0, 0, (float)(fx_w / 2), (float)(fx_h / 2) }, (Vector2){ 0 }, 0, WHITE); EndShaderMode();
        EndTextureMode();
        for (int pass = 0; pass < 1; pass++) {
            float dh[2] = { 1.0f / (fx_w / 2), 0 }, dv[2] = { 0, 1.0f / (fx_h / 2) };
            Rectangle hs = { 0, 0, (float)(fx_w / 2), (float)-(fx_h / 2) }, hd = { 0, 0, (float)(fx_w / 2), (float)(fx_h / 2) };
            BeginTextureMode(bloom_b); ClearBackground(BLACK);
            SetShaderValue(blur_sh, L_dir, dh, SHADER_UNIFORM_VEC2);
            BeginShaderMode(blur_sh); DrawTexturePro(bloom_a.texture, hs, hd, (Vector2){ 0 }, 0, WHITE); EndShaderMode();
            EndTextureMode();
            BeginTextureMode(bloom_a); ClearBackground(BLACK);
            SetShaderValue(blur_sh, L_dir, dv, SHADER_UNIFORM_VEC2);
            BeginShaderMode(blur_sh); DrawTexturePro(bloom_b.texture, hs, hd, (Vector2){ 0 }, 0, WHITE); EndShaderMode();
            EndTextureMode();
        }
    }
    /* composite: scene + bloom, ACES filmic tone map (highlights roll off instead of clipping) */
    float k = bloom_on ? 0.9f : 0.0f, expo = 1.08f;
    BeginShaderMode(comp_sh);
    SetShaderValueTexture(comp_sh, L_bloomtex, bloom_a.texture);
    SetShaderValue(comp_sh, L_bloomk, &k, SHADER_UNIFORM_FLOAT); SetShaderValue(comp_sh, L_expo, &expo, SHADER_UNIFORM_FLOAT);
    DrawTexturePro(scene_rt.texture, src, (Rectangle){ 0, 0, (float)fx_w, (float)fx_h }, (Vector2){ 0 }, 0, WHITE);
    EndShaderMode();
}
