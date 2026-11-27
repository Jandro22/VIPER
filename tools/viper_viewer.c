/* viper_viewer.c - standalone live 3D viewer + RL debugger for libviper (raylib, pure C, no Python / ONNX).
 * The blue jet is flown by the C99 tactical brain (core/src/viper_nn.c) or by the scripted tactician (toggle with T).
 * The red jets are flown by the scripted tactician, or by the same brain with --opponent brain (toggle with Y).
 *
 *   viper_viewer.exe [--weights path.bin] [--opponent brain|script] [--scenario traffic|bvr|wvr|sead|cas|mixed] [--level N]
 *                    [--seed S] [--smoke TICKS]
 *
 * Frame: libviper is NED (x=N, y=E, z=D); raylib is Y-up right-handed. NED(N,E,D) -> raylib (X=E, Y=-D, Z=-N) is a proper
 * rotation (det +1) so quaternion/handedness are preserved. All model geometry is built in the BODY frame (nose +X, right +Y,
 * belly +Z), rotated by the jet quaternion into NED and only then converted - so pitch/roll/yaw visuals equal the physics.
 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "raylib.h"
#define RAYMATH_STATIC_INLINE
#include "raymath.h"
#include "rlgl.h"
#include "viper_env.h"
#include "viper_math.h"
#include "viper_nn.h"
#include "viper_live.h"
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_dlz_lut.h"

#define PI_F 3.14159265f
#if defined(_WIN32)
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
#endif

/* All viewer shaders are embedded so the executable stays self-contained. */
static const char* TERRAIN_VS =
    "#version 330\n"
    "in vec3 vertexPosition;\n"
    "in vec3 vertexNormal;\n"
    "uniform mat4 mvp;\n"
    ""
    "out vec3 worldPos;\n"
    "out vec3 worldNormal;\n"
    "void main(){ worldPos=vertexPosition;"
    " worldNormal=normalize(vertexNormal); gl_Position=mvp*vec4(vertexPosition,1.0); }\n";

static const char* TERRAIN_FS =
    "#version 330\n"
    "in vec3 worldPos; in vec3 worldNormal;\n"
    "uniform vec3 uCameraPos; uniform vec3 uSunDir; uniform vec3 uFogColor;\n"
    "uniform float uSnowLine; uniform int uContours;\n"
    "out vec4 finalColor;\n"
    "float hash21(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n"
    "float valueNoise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);"
    " return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y); }\n"
    "void main(){\n"
    " vec3 N=normalize(worldNormal); float h=worldPos.y;\n"
    " vec3 valley=vec3(0.25,0.43,0.18), pine=vec3(0.075,0.19,0.12), slate=vec3(0.32,0.35,0.39), snow=vec3(0.92,0.95,0.98);\n"
    " vec3 base=mix(valley,pine,smoothstep(250.0,1450.0,h));\n"
    " float rock=1.0-smoothstep(0.80,0.88,N.y); base=mix(base,slate,rock);\n"
    " float cap=smoothstep(uSnowLine-70.0,uSnowLine+110.0,h); base=mix(base,snow,cap);\n"
    " float grain=valueNoise(worldPos.xz*0.035); base*=0.91+0.18*grain;\n"
    " float diffuse=max(dot(N,normalize(uSunDir)),0.0);\n"
    " vec3 skyAmbient=vec3(0.19,0.27,0.39), warmAmbient=vec3(0.43,0.36,0.25);\n"
    " vec3 hemi=mix(skyAmbient,warmAmbient,smoothstep(-0.25,0.9,N.y));\n"
    " vec3 lit=base*(hemi+vec3(0.78,0.70,0.58)*diffuse);\n"
    " if(uContours!=0){ float h250=h/250.0, h1000=h/1000.0;"
    " float w=max(fwidth(h250)*1.3,0.006), minorD=abs(fract(h250+0.5)-0.5);"
    " float minorLine=1.0-smoothstep(0.0,w,minorD);"
    " float majorD=abs(fract(h1000+0.5)-0.5), majorLine=1.0-smoothstep(0.0,max(fwidth(h1000)*1.5,0.006),majorD);"
    " lit=mix(lit,vec3(0.12,0.16,0.15),minorLine*0.28); lit=mix(lit,vec3(0.08,0.12,0.12),majorLine*0.64); }\n"
    " float d=distance(worldPos,uCameraPos); float fog=smoothstep(20000.0,80000.0,d);\n"
    " finalColor=vec4(mix(lit,uFogColor,clamp(fog,0.0,0.985)),1.0);\n"
    "}\n";

static const char* UNIT_VS =
    "#version 330\n"
    "in vec3 vertexPosition; in vec3 vertexNormal; in vec4 vertexColor;\n"
    "uniform mat4 mvp; out vec3 worldPos; out vec3 worldNormal; out vec4 tint;\n"
    "void main(){ worldPos=vertexPosition; worldNormal=normalize(vertexNormal); tint=vertexColor; gl_Position=mvp*vec4(vertexPosition,1.0); }\n";
static const char* UNIT_FS =
    "#version 330\n"
    "in vec3 worldPos; in vec3 worldNormal; in vec4 tint; uniform vec3 uCameraPos; uniform vec3 uSunDir; out vec4 finalColor;\n"
    "void main(){ vec3 N=normalize(worldNormal), L=normalize(uSunDir), V=normalize(uCameraPos-worldPos);"
    " float diff=max(dot(N,L),0.0); vec3 H=normalize(L+V); float spec=pow(max(dot(N,H),0.0),24.0)*0.22;"
    " vec3 amb=mix(vec3(0.15,0.20,0.28),vec3(0.34,0.29,0.22),max(N.y,0.0));"
    " finalColor=vec4(tint.rgb*(amb+vec3(0.78,0.72,0.63)*diff)+vec3(spec),tint.a); }\n";
static const char* BLAST_VS =
    "#version 330\n in vec3 vertexPosition; in vec2 vertexTexCoord; uniform mat4 mvp; out vec2 uv; void main(){uv=vertexTexCoord; gl_Position=mvp*vec4(vertexPosition,1.0);}";
static const char* BLAST_FS =
    "#version 330\n in vec2 uv; uniform float uAge; out vec4 finalColor; void main(){vec2 p=uv*2.0-1.0; float r=length(p); float n=sin(p.x*24.0+uAge*10.0)*sin(p.y*21.0-uAge*7.0)*0.08; float edge=1.0-smoothstep(0.65,0.98,r+n); float fade=1.0-smoothstep(0.35,1.0,uAge); vec3 c=mix(vec3(1.0,0.16,0.015),vec3(1.0,0.95,0.48),(1.0-smoothstep(0.05,0.75,r))); finalColor=vec4(c,edge*fade*0.9);}";
static Shader terrain_shader, unit_shader, blast_shader;
static int blast_age_loc = -1;
static Material terrain_material;
static Mesh terrain_mesh;
static int terrain_camera_loc=-1, terrain_sun_loc=-1, terrain_fog_loc=-1, terrain_snow_loc=-1, terrain_contour_loc=-1;
static int unit_camera_loc=-1, unit_sun_loc=-1;
static int topo_lines;
static const int TERRAIN_CELLS=128, TERRAIN_STRIDE=129, TERRAIN_VERTS=129*129;
static const char* SCEN_NAMES[6] = { "traffic", "bvr", "wvr", "sead", "cas", "mixed" };
static const char* REF_NAMES[VIPER_N_REF] = { "OWN_VEL", "TARGET_LOS", "LEAD", "CCIP", "ILS", "NOTCH_L", "NOTCH_R", "PUMP", "WAYPOINT", "CRANK_L", "CRANK_R" };
static const char* SPD_NAMES[VIPER_N_SPEED] = { "VREF", "340", "440", "540", "640 MIL", "MAX AB" };
#define VIEW_DT ((env.substeps ? env.substeps : 20) * VIPER_PHYS_DT)    /* seconds of simulation per brain decision */
static const char* WPN_NAMES[VIPER_N_WPN] = { "-", "AMRAAM", "AIM-9X", "HARM", "BOMB", "GUN" };
static const char* CM_NAMES[VIPER_N_CM] = { "-", "CHAFF", "FLARE", "BOTH" };
static const float SPEEDS[6] = { 0.25f, 0.5f, 1.0f, 2.0f, 4.0f, 8.0f };

/* ------------------------------------------------------------------ simulation host */
typedef struct { Vec3 pos; Quat q; } Pose;
static ViperEnv env;
static float obs_buf[4 * VIPER_OBS_DIM], fobs_buf[4 * VIPER_OBS_DIM], fpriv_buf[4 * VIPER_PRIV_DIM], rew_buf[4];
static int32_t act_buf[4 * VIPER_ACT_BRANCHES];
static unsigned char mask_buf[4 * VIPER_MASK_DIM];
static unsigned char term_buf[4], trunc_buf[4];
static ViperNN* nn;
static int32_t last_act[VIPER_ACT_BRANCHES];
static int use_nn = 1, red_nn = 0, scen_idx = 1, level = 2;
static ViperBrainPilot red_pilot, blue_pilot;
static unsigned seed = 1;
static Pose prev_j[VIPER_MAX_JETS], prev_m[VIPER_MAX_MISSILES], prev_t[VIPER_MAX_TRAFFIC];
#define TRAIL 240
typedef struct { Vector3 p[TRAIL]; int n, head; } Trail;
static Trail jtrail[VIPER_MAX_JETS], mtrail[VIPER_MAX_MISSILES];
static int episodes, successes;
typedef struct { Vector3 pos; float age; int active; } Blast;
static Blast blasts[32];


static Vector3 ned2r(Vec3 v) { Vector3 r = { v.y, -v.z, -v.x }; return r; }       /* NED -> raylib Y-up */
static void explode(Vector3 p, float scale);
static void add_blast(Vec3 pos) {
    explode(ned2r(pos), 1.0f);
    for (int i=0;i<32;i++) if (!blasts[i].active) { blasts[i]=(Blast){ned2r(pos),0,1}; return; }
}
static Vec3 body2ned(const Pose* p, float bx, float by, float bz, float s) { Vec3 w = qrot(p->q, v3(bx * s, by * s, bz * s)); return v3add(p->pos, w); }
static Vector3 body2r(const Pose* p, float bx, float by, float bz, float s) { return ned2r(body2ned(p, bx, by, bz, s)); }

static void trail_push(Trail* t, Vector3 p) { t->p[t->head] = p; t->head = (t->head + 1) % TRAIL; if (t->n < TRAIL) t->n++; }
static void clear_trails(void) { memset(jtrail, 0, sizeof(jtrail)); memset(mtrail, 0, sizeof(mtrail)); }

static void sim_reset(void) {
    memset(act_buf, 0, sizeof(act_buf));
    env.observations = obs_buf; env.final_observations = fobs_buf; env.final_privileged = fpriv_buf; env.actions = act_buf;
    env.rewards = rew_buf; env.terminals = term_buf; env.truncations = trunc_buf; env.heightmap = NULL; env.masks = mask_buf;
    viper_env_init(&env, seed * 2654435761u + 7u, 1, scen_idx, level);
    viper_env_reset(&env);                     /* clean episode start (init staggers the tick for vectorised training) */
    env.tick = 0;
    viper_env_write_obs(&env);
    viper_brain_pilot_init(&red_pilot, nn); viper_brain_pilot_init(&blue_pilot, nn);
    viper_set_red_hook(&env, red_nn && nn ? viper_brain_hook : NULL, &red_pilot);
    clear_trails(); memset(blasts,0,sizeof(blasts));
    for (int i = 0; i < VIPER_MAX_JETS; i++) { prev_j[i].pos = env.jets[i].rb.pos; prev_j[i].q = env.jets[i].rb.q; }
    for (int i = 0; i < VIPER_MAX_MISSILES; i++) { prev_m[i].pos = env.missiles[i].pos; prev_m[i].q = qmake(1, 0, 0, 0); }
    for (int i = 0; i < VIPER_MAX_TRAFFIC; i++) { prev_t[i].pos = env.traffic[i].rb.pos; prev_t[i].q = env.traffic[i].rb.q; }
}

static void snapshot_prev(void) {
    for (int i = 0; i < VIPER_MAX_JETS; i++) { prev_j[i].pos = env.jets[i].rb.pos; prev_j[i].q = env.jets[i].rb.q; }
    for (int i = 0; i < VIPER_MAX_MISSILES; i++) prev_m[i].pos = env.missiles[i].pos;
    for (int i = 0; i < VIPER_MAX_TRAFFIC; i++) { prev_t[i].pos = env.traffic[i].rb.pos; prev_t[i].q = env.traffic[i].rb.q; }
}

static const char* blue_pilot_name(void) {
    if (!use_nn || !nn) return "scripted tactician";
    if ((blue_pilot.script_modes >> env.agent[0].intent.mode) & 1u) return "scripted CAS fallback";
    return "C99 tactical brain (5 Hz)";
}

static void sim_tick(void) {
    snapshot_prev();
    uint8_t ja[VIPER_MAX_JETS], sa[VIPER_MAX_SAMS], ga[VIPER_MAX_GROUND]; float health[VIPER_MAX_JETS];
    for(int i=0;i<VIPER_MAX_JETS;i++) { ja[i]=env.jets[i].alive; health[i]=env.jets[i].health; }
    for(int i=0;i<VIPER_MAX_SAMS;i++) sa[i]=env.sams[i].alive;
    for(int i=0;i<VIPER_MAX_GROUND;i++) ga[i]=env.ground[i].alive;
    if (use_nn && nn) viper_brain_hook(&env, 0, act_buf, &blue_pilot);   /* brain, or the script where it is better */
    else viper_autopilot_action(&env, 0, act_buf);
    memcpy(last_act, act_buf, sizeof(last_act));
    viper_env_step(&env);
    if (term_buf[0] && env.log.last_crash == CRASH_SHOT) add_blast(prev_j[0].pos);
    if (!term_buf[0] && !trunc_buf[0]) {
        for(int i=0;i<VIPER_MAX_JETS;i++) if(ja[i] && (!env.jets[i].alive || env.jets[i].health < health[i])) add_blast(prev_j[i].pos);
        for(int i=0;i<VIPER_MAX_SAMS;i++) if(sa[i] && !env.sams[i].alive) add_blast(env.sams[i].pos);
        for(int i=0;i<VIPER_MAX_GROUND;i++) if(ga[i] && !env.ground[i].alive) add_blast(env.ground[i].pos);
    }
    for (int i = 0; i < env.n_jets; i++) if (env.jets[i].alive) trail_push(&jtrail[i], ned2r(env.jets[i].rb.pos));
    for (int i = 0; i < VIPER_MAX_MISSILES; i++) { if (env.missiles[i].active) trail_push(&mtrail[i], ned2r(env.missiles[i].pos)); else mtrail[i].n = 0; }
    if (term_buf[0] || trunc_buf[0]) {                       /* env auto-reset: new episode */
        episodes++; if (env.last_episode_success) successes++;
        viper_brain_pilot_init(&blue_pilot, nn);
        viper_brain_pilot_init(&red_pilot, nn);
        clear_trails(); snapshot_prev();
    }
}

/* ------------------------------------------------------------------ drawing helpers */
static Pose lerp_pose(Pose a, Pose b, float f) {
    Pose r; r.pos = v3add(a.pos, v3scale(v3sub(b.pos, a.pos), f));
    float d = a.q.w * b.q.w + a.q.x * b.q.x + a.q.y * b.q.y + a.q.z * b.q.z; float s = d < 0 ? -1.0f : 1.0f;
    Quat q = qmake(a.q.w + (s * b.q.w - a.q.w) * f, a.q.x + (s * b.q.x - a.q.x) * f, a.q.y + (s * b.q.y - a.q.y) * f, a.q.z + (s * b.q.z - a.q.z) * f);
    float n = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z) + 1e-9f; q.w /= n; q.x /= n; q.y /= n; q.z /= n; r.q = q; return r;
}
static void tri(Vector3 a, Vector3 b, Vector3 c, Color col) {
    Vector3 n=Vector3CrossProduct(Vector3Subtract(b,a),Vector3Subtract(c,a));
    float nl=sqrtf(n.x*n.x+n.y*n.y+n.z*n.z)+1.0e-8f; n.x/=nl; n.y/=nl; n.z/=nl;
    rlBegin(RL_TRIANGLES); rlColor4ub(col.r,col.g,col.b,col.a); rlNormal3f(n.x,n.y,n.z);
    rlVertex3f(a.x,a.y,a.z); rlVertex3f(b.x,b.y,b.z); rlVertex3f(c.x,c.y,c.z); rlEnd();
}
static Color shade(Color c, float k) { return (Color){ (unsigned char)fminf(255, c.r * k), (unsigned char)fminf(255, c.g * k), (unsigned char)fminf(255, c.b * k), c.a }; }
static Color mix_color(Color a, Color b, float t) {
    t = fmaxf(0.0f, fminf(1.0f, t));
    return (Color){ (unsigned char)(a.r + (b.r - a.r) * t), (unsigned char)(a.g + (b.g - a.g) * t),
                    (unsigned char)(a.b + (b.b - a.b) * t), 255 };
}

static void renderer_init(void) {
    terrain_shader=LoadShaderFromMemory(TERRAIN_VS,TERRAIN_FS);
    unit_shader=LoadShaderFromMemory(UNIT_VS,UNIT_FS);
    blast_shader=LoadShaderFromMemory(BLAST_VS,BLAST_FS);
    if (!IsShaderValid(blast_shader)) fprintf(stderr,"ERROR: blast shader invalid; using colored fallback\n");
    blast_age_loc=GetShaderLocation(blast_shader,"uAge");
    terrain_material=LoadMaterialDefault();
    if (IsShaderValid(terrain_shader)) terrain_material.shader=terrain_shader;
    else fprintf(stderr,"ERROR: terrain shader invalid; using default shader\n");
    if (!IsShaderValid(unit_shader)) fprintf(stderr,"ERROR: unit shader invalid; using default shader\n");
    terrain_material.maps[MATERIAL_MAP_DIFFUSE].color=WHITE;
    terrain_camera_loc=GetShaderLocation(terrain_shader,"uCameraPos");
    terrain_sun_loc=GetShaderLocation(terrain_shader,"uSunDir");
    terrain_fog_loc=GetShaderLocation(terrain_shader,"uFogColor");
    terrain_snow_loc=GetShaderLocation(terrain_shader,"uSnowLine");
    terrain_contour_loc=GetShaderLocation(terrain_shader,"uContours");
    unit_camera_loc=GetShaderLocation(unit_shader,"uCameraPos"); unit_sun_loc=GetShaderLocation(unit_shader,"uSunDir");

    terrain_mesh.vertexCount=TERRAIN_VERTS; terrain_mesh.triangleCount=TERRAIN_CELLS*TERRAIN_CELLS*2;
    terrain_mesh.vertices=MemAlloc((unsigned int)(TERRAIN_VERTS*3*sizeof(float)));
    terrain_mesh.normals=MemAlloc((unsigned int)(TERRAIN_VERTS*3*sizeof(float)));
    terrain_mesh.indices=MemAlloc((unsigned int)(terrain_mesh.triangleCount*3*sizeof(unsigned short)));
    int q=0;
    for(int i=0;i<TERRAIN_CELLS;i++) for(int j=0;j<TERRAIN_CELLS;j++) {
        unsigned short a=(unsigned short)(i*TERRAIN_STRIDE+j), b=(unsigned short)((i+1)*TERRAIN_STRIDE+j);
        unsigned short c=(unsigned short)(i*TERRAIN_STRIDE+j+1), d=(unsigned short)((i+1)*TERRAIN_STRIDE+j+1);
        terrain_mesh.indices[q++]=a; terrain_mesh.indices[q++]=c; terrain_mesh.indices[q++]=b;
        terrain_mesh.indices[q++]=c; terrain_mesh.indices[q++]=d; terrain_mesh.indices[q++]=b;
    }
    UploadMesh(&terrain_mesh,true);

}

static void renderer_unload(void) {
    UnloadMesh(terrain_mesh); UnloadMaterial(terrain_material);
    /* UnloadMaterial releases terrain_shader in this raylib build. */
    if (IsShaderValid(unit_shader)) UnloadShader(unit_shader);
    if (IsShaderValid(blast_shader)) UnloadShader(blast_shader);
}

static Vector3 viewer_sun_dir(void) {
    Vector3 s={-0.38f,0.42f,-0.78f}; float n=sqrtf(s.x*s.x+s.y*s.y+s.z*s.z)+1.0e-8f;
    return (Vector3){s.x/n,s.y/n,s.z/n};
}

/* low-poly F-16 in body coordinates (m); s = visual scale */
static void draw_jet(const Pose* p, Color col, float s, float ab, float power) {
    #define B(x, y, z) body2r(p, x, y, z, s)
    Vector3 nose = B(8.0f, 0, 0.2f), tail = B(-7.0f, 0, 0), top = B(1.0f, 0, -1.3f), bot = B(1.0f, 0, 1.0f), lf = B(1.0f, -0.9f, 0), rt = B(1.0f, 0.9f, 0);
    Vector3 top2 = B(-4.0f, 0, -0.9f), bot2 = B(-4.0f, 0, 0.7f), lf2 = B(-4.0f, -0.7f, 0), rt2 = B(-4.0f, 0.7f, 0);
    tri(nose, top, rt, col); tri(nose, rt, bot, shade(col, 0.8f)); tri(nose, bot, lf, shade(col, 0.7f)); tri(nose, lf, top, shade(col, 0.9f));
    tri(top, top2, rt2, shade(col, 1.1f)); tri(top, rt2, rt, col); tri(rt, rt2, bot2, shade(col, 0.8f)); tri(rt, bot2, bot, shade(col, 0.75f));
    tri(bot, bot2, lf2, shade(col, 0.7f)); tri(bot, lf2, lf, shade(col, 0.7f)); tri(lf, lf2, top2, shade(col, 0.9f)); tri(lf, top2, top, col);
    tri(top2, tail, rt2, shade(col, 1.0f)); tri(rt2, tail, bot2, shade(col, 0.8f)); tri(bot2, tail, lf2, shade(col, 0.7f)); tri(lf2, tail, top2, shade(col, 0.9f));
    /* Raised canopy and chin intake give the fuselage a readable profile. */
    Color glass = { 75, 132, 159, 255 };
    tri(B(4.0f,0,-0.65f), B(0.2f,-0.55f,-1.05f), B(0.5f,0,-1.8f), glass);
    tri(B(4.0f,0,-0.65f), B(0.5f,0,-1.8f), B(0.2f,0.55f,-1.05f), shade(glass,0.8f));
    tri(B(2.5f,-0.6f,0.8f), B(2.5f,0.6f,0.8f), B(-1.5f,0,1.7f), (Color){38,43,49,255});
    Color wing = shade(col, 0.85f);
    for (int sd = -1; sd <= 1; sd += 2) {                                     /* swept delta wings + stabilators */
        Vector3 w0 = B(2.5f, 0.8f * sd, 0.15f), w1 = B(-4.5f, 0.8f * sd, 0.15f), w2 = B(-4.5f, 4.6f * sd, 0.15f), w3 = B(0.0f, 0.8f * sd, 0.15f);
        tri(w3, w1, w2, wing); tri(w2, w1, w3, shade(wing, 0.7f)); (void)w0;
        Vector3 s0 = B(-5.0f, 0.8f * sd, 0.2f), s1 = B(-7.2f, 0.8f * sd, 0.2f), s2 = B(-7.6f, 2.8f * sd, 0.2f);
        tri(s0, s1, s2, wing); tri(s2, s1, s0, shade(wing, 0.7f));
    }
    Vector3 f0 = B(-2.5f, 0, -0.9f), f1 = B(-7.0f, 0, -0.9f), f2 = B(-7.2f, 0, -3.6f);                     /* vertical fin */
    tri(f0, f1, f2, shade(col, 1.15f)); tri(f2, f1, f0, shade(col, 0.8f));
    if (power > 0.05f) {                                                                                    /* afterburner / exhaust cone */
        float len = (ab > 0.3f) ? 4.0f + 6.0f * ab : 2.0f * power; Color fc = (ab > 0.3f) ? (Color){ 255, 150, 40, 230 } : (Color){ 120, 160, 255, 160 };
        Vector3 e0 = B(-7.0f, 0, 0), e1 = B(-7.0f - len, 0, 0), a1 = B(-7.0f, 0.5f, 0), a2 = B(-7.0f, -0.5f, 0), a3 = B(-7.0f, 0, 0.5f), a4 = B(-7.0f, 0, -0.5f);
        tri(a1, e1, a3, fc); tri(a3, e1, a2, fc); tri(a2, e1, a4, fc); tri(a4, e1, a1, fc); (void)e0;
    }
    #undef B
}

static void draw_trail(const Trail* t, Color c) {
    for (int k = 1; k < t->n; k++) {
        int i0 = (t->head - 1 - k + 2 * TRAIL) % TRAIL, i1 = (t->head - k + 2 * TRAIL) % TRAIL;
        Color cc = c; cc.a = (unsigned char)(200 * (1.0f - (float)k / (float)t->n)); DrawLine3D(t->p[i1], t->p[i0], cc);
    }
}

static Vector3 norm3(Vector3 v) { float n=sqrtf(v.x*v.x+v.y*v.y+v.z*v.z)+1.0e-8f; return (Vector3){v.x/n,v.y/n,v.z/n}; }
static void draw_trail_ribbon(const Trail* t, Color color, Vector3 camera, float width, Vector3 subject, float gap) {
    int count=t->n<100?t->n:100;
    for(int k=1;k<count;k++) {
        int i0=(t->head-1-k+2*TRAIL)%TRAIL, i1=(t->head-k+2*TRAIL)%TRAIL;
        Vector3 old=t->p[i0], now=t->p[i1];
        if (Vector3Distance(now,subject)<gap) continue;
        Vector3 tangent=norm3(Vector3Subtract(now,old));
        Vector3 mid=Vector3Scale(Vector3Add(old,now),0.5f), view=norm3(Vector3Subtract(camera,mid));
        Vector3 side=norm3(Vector3CrossProduct(tangent,view));
        float w=width*(0.55f+0.45f*(1.0f-(float)k/(float)count));
        Vector3 oL=Vector3Add(old,Vector3Scale(side,w)), oR=Vector3Subtract(old,Vector3Scale(side,w));
        Vector3 nL=Vector3Add(now,Vector3Scale(side,w*0.72f)), nR=Vector3Subtract(now,Vector3Scale(side,w*0.72f));
        Color c=color; c.a=(unsigned char)(190.0f*(1.0f-(float)k/(float)count));
        tri(oL,oR,nL,c); tri(oR,nR,nL,c);
    }
}

static float aircraft_scale(Vector3 p, Vector3 camera) {
    /* Keep distant aircraft legible while retaining normal physical size nearby. */
    return fminf(600.0f, fmaxf(1.0f, Vector3Distance(p,camera)/150.0f));
}
static float object_scale(Vector3 p, Vector3 camera, float distance_per_scale, float max_scale) {
    return fminf(max_scale, fmaxf(1.0f, Vector3Distance(p,camera)/distance_per_scale));
}
/* Camera-facing strips retain a visible width without relying on GL line width. */
static void bold_segment(Vector3 a, Vector3 b, Vector3 camera, float width, Color c) {
    Vector3 side=norm3(Vector3CrossProduct(Vector3Subtract(b,a),Vector3Subtract(camera,a)));
    side=Vector3Scale(side,width);
    Vector3 al=Vector3Add(a,side), ar=Vector3Subtract(a,side);
    Vector3 bl=Vector3Add(b,side), br=Vector3Subtract(b,side);
    tri(al,ar,bl,c); tri(ar,br,bl,c);
}
static void draw_sam_site(Vector3 p, Color color, float scale, float phase) {
    DrawCube((Vector3){p.x,p.y+2.0f*scale,p.z},32.0f*scale,4.0f*scale,32.0f*scale,(Color){54,57,59,255});
    for(int k=0;k<4;k++) {
        float a=phase*0.12f+(float)k*(PI_F*0.5f);
        Vector3 b={p.x+cosf(a)*7.0f*scale,p.y+5.0f*scale,p.z+sinf(a)*7.0f*scale};
        Vector3 e={p.x+cosf(a)*19.0f*scale,p.y+16.0f*scale,p.z+sinf(a)*19.0f*scale};
        DrawCylinderEx(b,e,2.1f*scale,1.35f*scale,8,(Color){90,100,85,255});
        Vector3 tip=Vector3Add(e,Vector3Scale(norm3(Vector3Subtract(e,b)),3.0f*scale));
        DrawCylinderEx(e,tip,1.35f*scale,0.0f,8,color);
    }
    Vector3 mast0={p.x,p.y+4.0f*scale,p.z}, mast1={p.x,p.y+24.0f*scale,p.z};
    DrawCylinderEx(mast0,mast1,1.2f*scale,0.75f*scale,8,(Color){80,83,83,255});
    float a=phase*1.4f; Vector3 face={cosf(a),0.22f,sinf(a)};
    Vector3 dish0={mast1.x-face.x*0.8f*scale,mast1.y-face.y*0.8f*scale,mast1.z-face.z*0.8f*scale};
    Vector3 dish1={mast1.x+face.x*0.8f*scale,mast1.y+face.y*0.8f*scale,mast1.z+face.z*0.8f*scale};
    DrawCylinderEx(dish0,dish1,6.0f*scale,6.0f*scale,10,(Color){179,187,188,255});
}

static void draw_terrain(Vec3 focus, Vector3 camera) {
    const float cell=400.0f, radius=0.5f*TERRAIN_CELLS*cell;
    float gx=floorf(focus.x/cell)*cell-(TERRAIN_CELLS/2)*cell;
    float gy=floorf(focus.y/cell)*cell-(TERRAIN_CELLS/2)*cell;
    static float hgt[129][129]; float top=-1.0e30f;
    for(int i=0;i<=TERRAIN_CELLS;i++) for(int j=0;j<=TERRAIN_CELLS;j++) {
        float h=viper_ground_height(&env.world,gx+i*cell,gy+j*cell); hgt[i][j]=h; if(h>top) top=h;
        int v=(i*TERRAIN_STRIDE+j)*3;
        terrain_mesh.vertices[v+0]=gy+j*cell; terrain_mesh.vertices[v+1]=h; terrain_mesh.vertices[v+2]=-(gx+i*cell);
    }
    for(int i=0;i<=TERRAIN_CELLS;i++) for(int j=0;j<=TERRAIN_CELLS;j++) {
        int il=i>0?i-1:i, ir=i<TERRAIN_CELLS?i+1:i, jl=j>0?j-1:j, jr=j<TERRAIN_CELLS?j+1:j;
        float dh_dn=(hgt[ir][j]-hgt[il][j])/(float)(ir-il?ir-il:1)/cell;
        float dh_de=(hgt[i][jr]-hgt[i][jl])/(float)(jr-jl?jr-jl:1)/cell;
        Vector3 n={-dh_de,1.0f,dh_dn}; float nl=sqrtf(n.x*n.x+n.y*n.y+n.z*n.z)+1.0e-8f;
        int v=(i*TERRAIN_STRIDE+j)*3;
        terrain_mesh.normals[v+0]=n.x/nl; terrain_mesh.normals[v+1]=n.y/nl; terrain_mesh.normals[v+2]=n.z/nl;
    }
    UpdateMeshBuffer(terrain_mesh,0,terrain_mesh.vertices,TERRAIN_VERTS*3*(int)sizeof(float),0);
    UpdateMeshBuffer(terrain_mesh,2,terrain_mesh.normals,TERRAIN_VERTS*3*(int)sizeof(float),0);
    Vector3 sun=viewer_sun_dir(); float cam[3]={camera.x,camera.y,camera.z}, sunv[3]={sun.x,sun.y,sun.z};
    float fog[3]={0.55f,0.72f,0.86f}, snowline=fmaxf(1650.0f,top-240.0f); int contours=topo_lines;
    SetShaderValue(terrain_shader,terrain_camera_loc,cam,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_sun_loc,sunv,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_fog_loc,fog,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_snow_loc,&snowline,SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain_shader,terrain_contour_loc,&contours,SHADER_UNIFORM_INT);
    (void)radius;
    DrawMesh(terrain_mesh,terrain_material,MatrixIdentity());
}

static void draw_runway(void) {
    const Airfield* a = &env.runway; float ch = cosf(a->heading), sh = sinf(a->heading), hw = a->width * 0.5f; float gh = viper_ground_height(&env.world, a->threshold.x, a->threshold.y) + 0.6f;
    #define RW(al, cr) ((Vector3){ a->threshold.y + (al) * sh + (cr) * ch, gh, -(a->threshold.x + (al) * ch - (cr) * sh) })
    Color asph = { 38, 38, 42, 255 };
    DrawTriangle3D(RW(0, -hw), RW(a->length, -hw), RW(0, hw), asph); DrawTriangle3D(RW(0, hw), RW(a->length, -hw), RW(a->length, hw), asph);
    DrawTriangle3D(RW(0, -hw), RW(0, hw), RW(a->length, -hw), asph); DrawTriangle3D(RW(0, hw), RW(a->length, hw), RW(a->length, -hw), asph);
    for (float al = 30; al < a->length - 30; al += 60) DrawLine3D(RW(al, 0), RW(al + 30, 0), RAYWHITE);
    for (int k = -3; k <= 3; k++) { if (!k) continue; DrawLine3D(RW(4, k * 5.0f), RW(34, k * 5.0f), RAYWHITE); DrawLine3D(RW(a->length - 34, k * 5.0f), RW(a->length - 4, k * 5.0f), RAYWHITE); }
    #undef RW
}

static void draw_ring(Vector3 c, float r, Color col) { rlPushMatrix(); rlTranslatef(c.x, c.y, c.z); rlRotatef(90, 1, 0, 0); DrawCircle3D((Vector3){ 0, 0, 0 }, r, (Vector3){ 1, 0, 0 }, 90, col); rlPopMatrix(); }

static void draw_world(float f, int overlay, float scale, Vector3 camera) {
    scale = 1.0f; /* ground models use physical dimensions, independent of camera mode */
    draw_runway();
    for (int i = 0; i < VIPER_MAX_GROUND; i++) {
        const GroundUnit* g = &env.ground[i]; if (!g->alive && g->type > GU_FRIENDLY_TROOPS) continue; if (g->pos.x == 0 && g->pos.y == 0 && !g->alive) continue;
        if (!g->alive) continue;
        Vector3 p = ned2r(g->pos); scale=object_scale(p,camera,1200.0f,12.0f); p.y = viper_ground_height(&env.world, g->pos.x, g->pos.y) + 4.0f * scale * 0.3f;
        Color c = g->type == GU_HOSTILE_ARMOR ? (Color){ 190, 60, 40, 255 } : g->type == GU_HOSTILE_AAA ? (Color){ 220, 120, 30, 255 } : (Color){ 60, 200, 80, 255 };
        DrawCube(p, 18 * scale * 0.3f, 5 * scale * 0.3f, 10 * scale * 0.3f, c);
        if(g->type==GU_HOSTILE_AAA) {
            Vector3 top={p.x,p.y+4.0f*scale*0.3f,p.z}; Vector3 muzzle={p.x+8.0f*scale*0.3f,p.y+8.0f*scale*0.3f,p.z};
            DrawCylinderEx(top,muzzle,1.5f*scale*0.3f,0.9f*scale*0.3f,7,(Color){86,85,75,255});
        } else DrawCylinder((Vector3){p.x,p.y+3.5f*scale*0.3f,p.z},3.2f*scale*0.3f,2.0f*scale*0.3f,3.0f*scale*0.3f,8,(Color){95,87,65,255});
    }
    for (int i = 0; i < VIPER_MAX_SAMS; i++) {
        const SamState* s = &env.sams[i]; if (!s->alive) continue;
        Vector3 p = ned2r(s->pos); p.y = viper_ground_height(&env.world, s->pos.x, s->pos.y) + 12.0f;
        Color c = s->state == SAM_LAUNCH ? RED : s->state == SAM_TRACK ? ORANGE : s->state == SAM_SEARCH ? YELLOW : (Color){ 130, 40, 40, 255 };
        p.y -= 12.0f; draw_sam_site(p,c,object_scale(p,camera,900.0f,18.0f),env.time_s+(float)i*1.7f);
        draw_ring(p, 35000.0f, (Color){ 255, 40, 40, 70 }); draw_ring(p, 20000.0f, (Color){ 255, 60, 40, 50 });
        if (overlay && s->state >= SAM_SEARCH) {                                         /* active radar cone toward the blue jet + LOS ray */
            Vec3 bp = env.jets[0].rb.pos; Vec3 sp = s->pos; sp.z -= 12.0f;
            int clear = viper_los_clear(&env.world, sp, bp);
            DrawLine3D(p, ned2r(bp), clear ? (Color){ 255, 80, 80, 255 } : (Color){ 90, 90, 90, 255 });
        }
    }
    for (int i = 0; i < VIPER_MAX_TRAFFIC; i++) if (env.traffic[i].active) { Pose pp = lerp_pose(prev_t[i], (Pose){ env.traffic[i].rb.pos, env.traffic[i].rb.q }, f); draw_jet(&pp, (Color){ 170, 170, 175, 255 }, aircraft_scale(ned2r(pp.pos),camera), 0, 0.3f); }
    for (int i = 0; i < env.n_jets; i++) {
        const JetState* j = &env.jets[i]; if (!j->alive) continue;
        Pose pp = lerp_pose(prev_j[i], (Pose){ j->rb.pos, j->rb.q }, f);
        float js=aircraft_scale(ned2r(pp.pos),camera);
        draw_trail_ribbon(&jtrail[i], j->team == 0 ? (Color){ 90, 190, 255, 255 } : (Color){ 255, 95, 85, 255 }, camera, fmaxf(0.5f,Vector3Distance(ned2r(pp.pos),camera)*0.00045f), ned2r(pp.pos), 12.0f*js);
        draw_jet(&pp, j->team == 0 ? (Color){ 60, 130, 235, 255 } : (Color){ 225, 60, 60, 255 }, js, j->ab, j->power);
        if (overlay) {
            Vector3 c0 = ned2r(pp.pos), c1 = ned2r(v3add(pp.pos, v3scale(j->rb.vel, 6.0f)));
            Vector3 start=Vector3Add(c0,Vector3Scale(norm3(Vector3Subtract(c1,c0)),12.0f*js));
            bold_segment(start, c1, camera, fmaxf(0.5f,Vector3Distance(c0,camera)*0.0005f), GREEN);
            if (j->radar_on && j->team == 0) { Vec3 fwd = qrot(pp.q, v3(1, 0, 0)); for (int k = 0; k < 8; k++) { float a = k * PI_F / 4; Vec3 d = qrot(pp.q, v3(cosf(1.0f) * 1.0f, sinf(1.0f) * cosf(a), sinf(1.0f) * sinf(a))); (void)fwd; DrawLine3D(c0, ned2r(v3add(pp.pos, v3scale(d, 15000.0f))), (Color){ 60, 220, 255, 80 }); } }
        }
    }
    for (int i = 0; i < VIPER_MAX_MISSILES; i++) {
        const MissileState* m = &env.missiles[i]; if (!m->active) continue;
        Vec3 p = v3add(prev_m[i].pos, v3scale(v3sub(m->pos, prev_m[i].pos), f));
        Color c = m->type == MSL_BOMB ? (Color){ 230, 200, 60, 255 } : (m->team == 0 ? (Color){ 75, 220, 255, 255 } : (Color){ 255, 65, 35, 255 });
        Vector3 center=ned2r(p), dir=norm3(ned2r(m->vel)); float s=object_scale(center,camera,500.0f,80.0f);
        float cue_width=fmaxf(0.8f,Vector3Distance(center,camera)*0.0007f);
        draw_trail_ribbon(&mtrail[i],c,camera,cue_width,center,10.0f*s);
        if (overlay) { float start=8.0f*s; Vector3 ahead=Vector3Add(center,Vector3Scale(dir,start+500.0f)); bold_segment(Vector3Add(center,Vector3Scale(dir,start)),ahead,camera,cue_width,c); }
        Vector3 tail=Vector3Subtract(center,Vector3Scale(dir,3.4f*s));
        Vector3 nose=Vector3Add(center,Vector3Scale(dir,3.4f*s));
        DrawCylinderEx(tail,nose,0.85f*s,0.56f*s,8,c);
        DrawCylinderEx(nose,Vector3Add(nose,Vector3Scale(dir,2.1f*s)),0.56f*s,0.0f,8,shade(c,1.25f));
        DrawCylinderEx(tail,Vector3Subtract(tail,Vector3Scale(dir,2.3f*s)),0.52f*s,0.0f,7,(Color){255,154,54,210});
        Vector3 axis=fabsf(dir.y)<0.9f?(Vector3){0,1,0}:(Vector3){1,0,0};
        Vector3 side=norm3(Vector3CrossProduct(dir,axis)), up=norm3(Vector3CrossProduct(dir,side));
        for(int fin=0;fin<4;fin++) {
            Vector3 radial=fin==0?side:fin==1?Vector3Negate(side):fin==2?up:Vector3Negate(up);
            tri(Vector3Add(tail,Vector3Scale(dir,2.0f*s)),tail,Vector3Add(tail,Vector3Scale(radial,2.0f*s)),shade(c,0.8f));
        }
    }
}

static void draw_blasts(Camera3D camera, float dt) {
    Vector3 forward=norm3(Vector3Subtract(camera.target,camera.position));
    Vector3 right=norm3(Vector3CrossProduct(forward,camera.up));
    Vector3 up=norm3(Vector3CrossProduct(right,forward));
    for(int i=0;i<32;i++) if(blasts[i].active) {
        Blast* b=&blasts[i]; b->age+=dt; if(b->age>=1.5f) { b->active=0; continue; }
        float t=b->age/1.5f, radius=fmaxf(35.0f,Vector3Distance(camera.position,b->pos)*0.012f)*(0.5f+t);
        if(IsShaderValid(blast_shader)) {
            SetShaderValue(blast_shader,blast_age_loc,&t,SHADER_UNIFORM_FLOAT);
            rlDrawRenderBatchActive(); BeginShaderMode(blast_shader); rlDrawRenderBatchActive();
            Vector3 r=Vector3Scale(right,radius), u=Vector3Scale(up,radius), p=b->pos;
            Vector3 v[4]={Vector3Subtract(Vector3Subtract(p,r),u),Vector3Add(Vector3Subtract(p,u),r),Vector3Add(Vector3Add(p,r),u),Vector3Add(Vector3Subtract(p,r),u)};
            rlSetTexture(rlGetTextureIdDefault()); rlBegin(RL_QUADS); rlColor4ub(255,255,255,255);
            rlTexCoord2f(0,1); rlVertex3f(v[0].x,v[0].y,v[0].z); rlTexCoord2f(1,1); rlVertex3f(v[1].x,v[1].y,v[1].z);
            rlTexCoord2f(1,0); rlVertex3f(v[2].x,v[2].y,v[2].z); rlTexCoord2f(0,0); rlVertex3f(v[3].x,v[3].y,v[3].z); rlEnd();
            rlDrawRenderBatchActive(); EndShaderMode(); rlDrawRenderBatchActive();
        } else DrawSphere(b->pos,radius,(Color){255,115,20,(unsigned char)(220*(1-t))});
    }
}

/* ------------------------------------------------------------------ HUD */
static int rwr_max(void) { int m = 0; for (int c = 0; c < VIPER_MAX_MISSILES + 40; c++) if (env.rwr[0][c] > m) m = env.rwr[0][c]; return m; }
static int gcas_active(const JetState* j) {
    if (j->wow || j->gear_pos >= 0.5f || j->rb.vel.z <= 1.0f) return 0;
    float vz = j->rb.vel.z, need = 1.4f * vz * vz / (2.0f * 5.0f * VIPER_G0) + 0.6f * vz + 80.0f; return j->agl < need;
}
static const char* mission_brief[6]={"TRAFFIC: follow the runway and ATC", "BVR: engage enemy aircraft at range", "WVR: close-range air combat", "SEAD: suppress enemy SAM sites", "CAS: attack hostile ground units", "MIXED: follow current mission intent"};
static void draw_legend(void) {
    int friendly=0, hostile=0;
    for(int i=0;i<VIPER_MAX_MISSILES;i++) if(env.missiles[i].active) { if(env.missiles[i].team==0) friendly++; else hostile++; }
    int x=GetScreenWidth()-330, y=40;
    DrawRectangle(x-10,y-8,330,100,(Color){0,0,0,175});
    DrawText(mission_brief[scen_idx],x,y,16,RAYWHITE); y+=23;
    DrawText(TextFormat("CYAN friendly missiles: %d",friendly),x,y,16,(Color){75,220,255,255}); y+=21;
    DrawText(TextFormat("RED enemy missiles: %d",hostile),x,y,16,(Color){255,90,65,255}); y+=21;
    DrawText("BLUE friendly aircraft  |  RED enemy",x,y,15,LIGHTGRAY);
}
static void draw_missile_labels(Camera3D cam) {
    const char* names[]={"", "AMRAAM", "AIM-9X", "HARM", "SAM", "BOMB"};
    for(int i=0;i<VIPER_MAX_MISSILES;i++) {
        const MissileState* m=&env.missiles[i]; if(!m->active) continue;
        Vector3 p=ned2r(m->pos), toward=Vector3Subtract(p,cam.position);
        if(Vector3DotProduct(toward,Vector3Subtract(cam.target,cam.position))<=0) continue;
        Vector2 screen=GetWorldToScreen(p,cam);
        if(screen.x<0 || screen.y<0 || screen.x>GetScreenWidth()-150 || screen.y>GetScreenHeight()-24) continue;
        Color c=m->team==0?(Color){75,220,255,255}:(Color){255,85,55,255};
        const char* name=m->type<6?names[m->type]:"MISSILE";
        const char* label=TextFormat("%s %s",m->team==0?"FRIENDLY":"HOSTILE",name);
        int x=(int)screen.x+8,y=(int)screen.y-18;
        DrawRectangle(x-3,y-2,MeasureText(label,14)+6,18,(Color){0,0,0,175}); DrawText(label,x,y,14,c);
    }
}
static void draw_hud(int paused, int speed_i, int cam_mode, int overlay) {
    const JetState* j = &env.jets[0]; char b[200]; int y = 8, x = 10; const int fs = 18;
    #define LINE(...) do { snprintf(b, sizeof b, __VA_ARGS__); DrawText(b, x, y, fs, RAYWHITE); y += fs + 3; } while (0)
    DrawRectangle(0, 0, 460, 470, (Color){ 0, 0, 0, 140 });
    LINE("%s  L%d  tick %u  t=%.1fs  %s%s", SCEN_NAMES[scen_idx], level, env.tick, env.time_s, paused ? "[PAUSED] " : "", SPEEDS[speed_i] == 1.0f ? "1x" : TextFormat("%.2gx", SPEEDS[speed_i]));
    LINE("Pilot: %s", use_nn && nn ? "C99 TACTICAL BRAIN" : "SCRIPTED TACTICIAN");
    LINE("Episodes %d  wins %d  (%.0f%%)", episodes, successes, episodes ? 100.0f * successes / episodes : 0.0f);
    y += 6;
    LINE("V %.0f m/s  M%.2f   AGL %.0f m  ALT %.0f m", j->V, j->mach, j->agl, -j->rb.pos.z);
    LINE("AoA %.1f deg  Nz %.1f G  pitch %.0f roll %.0f", j->alpha / DEG2RAD, j->nz, j->pitch / DEG2RAD, j->roll / DEG2RAD);
    LINE("Fuel %.0f kg  gear %.0f%%  AB %.0f%%", j->fuel_kg, j->gear_pos * 100, j->ab * 100);
    LINE("AMRAAM %d  AIM9 %d  HARM %d  BOMB %d  gun %d  chaff %d", j->n_amraam, j->n_aim9, j->n_harm, j->n_bomb, j->gun_rounds, j->cm_charges);
    int r = rwr_max(); DrawText(TextFormat("RWR: %s", r >= 3 ? "LAUNCH" : r == 2 ? "LOCK" : r == 1 ? "SEARCH" : "CLEAR"), x, y, fs, r >= 3 ? RED : r == 2 ? ORANGE : r == 1 ? YELLOW : GREEN); y += fs + 3;
    DrawText(gcas_active(j) ? "AUTO-GCAS: ACTIVE" : "AUTO-GCAS: armed", x, y, fs, gcas_active(j) ? RED : GRAY); y += fs + 9;
    LINE("REF %s  d_az %+.0f  d_el %+.0f  g %.2f", REF_NAMES[last_act[A_REF]], viper_daz_rad(last_act[A_DAZ]) / DEG2RAD, viper_del_rad(last_act[A_DEL]) / DEG2RAD, viper_gfrac(last_act[A_GFRAC]));
    LINE("speed %s  floor %.0f m  wpn %s  cm %s  fire %d", SPD_NAMES[last_act[A_SPEED]], viper_floor_m(last_act[A_FLOOR]), WPN_NAMES[last_act[A_WPN]], CM_NAMES[last_act[A_CM]], env.fcc[0].fire_state);
    LINE("target slot %d  %s%s%s", last_act[A_TGT], env.fpec[0].floor_active ? "FLOOR " : "", env.fpec[0].energy_protect ? "ENERGY " : "", env.fpec[0].fallback ? "FALLBACK" : "");
    LINE("camera: %s   overlays: %s", cam_mode == 0 ? "chase" : cam_mode == 1 ? "orbit" : cam_mode == 2 ? "free" : "tactical", overlay ? "ON" : "off");
    DrawText(cam_mode==1 ? "ORBIT: drag left to rotate | wheel zoom | F frame jet" : cam_mode==2 ? "FREE: drag right to look | WASD move | Q/E down/up | wheel speed | Shift fast | F frame jet" : "C camera | O overlays | M contours | Space pause | [ ] time | 1-6 mission | R reset", 10, GetScreenHeight() - 24, 16, LIGHTGRAY);
    DrawFPS(GetScreenWidth() - 90, 8);
    #undef LINE
}


/* ------------------------------------------------------------------ record mode (fixed-timestep capture piped to ffmpeg) */
static const char* SCEN_DESC[6] = {
    "TRAFFIC OPS: take off or land on the 2700 m runway among civil traffic (ATC pattern). Win = clean takeoff / touchdown.",
    "BVR: 1v1 beyond-visual-range air combat vs a scripted red F-16. Win = shoot the red jet down with AMRAAM and survive.",
    "WVR: 1v1 within-visual-range dogfight (gun / AIM-9X) vs scripted red. Win = kill red and survive.",
    "SEAD: suppress the SAM batteries (red rings) with HARM missiles while evading their radar-guided missiles.",
    "CAS: run in low and drop 4 unguided bombs on the armour/AAA convoy (CCIP-style release), then egress.",
    "MIXED: random mission mix (takeoff, landing, air combat, SEAD, CAS) with mid-mission commander-intent changes." };
static FILE* ffpipe;
static const char* result_text; static int result_frames;
static Vector3 auto_pos, auto_tgt; static int auto_init;

static void auto_camera(Camera3D* cam, Pose bp, float dt, float* vis_scale) {
    Vec3 F = bp.pos, S = F; float best = 1e30f;
    for (int i = 1; i < env.n_jets; i++) if (env.jets[i].alive && env.jets[i].team != 0) { float d = v3len(v3sub(env.jets[i].rb.pos, F)); if (d < best) { best = d; S = env.jets[i].rb.pos; } }
    if (best > 1e29f) for (int i = 0; i < VIPER_MAX_SAMS; i++) if (env.sams[i].alive) { float d = v3len(v3sub(env.sams[i].pos, F)); if (d < best) { best = d; S = env.sams[i].pos; } }
    if (best > 1e29f) for (int i = 0; i < VIPER_MAX_GROUND; i++) if (env.ground[i].alive && env.ground[i].type != GU_FRIENDLY_TROOPS) { float d = v3len(v3sub(env.ground[i].pos, F)); if (d < best) { best = d; S = env.ground[i].pos; } }
    Vector3 f = ned2r(F), sp = ned2r(S), m = { (f.x + sp.x) * 0.5f, (f.y + sp.y) * 0.5f, (f.z + sp.z) * 0.5f };
    float sep = sqrtf((sp.x - f.x) * (sp.x - f.x) + (sp.y - f.y) * (sp.y - f.y) + (sp.z - f.z) * (sp.z - f.z));
    float D = fmaxf(160.0f, 0.85f * sep + 140.0f);
    Vector3 ax = { sp.x - f.x, 0, sp.z - f.z }; float L = sqrtf(ax.x * ax.x + ax.z * ax.z);
    if (L < 20.0f) { Vec3 rt = qrot(bp.q, v3(0, 1, 0)); Vector3 r = ned2r(rt); ax = (Vector3){ -r.z, 0, r.x }; L = sqrtf(ax.x * ax.x + ax.z * ax.z) + 1e-6f; }
    Vector3 perp = { -ax.z / L, 0, ax.x / L };
    Vector3 want = { m.x + perp.x * D * 0.9f - ax.x / L * D * 0.25f, m.y + D * 0.35f + 15.0f, m.z + perp.z * D * 0.9f - ax.z / L * D * 0.25f };
    if (!auto_init) { auto_pos = want; auto_tgt = m; auto_init = 1; }
    float k = fminf(1.0f, dt * 2.5f);
    auto_pos.x += (want.x - auto_pos.x) * k; auto_pos.y += (want.y - auto_pos.y) * k; auto_pos.z += (want.z - auto_pos.z) * k;
    auto_tgt.x += (m.x - auto_tgt.x) * k; auto_tgt.y += (m.y - auto_tgt.y) * k; auto_tgt.z += (m.z - auto_tgt.z) * k;
    cam->position = auto_pos; cam->target = auto_tgt; cam->up = (Vector3){ 0, 1, 0 };
    float dd = sqrtf((auto_pos.x - f.x) * (auto_pos.x - f.x) + (auto_pos.y - f.y) * (auto_pos.y - f.y) + (auto_pos.z - f.z) * (auto_pos.z - f.z));
    *vis_scale = fmaxf(1.0f, dd / 75.0f);
}

static void draw_record_overlay(void) {
    const JetState* j = &env.jets[0]; int W = GetScreenWidth(), H = GetScreenHeight(); char b[240];
    DrawRectangle(0, 0, W, 62, (Color){ 0, 0, 0, 150 });
    DrawText(TextFormat("VIPER - %s  (level %d)   pilot: %s   t=%.0fs", SCEN_NAMES[scen_idx], level, blue_pilot_name(), env.time_s), 10, 6, 20, RAYWHITE);
    DrawText(SCEN_DESC[scen_idx], 10, 34, 15, (Color){ 220, 230, 255, 255 });
    int r = rwr_max();
    snprintf(b, sizeof b, "V %.0f m/s  M%.2f  AGL %.0f m  AoA %.1f  Nz %.1f G  fuel %.0f  AMRAAM %d AIM9 %d HARM %d BOMB %d", j->V, j->mach, j->agl, j->alpha / DEG2RAD, j->nz, j->fuel_kg, j->n_amraam, j->n_aim9, j->n_harm, j->n_bomb);
    DrawRectangle(0, H - 80, W, 80, (Color){ 0, 0, 0, 150 });
    DrawText(b, 10, H - 76, 15, RAYWHITE);
    snprintf(b, sizeof b, "cmd: %s az %+.0f el %+.0f  g %.2f  spd %s  wpn %s  cm %s   RWR %s%s", REF_NAMES[last_act[A_REF]], viper_daz_rad(last_act[A_DAZ]) / DEG2RAD,
             viper_del_rad(last_act[A_DEL]) / DEG2RAD, viper_gfrac(last_act[A_GFRAC]), SPD_NAMES[last_act[A_SPEED]], WPN_NAMES[last_act[A_WPN]], CM_NAMES[last_act[A_CM]],
             r >= 3 ? "LAUNCH" : r == 2 ? "LOCK" : r == 1 ? "search" : "clear", gcas_active(j) ? "  AUTO-GCAS" : "");
    DrawText(b, 10, H - 54, 15, r >= 3 ? (Color){ 255, 120, 120, 255 } : (Color){ 190, 255, 190, 255 });
    DrawText(TextFormat("BLUE = %s   RED = %s (Y)   grey = traffic   red rings = SAM threat   |   episodes %d  wins %d", blue_pilot_name(), red_nn && nn ? "brain" : "tactician", episodes, successes), 10, H - 30, 14, LIGHTGRAY);
    if (result_frames > 0) DrawText(result_text, W / 2 - MeasureText(result_text, 36) / 2, H / 2 - 20, 36, result_text[9] == 'S' ? GREEN : ORANGE);
}

/* ------------------------------------------------------------------ main */
static int arg_scen(const char* s) { for (int i = 0; i < 6; i++) if (!strcmp(s, SCEN_NAMES[i])) return i; return 1; }

static int smoke_test(int ticks) {
    int bad = 0;
    float amax = 0, bmax = 0; int tumble = 0, n = 0; static float ring[40][16]; int rcnt = 0, reported = 0;
    int masked_sam_ticks = 0, sam_los_ticks = 0;
    for (int t = 0; t < ticks; t++) {
        sim_tick(); const JetState* jj = &env.jets[0];
        if (jj->alive && env.world.terrain_id > 0) for (int s = 0; s < VIPER_MAX_SAMS; s++) if (env.sams[s].alive) {
            Vec3 sp = env.sams[s].pos; sp.z -= 12.0f; sam_los_ticks++;
            if (!viper_los_clear(&env.world, sp, jj->rb.pos)) masked_sam_ticks++;
        }
        float* r = ring[rcnt % 40]; rcnt++;
        r[0] = (float)t; r[1] = jj->V; r[2] = jj->alpha / DEG2RAD; r[3] = jj->beta / DEG2RAD; r[4] = jj->rb.omega.x / DEG2RAD; r[5] = jj->rb.omega.y / DEG2RAD; r[6] = jj->rb.omega.z / DEG2RAD;
        r[7] = jj->nz; for (int k = 0; k < 7; k++) r[8 + k] = (float)last_act[k]; r[15] = jj->roll / DEG2RAD;
        if (!reported && jj->alive && !jj->wow && (fabsf(r[2]) > 30.0f || fabsf(r[3]) > 25.0f)) {
            reported = 1; printf("FIRST DEPARTURE at tick %d (last 40 ticks; bins = tgt wpn ref d_az d_el g speed):\n   tick      V  alpha   beta      p      q      r     nz  bins            bank\n", t);
            for (int k = 0; k < 40; k += 2) { float* q = ring[(rcnt - 40 + k + 400) % 40]; if (rcnt - 40 + k < 0) continue; printf("%7.0f %6.1f %6.1f %6.1f %6.1f %6.1f %6.1f %6.2f  %2.0f %2.0f %2.0f %2.0f %2.0f %2.0f %2.0f  %6.1f\n", q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8], q[9], q[10], q[11], q[12], q[13], q[14], q[15]); }
        }
        if (0) { }
         if (jj->alive && !jj->wow) { float a = fabsf(jj->alpha / DEG2RAD), b = fabsf(jj->beta / DEG2RAD); if (a > amax) amax = a; if (b > bmax) bmax = b; if (a > 35.0f) tumble++; n++; } }
    {   /* procedural terrain probe: elevation spread under/around the blue jet + terrain-masked LOS to each live SAM */
        Vec3 bp = env.jets[0].rb.pos; float hmin = 1e9f, hmax = -1e9f;
        for (int a = -20; a <= 20; a++) for (int b = -20; b <= 20; b++) { float h = viper_ground_height(&env.world, bp.x + a * 1500.0f, bp.y + b * 1500.0f); if (h < hmin) hmin = h; if (h > hmax) hmax = h; }
        float tile_min = 1.0e30f, tile_max = -1.0e30f;
        if (env.world.terrain_id > 0) for (int a = 0; a < env.world.hm_n; a++) for (int b = 0; b < env.world.hm_n; b++) {
            float h = viper_ground_height(&env.world, env.world.hm_x0 + a * env.world.hm_cell, env.world.hm_y0 + b * env.world.hm_cell);
            if (h < tile_min) tile_min = h; if (h > tile_max) tile_max = h;
        }
        int clear = 0, blocked = 0;
        for (int k = 0; k < VIPER_MAX_SAMS; k++) if (env.sams[k].alive) { Vec3 sp = env.sams[k].pos; sp.z -= 12.0f; if (viper_los_clear(&env.world, sp, bp)) clear++; else blocked++; }
        printf("terrain: %s, selected tile [%.0f .. %.0f] m (relief %.0f m), local 60x60 km [%.0f .. %.0f] m (spread %.0f m); SAM line-of-sight to blue: %d clear, %d terrain-masked\n", (env.world.terrain_id > 0 || env.world.heightmap) ? "procedural heightmap" : "flat", tile_min, tile_max, tile_max - tile_min, hmin, hmax, hmax - hmin, clear, blocked);
        if (env.world.terrain_id > 0 && (tile_max - tile_min < 1800.0f || tile_max - tile_min > 2800.0f)) { printf("FAIL: selected terrain relief is outside 1,800-2,800 m\n"); bad++; }
    }
    printf("live SAM masking: %d masked SAM/ticks of %d live SAM/tick checks\n", masked_sam_ticks, sam_los_ticks);
    if (scen_idx == 3 && env.world.terrain_id > 0 && masked_sam_ticks == 0) { printf("FAIL: no live SAM ticks were terrain-masked\n"); bad++; }
    printf("tumble check: max|alpha| %.1f deg, max|beta| %.1f deg, ticks with |alpha|>35: %d of %d\n", amax, bmax, tumble, n);
    /* orientation checks through the same transform the renderer uses: nose-up pitch -> nose higher; right roll -> right wing lower */
    Pose p = { v3(0, 0, -3000), qmake(1, 0, 0, 0) };
    float c = cosf(0.2f), s = sinf(0.2f); Pose up = p; up.q = qmake(cosf(0.1f), 0, sinf(0.1f) * -1.0f, 0);   /* pitch-up = rotation about -Y(body)... verified below */
    (void)c; (void)s;
    JetState* j = &env.jets[0];
    Vec3 nose = qrot(j->rb.q, v3(1, 0, 0)); float pitch_up = -nose.z;                 /* NED: up component of the nose */
    Vector3 rn = ned2r(nose); if (fabsf(rn.y - pitch_up) > 1e-4f) { printf("FAIL: nose-up mapping\n"); bad++; }
    Vec3 rw = qrot(j->rb.q, v3(0, 1, 0)); Vector3 rr = ned2r(rw);                       /* right wing direction */
    float roll_expect = -rw.z;                                                          /* NED up component of the right wing */
    if (fabsf(rr.y - roll_expect) > 1e-4f) { printf("FAIL: wing mapping\n"); bad++; }
    printf("smoke: %d ticks ok | pitch %.1f deg -> nose up-component %+.3f ; roll %.1f deg -> right-wing up-component %+.3f (expect sign(pitch), -sign(roll))\n",
           ticks, j->pitch / DEG2RAD, rn.y, j->roll / DEG2RAD, rr.y);
    if (fabsf(j->pitch) > 0.1f && (rn.y > 0) != (j->pitch > 0)) { printf("FAIL: pitch sign\n"); bad++; }
    if (fabsf(j->roll) > 0.1f && (rr.y < 0) != (j->roll > 0)) { printf("FAIL: roll sign\n"); bad++; }
    printf("episodes %d wins %d, jets %d, alive blue %d\n", episodes, successes, env.n_jets, env.jets[0].alive);
    return bad;
}

#include "viewer_fly.inc"

int main(int argc, char** argv) {
    int start_fly = 0;
    const char* weights = "train/checkpoints/c99/brain.bin"; int smoke = 0, record = 0, rfps = 20, rw = 960, rh = 540, rframes = 400; float rspeed = 3.0f; const char* rout = "clip.mp4";
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "--weights") && i + 1 < argc) weights = argv[++i];
        else if (!strcmp(argv[i], "--scenario") && i + 1 < argc) scen_idx = arg_scen(argv[++i]);
        else if (!strcmp(argv[i], "--level") && i + 1 < argc) level = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--seed") && i + 1 < argc) seed = (unsigned)atoi(argv[++i]);
        else if (!strcmp(argv[i], "--smoke") && i + 1 < argc) smoke = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--teacher")) use_nn = 0;
        else if (!strcmp(argv[i], "--fly")) start_fly = 1;
        else if (!strcmp(argv[i], "--opponent") && i + 1 < argc) red_nn = !strcmp(argv[++i], "brain");
        else if (!strcmp(argv[i], "--record") && i + 1 < argc) { record = 1; rout = argv[++i]; }
        else if (!strcmp(argv[i], "--frames") && i + 1 < argc) rframes = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--fps") && i + 1 < argc) rfps = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--speed") && i + 1 < argc) rspeed = (float)atof(argv[++i]);
        else if (!strcmp(argv[i], "--size") && i + 2 < argc) { rw = atoi(argv[++i]); rh = atoi(argv[++i]); }
    }
    if (!viper_dlz_load("core/data/dlz_lut.bin")) { fprintf(stderr, "core/data/dlz_lut.bin not found: run tools/build_dlz.ps1 (from the repository root)\n"); return 2; }
    nn = viper_nn_load(weights);
    if (!nn && red_nn) { fprintf(stderr, "cannot load opponent weights at '%s'\n", weights); return 2; }
    if (!nn && use_nn) { fprintf(stderr, "no brain weights at '%s' (export with train/export_c99.py): flying the scripted tactician\n", weights); use_nn = 0; }
    else if (nn) printf("loaded %s (hidden %d)\n", weights, viper_nn_hidden(nn));
    sim_reset();
    if (smoke) { int bad = smoke_test(smoke); viper_nn_free(nn); return bad ? 1 : 0; }

    SetConfigFlags(FLAG_MSAA_4X_HINT | FLAG_VSYNC_HINT | FLAG_WINDOW_RESIZABLE);
    InitWindow(record ? rw : 1440, record ? rh : 810, "VIPER viewer - libviper live");
    renderer_init();
    particles_init();
    SetExitKey(KEY_NULL);
    if (start_fly) fly_enter();
    SetTargetFPS(record ? 0 : 120);
    if (record) {
        char cmd[600];
        snprintf(cmd, sizeof cmd, "ffmpeg -y -loglevel error -f rawvideo -pix_fmt rgba -s %dx%d -r %d -i - -c:v libx264 -crf 29 -preset veryfast -pix_fmt yuv420p \"%s\"", rw, rh, rfps, rout);
        ffpipe = _popen(cmd, "wb");
        if (!ffpipe) { fprintf(stderr, "cannot start ffmpeg\n"); return 3; }
    }
    Camera3D cam = { 0 }; cam.up = (Vector3){ 0, 1, 0 }; cam.fovy = 60; cam.projection = CAMERA_PERSPECTIVE;
    int paused = 0, speed_i = 2, cam_mode = record ? 4 : 0, overlay = 1; float acc = 0.0f; int frame = 0;
    float orbit_yaw = 0.6f, orbit_pit = 0.35f, orbit_dist = 80.0f, top_h = 6000.0f; Vector3 free_pos = { 0, 500, 1000 }; float free_yaw = 0, free_pit = 0, free_speed = 600.0f;
    Vector3 chase_dir = { 0, 0, -1 };
    while (!WindowShouldClose() && !(record && frame >= rframes)) {
        float dt = record ? rspeed / (float)rfps : GetFrameTime(); if (dt > 0.1f && !record) dt = 0.1f;
        if (IsKeyPressed(KEY_ESCAPE)) { if (fly) fly_leave(); else break; }
        if (IsKeyPressed(KEY_P) && !record) { if (fly) fly_leave(); else fly_enter(); }
        if (fly) for (int k = 0; k < 6; k++) if (IsKeyPressed(KEY_F1 + k)) { scen_idx = k; seed++; sim_reset(); fly_enter(); }
        if (IsKeyPressed(KEY_SPACE)) paused = !paused;
        if (IsKeyPressed(KEY_PERIOD)) { paused = 1; sim_tick(); acc = 0; }
        if (IsKeyPressed(KEY_LEFT_BRACKET) && speed_i > 0) speed_i--;
        if (IsKeyPressed(KEY_RIGHT_BRACKET) && speed_i < 5) speed_i++;
        if (IsKeyPressed(KEY_C) && !fly) {
            int next=(cam_mode+1)%4;
            Vector3 look=Vector3Normalize(Vector3Subtract(cam.target,cam.position));
            if(next==2) { free_pos=cam.position; free_pit=asinf(vclampf(look.y,-1,1)); free_yaw=atan2f(-look.x,-look.z); }
            if(next==1) { Vector3 delta=Vector3Subtract(cam.position,ned2r(env.jets[0].rb.pos)); orbit_dist=fmaxf(35.0f,Vector3Length(delta)); orbit_yaw=atan2f(delta.x,delta.z); orbit_pit=asinf(vclampf(delta.y/orbit_dist,-1,1)); }
            cam_mode=next;
        }
        if (IsKeyPressed(KEY_O)) overlay = !overlay;
        if (IsKeyPressed(KEY_M)) topo_lines = !topo_lines;
        if (IsKeyPressed(KEY_T) && nn) {
            use_nn = !use_nn;
            viper_brain_pilot_init(&blue_pilot, nn);
        }
        if (IsKeyPressed(KEY_Y) && nn) {
            red_nn = !red_nn;
            viper_brain_pilot_init(&red_pilot, nn);
            viper_set_red_hook(&env, red_nn ? viper_brain_hook : NULL, &red_pilot);
        }
        if (IsKeyPressed(KEY_R) && !fly) { seed++; episodes = 0; successes = 0; sim_reset(); }
        if (!fly) for (int k = 0; k < 6; k++) if (IsKeyPressed(KEY_ONE + k)) { scen_idx = k; seed++; episodes = 0; successes = 0; sim_reset(); }
        if (fly) fly_frame(dt * SPEEDS[speed_i], paused, &cam);
        else if (!paused) {
            acc += dt * (record ? 1.0f : SPEEDS[speed_i]); int n = 0, e0 = episodes;
            while (acc >= VIEW_DT && n < 80) {
                sim_tick(); acc -= VIEW_DT; n++;
                if (episodes != e0) { result_text = env.last_episode_success ? "EPISODE: SUCCESS" : (term_buf[0] ? "EPISODE: FAILED (crash / killed)" : "EPISODE: TIMEOUT"); result_frames = 2 * rfps; e0 = episodes; auto_init = 0; if (record) printf("  episode end: %s at t=%.0fs\n", result_text, env.time_s); }
            }
            if (acc > VIEW_DT) acc = 0;
        }
        float f = (paused || fly) ? 1.0f : acc / VIEW_DT;
        particles_update(paused ? 0.0f : dt * SPEEDS[speed_i]);

        const JetState* j = &env.jets[0]; Pose bp = lerp_pose(prev_j[0], (Pose){ j->rb.pos, j->rb.q }, f); Vector3 bpos = ned2r(bp.pos);
        Vec3 fwdn = qrot(bp.q, v3(1, 0, 0)), upn = qrot(bp.q, v3(0, 0, -1)); Vector3 fwd = ned2r(fwdn), up = ned2r(upn);
        float vis_scale = 1.0f;
        Vector2 md = GetMouseDelta();
        if (fly) { fly_camera(&cam, dt); vis_scale = 1.0f; }
        else if (cam_mode == 0) {                                                       /* chase: behind and above, heading smoothed */
            chase_dir.x += (fwd.x - chase_dir.x) * fminf(1, dt * 4); chase_dir.y += (fwd.y - chase_dir.y) * fminf(1, dt * 4); chase_dir.z += (fwd.z - chase_dir.z) * fminf(1, dt * 4);
            float L = sqrtf(chase_dir.x * chase_dir.x + chase_dir.y * chase_dir.y + chase_dir.z * chase_dir.z) + 1e-6f; Vector3 d = { chase_dir.x / L, chase_dir.y / L, chase_dir.z / L };
            float dist = 70.0f; cam.position = (Vector3){ bpos.x - d.x * dist + up.x * 12, bpos.y - d.y * dist + up.y * 12 + 6, bpos.z - d.z * dist + up.z * 12 }; cam.target = (Vector3){ bpos.x + d.x * 30, bpos.y + d.y * 30, bpos.z + d.z * 30 };
            cam.up = (Vector3){ 0, 1, 0 }; vis_scale = 2.0f;
        } else if (cam_mode == 1) {
            if (IsMouseButtonDown(MOUSE_BUTTON_LEFT)) { orbit_yaw -= md.x * 0.005f; orbit_pit += md.y * 0.005f; }
            orbit_pit=remainderf(orbit_pit,2.0f*PI_F);
            orbit_dist *= expf(-GetMouseWheelMove()*0.14f); orbit_dist=fmaxf(35.0f,fminf(90000.0f,orbit_dist));
            if(IsKeyPressed(KEY_F)) orbit_dist=100.0f;
            cam.position=(Vector3){bpos.x+orbit_dist*cosf(orbit_pit)*sinf(orbit_yaw),bpos.y+orbit_dist*sinf(orbit_pit),bpos.z+orbit_dist*cosf(orbit_pit)*cosf(orbit_yaw)};
            cam.target=bpos;
            /* Rotating the up vector with the orbit avoids the pole singularity. */
            cam.up=(Vector3){-sinf(orbit_pit)*sinf(orbit_yaw),cosf(orbit_pit),-sinf(orbit_pit)*cosf(orbit_yaw)};
        } else if (cam_mode == 2) {
            if (IsMouseButtonDown(MOUSE_BUTTON_RIGHT)) { free_yaw -= md.x * 0.004f; free_pit -= md.y * 0.004f; }
            free_pit=fmaxf(-1.55f,fminf(1.55f,free_pit));
            free_speed=fmaxf(10.0f,fminf(20000.0f,free_speed*expf(GetMouseWheelMove()*0.18f)));
            Vector3 d={-cosf(free_pit)*sinf(free_yaw),sinf(free_pit),-cosf(free_pit)*cosf(free_yaw)};
            Vector3 right=norm3(Vector3CrossProduct(d,(Vector3){0,1,0}));
            float sp=free_speed*(IsKeyDown(KEY_LEFT_SHIFT)?4.0f:1.0f)*fminf(GetFrameTime(),0.1f);
            if(IsKeyDown(KEY_W)) free_pos=Vector3Add(free_pos,Vector3Scale(d,sp));
            if(IsKeyDown(KEY_S)) free_pos=Vector3Subtract(free_pos,Vector3Scale(d,sp));
            if(IsKeyDown(KEY_A)) free_pos=Vector3Subtract(free_pos,Vector3Scale(right,sp));
            if(IsKeyDown(KEY_D)) free_pos=Vector3Add(free_pos,Vector3Scale(right,sp));
            if(IsKeyDown(KEY_E)) free_pos.y+=sp; if(IsKeyDown(KEY_Q)) free_pos.y-=sp;
            if(IsKeyPressed(KEY_F)) { free_pos=Vector3Subtract(bpos,Vector3Scale(d,100.0f)); }
            cam.position=free_pos; cam.target=Vector3Add(free_pos,d); cam.up=(Vector3){0,1,0};
        } else if (cam_mode == 4) {
            auto_camera(&cam, bp, record ? 1.0f / (float)rfps : dt, &vis_scale);
        } else {
            top_h *= (1.0f - GetMouseWheelMove() * 0.1f); top_h = fmaxf(500.0f, fminf(90000.0f, top_h));
            cam.position = (Vector3){ bpos.x, bpos.y + top_h, bpos.z + 0.01f }; cam.target = bpos; cam.up = (Vector3){ 0, 0, -1 }; vis_scale = fmaxf(2.0f, top_h / 120.0f);
        }
        cam.fovy = cam_mode == 3 ? 50.0f : 60.0f;

        BeginDrawing();
        ClearBackground((Color){150,190,220,255});
        Vector3 view=Vector3Normalize(Vector3Subtract(cam.target,cam.position));
        int horizon=(int)(GetScreenHeight()*(0.5f+view.y));
        horizon=horizon<1?1:(horizon>GetScreenHeight()?GetScreenHeight():horizon);
        DrawRectangleGradientV(0,0,GetScreenWidth(),horizon,(Color){18,42,91,255},(Color){150,190,220,255});
        rlSetClipPlanes(2.0, 120000.0);
        BeginMode3D(cam);
        rlDisableBackfaceCulling();
        Vec3 terrain_focus=cam_mode==2?v3(-cam.position.z,cam.position.x,-cam.position.y):bp.pos;
        draw_terrain(terrain_focus,cam.position);
        Vector3 sun=viewer_sun_dir(); float cpos[3]={cam.position.x,cam.position.y,cam.position.z}, sdir[3]={sun.x,sun.y,sun.z};
        SetShaderValue(unit_shader,unit_camera_loc,cpos,SHADER_UNIFORM_VEC3);
        SetShaderValue(unit_shader,unit_sun_loc,sdir,SHADER_UNIFORM_VEC3);
        rlDrawRenderBatchActive();
        if (IsShaderValid(unit_shader)) BeginShaderMode(unit_shader);
        rlDrawRenderBatchActive();
        draw_world(f,overlay,vis_scale,cam.position);
        rlDrawRenderBatchActive();
        if (IsShaderValid(unit_shader)) EndShaderMode();
        rlDrawRenderBatchActive();
        draw_blasts(cam, paused ? 0.0f : GetFrameTime());
        particles_draw(viewer_sun_dir());
        rlEnableBackfaceCulling();
        EndMode3D();
        if (overlay) draw_missile_labels(cam);
        if (record) {
            if (fly) fly_hud(cam); else { draw_legend(); draw_record_overlay(); } if (result_frames > 0) result_frames--;
            rlDrawRenderBatchActive(); Image im = LoadImageFromScreen(); ImageFormat(&im, PIXELFORMAT_UNCOMPRESSED_R8G8B8A8); fwrite(im.data, 4, (size_t)im.width * im.height, ffpipe); UnloadImage(im); frame++;
        } else if (fly) fly_hud(cam); else draw_hud(paused, speed_i, cam_mode, overlay);
        if (!record && !fly) draw_legend();
        EndDrawing();
    }
    particles_unload(); renderer_unload(); CloseWindow();
    if (ffpipe) { _pclose(ffpipe); printf("wrote %s (%d frames, %d episodes, %d wins)\n", rout, frame, episodes, successes); }
    viper_nn_free(nn);
    return 0;
}
