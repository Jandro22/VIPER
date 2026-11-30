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
#include "viper_vmap.h"
#include "viper_math.h"
#include "viper_nn.h"
#include "viper_live.h"
#include "viper_font_data.h"

/* Development builds (VIPER_DEBUG, build_viewer.ps1) route input through the control protocol of viewer_debug.inc, so a
 * script or an agent can press keys and click widgets in a hidden window.  Release builds compile none of it. */
#ifdef VIPER_DEBUG
static bool dbg_key_down(int key); static bool dbg_key_pressed(int key);
static bool dbg_mouse_button_down(int button); static bool dbg_mouse_button_pressed(int button);
static Vector2 dbg_mouse_delta(void); static float dbg_wheel_move(void); static bool dbg_window_focused(void);
static float dbg_frame_time(void);
static void dbg_text(const char* text, int x, int y, int size);
static void dbg_ui(const char* label, int type, Rectangle area, int size, int text_x, int text_room);
#define IsKeyDown(k) dbg_key_down(k)
#define IsKeyPressed(k) dbg_key_pressed(k)
#define IsMouseButtonDown(b) dbg_mouse_button_down(b)
#define IsMouseButtonPressed(b) dbg_mouse_button_pressed(b)
#define GetMouseDelta() dbg_mouse_delta()
#define GetMouseWheelMove() dbg_wheel_move()
#define IsWindowFocused() dbg_window_focused()
#define GetFrameTime() dbg_frame_time()
#else
#define dbg_text(text, x, y, size) ((void)0)
#define dbg_ui(label, type, area, size, text_x, text_room) ((void)0)
#endif
enum { DBG_BUTTON = 0, DBG_ROW, DBG_TOGGLE, DBG_SLIDER, DBG_TAB, DBG_CHECKBOX, DBG_TRACK };

/* Native tactical sizes share the same face and spacing policy. */
static Font g_ui_fonts[2][3];
static int g_font_ok, g_mono, g_display_face, g_fonts_embedded;
static int ui_valid(Font f) {
    return f.texture.id != 0 && f.texture.id != GetFontDefault().texture.id;
}

static int ui_try_face(Font* fonts, const char* path, const unsigned char* bytes, int length) {
    const int sizes[] = {14,18,44};
    for (int i = 0; i < 3; ++i) {
        fonts[i] = path ? LoadFontEx(path,sizes[i],NULL,0)
            : LoadFontFromMemory(".ttf",bytes,length,sizes[i],NULL,0);
        if (!ui_valid(fonts[i])) {
            for (int k = 0; k < i; ++k) UnloadFont(fonts[k]);
            return 0;
        }
        GenTextureMipmaps(&fonts[i].texture);
        SetTextureFilter(fonts[i].texture,TEXTURE_FILTER_BILINEAR);
    }
    return 1;
}

static void ui_init(void) {
    const char* roles[] = {"tactical","display"};
    const char* overrides[] = {"assets/fonts/tactical.ttf","assets/fonts/display.ttf"};
    const unsigned char* data[] = {g_viper_tactical_ttf,g_viper_display_ttf};
    const int lengths[] = {g_viper_tactical_ttf_len,g_viper_display_ttf_len};
    const char* names[] = {"Aldrich-Regular.ttf","Michroma-Regular.ttf"};
    g_font_ok = 1;
    for (int role = 0; role < 2; ++role) {
        const char* path = FileExists(overrides[role]) ? overrides[role]
                         : FileExists("assets/fonts/ui.ttf") ? "assets/fonts/ui.ttf" : NULL;
        if (path && ui_try_face(g_ui_fonts[role],path,NULL,0)) {
            printf("UI font (%s): disk %s\n",roles[role],path);
        } else if (ui_try_face(g_ui_fonts[role],NULL,data[role],lengths[role])) {
            g_fonts_embedded++;
            printf("UI font (%s): embedded %s\n",roles[role],names[role]);
        } else {
            if (role) for (int i = 0; i < 3; ++i) UnloadFont(g_ui_fonts[0][i]);
            g_font_ok = 0;
            return;
        }
    }
}

static void ui_unload(void) {
    if (g_font_ok) for (int role = 0; role < 2; ++role)
        for (int i = 0; i < 3; ++i) UnloadFont(g_ui_fonts[role][i]);
}

static Font ui_font(int size) {
    return g_ui_fonts[g_display_face || size >= 32][size <= 15 ? 0 : size <= 30 ? 1 : 2];
}

static float ui_spacing(int size) { return g_mono ? 0.0f : size * .035f; }

static void ui_text(const char* t, int x, int y, int size, Color c) {
    dbg_text(t, x, y, size);
    if (!g_font_ok) { (DrawText)(t,x,y,size,c); return; }
    Color glow = {c.r,c.g,c.b,(unsigned char)(c.a*.15f)};
    DrawTextEx(ui_font(size),t,(Vector2){(float)x,(float)y+1},(float)size,ui_spacing(size),glow);
    DrawTextEx(ui_font(size),t,(Vector2){(float)x,(float)y},(float)size,ui_spacing(size),c);
}
static int ui_measure(const char* t, int size) {
    if (!g_font_ok) return (MeasureText)(t,size);
    return (int)ceilf(MeasureTextEx(ui_font(size),t,(float)size,ui_spacing(size)).x);
}
#define DrawText(...) ui_text(__VA_ARGS__)
#define MeasureText(...) ui_measure(__VA_ARGS__)
#include "viper_sim.h"
#include "viper_fpec.h"
#include "viper_dlz_lut.h"
static void viewer_seeker_audio(int state);
static void fx_record_hit(Vec3 position, int strong);
static void audio_ui_hover(void);
static void audio_ui_click(void);
static void audio_ui_confirm(void);

#define PI_F 3.14159265f
#if defined(_WIN32)
__declspec(dllexport) unsigned long NvOptimusEnablement = 1;
#endif

/* All viewer shaders are embedded so the executable stays self-contained. */
static const char* TERRAIN_VS =
    "#version 330\n"
    "in vec3 vertexPosition;\n"
    "in vec3 vertexNormal;\n"
    "uniform mat4 mvp; uniform float uWaterLevel,uTerrainTime; uniform int uWaterPass;\n"
    ""
    "out vec3 worldPos;\n"
    "out vec3 worldNormal; out float groundHeight;\n"
    "void main(){ worldPos=vertexPosition; groundHeight=vertexPosition.y;"
    " if(uWaterPass!=0){vec2 p=worldPos.xz; float t=uTerrainTime;"
    "  vec2 d0=normalize(vec2(.91,.42)),d1=normalize(vec2(-.36,.93)),d2=normalize(vec2(.68,-.73));"
    "  float a0=dot(p,d0)*.0062+t*.85,a1=dot(p,d1)*.011-t*1.17,a2=dot(p,d2)*.019+t*1.72;"
    "  worldPos.xz+=d0*cos(a0)*3.3+d1*cos(a1)*1.7+d2*cos(a2)*.7;"
    "  worldPos.y=uWaterLevel+sin(a0)*3.3+sin(a1)*1.7+sin(a2)*.7;}"
    " worldNormal=normalize(vertexNormal); gl_Position=mvp*vec4(worldPos,1.0); }\n";

static const char* TERRAIN_FS =
    "#version 330\n"
    "in vec3 worldPos; in vec3 worldNormal; in float groundHeight;\n"
    "uniform vec3 uCameraPos; uniform vec3 uSunDir; uniform vec3 uFogColor;\n"
    "uniform vec3 uTerrainSunColor, uTerrainSky; uniform sampler2D texture0; uniform vec2 uGridOrigin;\n"
    "uniform float uSnowLine, uWaterLevel, uTerrainTime; uniform int uContours, uWaterPass;\n"
    "out vec4 finalColor;\n"
    "float hash21(vec2 p){ vec3 q=fract(vec3(p.xyx)*0.1031); q+=dot(q,q.yzx+33.33); return fract((q.x+q.y)*q.z); }\n"
    "float valueNoise(vec2 p){ vec2 i=floor(p), f=fract(p); f=f*f*(3.0-2.0*f);"
    " return mix(mix(hash21(i),hash21(i+vec2(1,0)),f.x),mix(hash21(i+vec2(0,1)),hash21(i+vec2(1,1)),f.x),f.y); }\n"
    "float ground(vec2 p){return texture(texture0,((p-uGridOrigin)*vec2(1.,-1.)/200.+.5)/384.).r;}\n"
    "float sunlight(vec3 p,vec3 L){"
    " float s=1.; float d=180.;"
    " for(int i=0;i<10;i++){float over=ground(p.xz+L.xz*d)-(p.y+L.y*d);"
    " s=min(s,1.-smoothstep(-22.,55.+d*.06,over)); d*=1.54;} return s;}\n"
    "float ripple(float phase){return sin(phase)*(1.-smoothstep(.35,1.55,fwidth(phase)));}\n"
    /* cubic B-spline derivative of the heightfield: a C2 surface normal per pixel, so no triangle or diagonal shows */
    "vec4 bsw(float f){float g=1.-f;return vec4(g*g*g,3.*f*f*f-6.*f*f+4.,-3.*f*f*f+3.*f*f+3.*f+1.,f*f*f)/6.;}\n"
    "vec4 bsd(float f){float g=1.-f;return vec4(-g*g,3.*f*f-4.*f,-3.*f*f+2.*f+1.,f*f)*.5;}\n"
    "vec3 smoothNormal(vec2 p){vec2 q=(p-uGridOrigin)*vec2(1.,-1.)/200.;vec2 c=floor(q),f=q-c;"
    " vec4 wx=bsw(f.x),wy=bsw(f.y),dx=bsd(f.x),dy=bsd(f.y);float hx=0.,hy=0.;"
    " for(int r=0;r<4;r++){vec4 h=vec4(0.);for(int k=0;k<4;k++){ivec2 t=clamp(ivec2(c)+ivec2(k-1,r-1),ivec2(0),ivec2(383));h[k]=texelFetch(texture0,t,0).r;}"
    "  hx+=dot(h,dx)*wy[r];hy+=dot(h,wx)*dy[r];}"
    " return normalize(vec3(-hx/200.,1.,hy/200.));}\n"
    /* gradient noise on rotated lattices: value noise leaves a square weave on large rock faces */
    "float gdot(vec2 i,vec2 f,vec2 o){return dot(2.*vec2(hash21(i+o),hash21(i+o+37.2))-1.,f-o);}\n"
    "float gradNoise(vec2 p){vec2 i=floor(p),f=fract(p),u=f*f*f*(f*(f*6.-15.)+10.);"
    " return .5+.72*mix(mix(gdot(i,f,vec2(0.)),gdot(i,f,vec2(1.,0.)),u.x),mix(gdot(i,f,vec2(0.,1.)),gdot(i,f,vec2(1.)),u.x),u.y);}\n"
    "float fbm2(vec2 p){mat2 R=mat2(.80,.60,-.60,.80);vec2 q=R*p;"
    " return .55*gradNoise(q)+.29*gradNoise(R*q*2.07+11.3)+.16*gradNoise(R*R*q*4.31+5.7);}\n"
    "float triNoise(vec3 p,vec3 w){return w.y*fbm2(p.xz)+w.x*fbm2(p.zy+19.1)+w.z*fbm2(p.xy+47.7);}\n"
    "void main(){\n"
    " vec3 N=normalize(worldNormal); float h=worldPos.y;\n"
    " vec3 L=normalize(uSunDir), V=normalize(uCameraPos-worldPos); float d=distance(worldPos,uCameraPos);\n"
    " float air=1.-exp(-d*(.0000024+.000022*exp(-max(h,0.)/800.)));\n"
    " vec3 lit;\n"
    " float outAlpha=1.;"
    " if(uWaterPass!=0){float depth=uWaterLevel-ground(worldPos.xz);"
    " vec2 p=worldPos.xz; float t=uTerrainTime;"
    " float swellWarp=valueNoise(p*.0031+vec2(t*.018,-t*.013))*4.;"
    " float chopWarp=valueNoise(p*.0131+vec2(-t*.034,t*.029))*5.;"
    " float w0=dot(p,vec2(.022,.012))+t*1.4+swellWarp, w1=p.y*.14-t*2.+chopWarp, w2=dot(p,vec2(-.013,.022))-t*1.7+1.571-swellWarp;"
    " float w3=dot(p,vec2(.082,-.113))+t*2.3+chopWarp, w4=dot(p,vec2(-.105,-.092))-t*1.9-chopWarp;"
    " float w5=dot(p,vec2(.79,.66))+t*3.1, w6=dot(p,vec2(-.62,.81))-t*2.8;"
    " vec3 n=normalize(vec3(.078*ripple(w0)+.034*ripple(w1)+.021*ripple(w3)+.008*ripple(w5),1.,.094*ripple(w2)+.031*ripple(w4)+.014*ripple(w6)));"
    " float fr=.035+.88*pow(1.-max(dot(n,V),0.),5.);"
    " vec3 sky=mix(uFogColor,uTerrainSky,sqrt(max(reflect(-V,n).y,0.)));"
    " vec3 water=mix(vec3(.018,.075,.081), vec3(.009,.052,.085),smoothstep(0.,80.,depth));"
    " float highlight=pow(max(dot(reflect(-L,n),V),0.),360.)*sunlight(worldPos,L);"
    " float sparkle=pow(max(dot(reflect(-L,normalize(n+vec3(.025,0.,-.02))),V),0.),1100.)*sunlight(worldPos,L);"
    " float glitter=smoothstep(.73,.965,valueNoise(p*.092+vec2(t*1.7,-t*1.2)))*smoothstep(.46,.88,valueNoise(p*.206-vec2(t*.9,t*1.4)));"
    " float foam=(1.-smoothstep(0.,15.,depth))*smoothstep(.48,.82,valueNoise(p*.037+t*.16));"
    " lit=mix(water,sky,fr)+uTerrainSunColor*(highlight*(.025+.28*glitter)+sparkle*(.12+1.55*glitter))+vec3(.004,.007,.009)*foam;"
    " outAlpha=.94*smoothstep(-24.,190.,depth);"
    " }else{\n"
    " N=smoothNormal(worldPos.xz);\n"
    " vec3 valley=vec3(.081,.124,.096), pine=vec3(.045,.103,.075), slate=vec3(.28,.31,.35), snow=vec3(.90,.96,1.05);\n"
    " vec3 base=mix(valley,pine,smoothstep(250.0,1450.0,h));\n"
    " vec3 tw=N*N;tw*=tw;tw/=max(tw.x+tw.y+tw.z,1e-4);\n"
    " float broad=triNoise(worldPos*.0021,tw), grain=triNoise(worldPos*.0093,tw);\n"
    " float rock=max(1.0-smoothstep(0.70,0.86,N.y+0.07*(broad-.5)),smoothstep(1250.,1850.,h+260.*(broad-.5)));"
    /* soft layered strata: two gently warped sine beds that fade out before they can alias */
    " float p1=(h+150.*broad+35.*grain)*.019, p2=(h*.9+worldPos.x*.12+210.*broad)*.0071;"
    " float strata=.5+.30*ripple(p1)+.20*ripple(p2);"
    " vec3 rockColor=mix(slate*.80,slate*vec3(1.16,1.11,1.05),strata)*(.80+.40*grain)*(.90+.20*broad);"
    " base=mix(base,rockColor,rock);\n"
    " float cap=smoothstep(uSnowLine-70.,uSnowLine+90.,h+150.*(broad-.35))*smoothstep(.42,.72,N.y+.05*(grain-.5));"
    " float hollow=smoothstep(10.,190.,(ground(worldPos.xz+vec2(400.,0.))+ground(worldPos.xz-vec2(400.,0.))+ground(worldPos.xz+vec2(0.,400.))+ground(worldPos.xz-vec2(0.,400.)))*.25-h);"
    " vec3 ice=mix(snow,vec3(.55,.73,.98),.55*hollow)*(.95+.10*grain);"
    " base=mix(base,ice,cap);\n"
    " vec2 mp=mat2(.74,.67,-.67,.74)*worldPos.xz*.0057; float s0=gradNoise(mp), sx=gradNoise(mp+vec2(0.35,0.0)), sz=gradNoise(mp+vec2(0.0,0.35));\n"
    " vec3 Nm=normalize(N+vec3(s0-sx,0.,s0-sz)*(.08+.09*rock*(1.-cap)));\n"
    " float lightVis=sunlight(worldPos,L); float diffuse=max(dot(Nm,L),0.)*lightVis;\n"
    " vec2 p=worldPos.xz; float basin=(ground(p+vec2(800.,0.))+ground(p-vec2(800.,0.))+ground(p+vec2(0.,800.))+ground(p-vec2(0.,800.)))*.25-h;"
    " float ao=(1.-.25*smoothstep(15.,220.,basin))*(1.-.07*rock*(1.-strata));"
    " vec3 hemi=mix(vec3(.34,.42,.53),vec3(.48,.55,.63),max(N.y,0.));"
    " float shoreHeight=groundHeight-uWaterLevel; float wet=(uWaterLevel>0.)?1.-smoothstep(0.,110.,shoreHeight):0.;"
    " float wetNoise=.92+.08*valueNoise(worldPos.xz*.023); base=mix(base,base*vec3(.46,.58,.62),wet*.76*wetNoise);"
    " lit=base*(hemi*ao+uTerrainSunColor*(1.7*diffuse));\n"
    " float glint=pow(max(dot(reflect(-L,Nm),V),0.),28.); lit+=uTerrainSunColor*cap*lightVis*(.42*glint+.07*pow(max(dot(Nm,L),0.),6.));\n"
    " if(uContours!=0){ float h250=h/250.0, h1000=h/1000.0;"
    " float w=max(fwidth(h250)*1.3,0.006), minorD=abs(fract(h250+0.5)-0.5);"
    " float minorLine=1.0-smoothstep(0.0,w,minorD);"
    " float majorD=abs(fract(h1000+0.5)-0.5), majorLine=1.0-smoothstep(0.0,max(fwidth(h1000)*1.5,0.006),majorD);"
    " lit=mix(lit,vec3(0.12,0.16,0.15),minorLine*0.28); lit=mix(lit,vec3(0.08,0.12,0.12),majorLine*0.64); }\n"
    " } vec3 fogc=uFogColor+uTerrainSunColor*.10*pow(max(dot(-V,L),0.),6.);\n"
    " finalColor=vec4(mix(lit,fogc,air),outAlpha);\n"
    "}\n";

static const char* UNIT_VS =
    "#version 330\n"
    "in vec3 vertexPosition; in vec3 vertexNormal; in vec4 vertexColor;\n"
    "uniform mat4 mvp,matModel; out vec3 worldPos; out vec3 worldNormal; out vec4 tint;\n"
    "void main(){ worldPos=(matModel*vec4(vertexPosition,1.0)).xyz; worldNormal=normalize(mat3(matModel)*vertexNormal); tint=vertexColor; gl_Position=mvp*vec4(vertexPosition,1.0); }\n";
static const char* UNIT_FS =
    "#version 330\n"
    "in vec3 worldPos; in vec3 worldNormal; in vec4 tint; uniform vec3 uCameraPos; uniform vec3 uSunDir; out vec4 finalColor;\n"
    "const float PI=3.14159265; float sat(float x){return clamp(x,0.,1.);}"
    "float hash31(vec3 p){return fract(sin(dot(floor(p),vec3(17.1,113.5,27.7)))*43758.5453);}"
    "void main(){ vec3 N=normalize(worldNormal), L=normalize(uSunDir), V=normalize(uCameraPos-worldPos), H=normalize(L+V);"
    " float NoL=sat(dot(N,L)), NoV=max(sat(dot(N,V)),.001), NoH=sat(dot(N,H)), VoH=sat(dot(V,H));"
    " float rough=mix(.24,.43,sat(dot(tint.rgb,vec3(.333)))); float a=rough*rough, a2=a*a;"
    " float den=NoH*NoH*(a2-1.)+1.; float D=a2/max(PI*den*den,.0001);"
    " float k=(rough+1.)*(rough+1.)*.125; float G=(NoV/(NoV*(1.-k)+k))*(NoL/(NoL*(1.-k)+k));"
    " vec3 F0=mix(vec3(.035),tint.rgb,.18); vec3 F=F0+(1.-F0)*pow(1.-VoH,5.); vec3 spec=D*G*F/max(4.*NoV*NoL,.001);"
    " vec3 sky=mix(vec3(.08,.12,.19),vec3(.22,.37,.58),sat(reflect(-V,N).y*.5+.5));"
    " float seam=min(min(abs(fract(worldPos.x*.42)-.5),abs(fract(worldPos.y*.42)-.5)),abs(fract(worldPos.z*.42)-.5));"
    " float panels=1.-.09*(1.-smoothstep(.015,.055+fwidth(seam),seam)); float wear=.98+.025*hash31(worldPos*.43);"
    " vec3 amb=mix(vec3(.055,.075,.11),vec3(.19,.22,.24),sat(N.y*.5+.5));"
    " vec3 kd=(1.-F)*(1.-.12); vec3 c=tint.rgb*panels*wear*(amb+kd*NoL*vec3(1.08,.96,.82))+spec*NoL*4.1+sky*F*.42;"
    " finalColor=vec4(min(c,vec3(1.4)),tint.a); }\n";
static const char* BLAST_VS =
    "#version 330\n in vec3 vertexPosition; in vec2 vertexTexCoord; uniform mat4 mvp; out vec2 uv; void main(){uv=vertexTexCoord; gl_Position=mvp*vec4(vertexPosition,1.0);}";
static const char* BLAST_FS =
    "#version 330\n in vec2 uv; uniform float uAge; out vec4 finalColor; void main(){vec2 p=uv*2.0-1.0; float r=length(p); float n=sin(p.x*24.0+uAge*10.0)*sin(p.y*21.0-uAge*7.0)*0.08; float edge=1.0-smoothstep(0.65,0.98,r+n); float fade=1.0-smoothstep(0.35,1.0,uAge); vec3 c=mix(vec3(1.0,0.16,0.015),vec3(1.0,0.95,0.48),(1.0-smoothstep(0.05,0.75,r))); finalColor=vec4(c,edge*fade*0.9);}";
static Shader terrain_shader, unit_shader, blast_shader;
static int blast_age_loc = -1;
static Material terrain_material;
static Mesh terrain_mesh;
static Mesh sea_skirt;          /* flat sea from the edge of the terrain window to the horizon (real-world terrain only) */

/* the skirt's four rectangles around the window [x0, x1] x [z0, z1] (raylib x east, z south), out to 300 km beyond it;
 * wound like the terrain mesh, so the face points up */
static void sea_skirt_build(float x0, float x1, float z0, float z1) {
    const float R = 300000.0f, ox0 = x0 - R, ox1 = x1 + R, oz0 = z0 - R, oz1 = z1 + R;
    const float rect[4][4] = { { ox0, ox1, oz0, z0 }, { ox0, ox1, z1, oz1 }, { ox0, x0, z0, z1 }, { x1, ox1, z0, z1 } };
    float* v = sea_skirt.vertices;
    for (int r = 0; r < 4; r++) {
        float xa = rect[r][0], xb = rect[r][1], za = rect[r][2], zb = rect[r][3];
        const float t[6][2] = { { xa, zb }, { xb, zb }, { xa, za }, { xb, zb }, { xb, za }, { xa, za } };
        for (int k = 0; k < 6; k++) { *v++ = t[k][0]; *v++ = 0.0f; *v++ = t[k][1]; }
    }
    UpdateMeshBuffer(sea_skirt, 0, sea_skirt.vertices, 24 * 3 * (int)sizeof(float), 0);
}
static Texture2D terrain_height_tex;
static int terrain_grid_loc, terrain_water_loc, terrain_water_pass_loc, terrain_time_loc, terrain_light_loc, terrain_sky_loc, terrain_dirty = 1;
static int terrain_camera_loc=-1, terrain_sun_loc=-1, terrain_fog_loc=-1, terrain_snow_loc=-1, terrain_contour_loc=-1;
static Vector2 terrain_grid_origin;
static int unit_camera_loc=-1, unit_sun_loc=-1;
static int topo_lines;
#define TERRAIN_CELLS 383
#define TERRAIN_STRIDE 384
#define TERRAIN_GRID_VERTS (TERRAIN_STRIDE*TERRAIN_STRIDE)
#define TERRAIN_VERTS (TERRAIN_CELLS*TERRAIN_CELLS*6)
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
static Vector3 g_sun = { -0.38f, 0.42f, -0.78f };
static Vector3 g_terrain_sun_color, g_terrain_sky;
static float g_fog[3] = { 0.55f, 0.72f, 0.86f };
static int fx_active, g_weapon_sel = VWPN_IR;
static Vec3 g_mrender[VIPER_MAX_MISSILES]; static int g_mrender_on;   /* display-rate missile positions */
static ViperBrainPilot red_pilot, blue_pilot;
static unsigned seed = 1;
static Pose prev_j[VIPER_MAX_JETS], prev_m[VIPER_MAX_MISSILES], prev_t[VIPER_MAX_TRAFFIC];
#define TRAIL 240
typedef struct { Vector3 p[TRAIL]; int n, head; } Trail;
static Trail jtrail[VIPER_MAX_JETS], mtrail[VIPER_MAX_MISSILES];
static int episodes, successes;
typedef struct { Vector3 pos; float age; int active; } Blast;
static Blast blasts[32];

/* Pass 5 showcase terrain.  This heightfield is owned only by the viewer process and is installed after a scenario reset,
 * so the simulator collision/LOS and the rendered mesh sample the same 384 x 384 ridged fjord data without changing the
 * terrain pool used by training, evaluation, or any core test. */
#define SHOWCASE_HM_N 384
#define SHOWCASE_HM_CELL 200.0f
static float showcase_hm[SHOWCASE_HM_N * SHOWCASE_HM_N];
static unsigned g_terrain_gen;                 /* bumped whenever showcase_hm is regenerated */

static float showcase_hash(int x, int y, unsigned s) {
    unsigned h = s ^ (unsigned)x * 0x9E3779B9u ^ (unsigned)y * 0x85EBCA6Bu;
    h ^= h >> 16; h *= 0x7FEB352Du; h ^= h >> 15; h *= 0x846CA68Bu; h ^= h >> 16;
    return (float)(h & 0x00ffffffu) * (1.0f / 16777216.0f);
}
static float showcase_noise(float x, float y, unsigned s) {
    int ix = (int)floorf(x), iy = (int)floorf(y); float u = x - ix, v = y - iy;
    u = u * u * (3.0f - 2.0f * u); v = v * v * (3.0f - 2.0f * v);
    float a = showcase_hash(ix, iy, s), b = showcase_hash(ix + 1, iy, s);
    float c = showcase_hash(ix, iy + 1, s), d = showcase_hash(ix + 1, iy + 1, s);
    return (a + (b - a) * u) * (1.0f - v) + (c + (d - c) * u) * v;
}
static float showcase_ridge(float x, float y, unsigned s) {
    float r = 1.0f - fabsf(2.0f * showcase_noise(x, y, s) - 1.0f);
    return r * r;
}
/* the real-world terrain (the Isle of Man, core/data/isle_of_man.vmap) when it is loaded and not switched off */
static int g_island;
static int world_is_island(void) { return g_island && env.world.terrain_id == VIPER_TERRAIN_REAL; }
static void showcase_terrain_apply(void) {
    if (g_island && viper_vmap()) {
        viper_world_use_vmap(&env.world); env.heightmap = env.world.heightmap;
        for (int i = 0; i < VIPER_MAX_SAMS; i++) if (env.sams[i].alive)
            env.sams[i].pos.z = -viper_ground_height(&env.world, env.sams[i].pos.x, env.sams[i].pos.y);
        for (int i = 0; i < VIPER_MAX_GROUND; i++) if (env.ground[i].alive)
            env.ground[i].pos.z = -viper_ground_height(&env.world, env.ground[i].pos.x, env.ground[i].pos.y);
        return;
    }
    const float half = 0.5f * (SHOWCASE_HM_N - 1) * SHOWCASE_HM_CELL;
    float cx = env.jets[0].rb.pos.x, cy = env.jets[0].rb.pos.y;
    float x0 = floorf((cx - half) / SHOWCASE_HM_CELL) * SHOWCASE_HM_CELL;
    float y0 = floorf((cy - half) / SHOWCASE_HM_CELL) * SHOWCASE_HM_CELL;
    unsigned s = 0xA53C91E5u ^ seed * 0x9E3779B1u;
    for (int ix = 0; ix < SHOWCASE_HM_N; ix++) for (int iy = 0; iy < SHOWCASE_HM_N; iy++) {
        float wx = x0 + ix * SHOWCASE_HM_CELL, wy = y0 + iy * SHOWCASE_HM_CELL;
        float x = wx * 0.000115f, y = wy * 0.000115f;
        float r0 = showcase_ridge(x, y, s), r1 = showcase_ridge(x * 2.03f + 11.7f, y * 2.03f - 4.3f, s ^ 0xC8013EA4u);
        float r2 = showcase_ridge(x * 4.11f - 8.1f, y * 4.11f + 13.2f, s ^ 0xAD90777Du);
        float r3 = showcase_ridge(x * 8.23f + 2.4f, y * 8.23f - 6.9f, s ^ 0x7E95761Eu);
        float ridge = 0.52f * r0 + 0.27f * r1 * r0 + 0.14f * r2 * fmaxf(r0, r1) + 0.07f * r3;
        ridge = powf(ridge * 1.38f / sqrtf(1.0f + .35f * ridge * ridge), 1.32f);
        float broad = showcase_noise(x * .43f - 19.0f, y * .43f + 7.0f, s ^ 0x51E2A93Bu);
        float channel = sinf(wx * .00013f + 1.1f * sinf(wy * .000051f)) * 7600.0f;
        float fjord_d = fabsf(wy - cy - channel);
        float fjord = expf(-fjord_d * fjord_d / (2.0f * 2100.0f * 2100.0f));
        float tributary = expf(-powf(fabsf(wx - cx + 9000.0f * sinf(wy * .000082f)), 2.0f) /
                               (2.0f * 1450.0f * 1450.0f));
        float h = -360.0f + 3380.0f * ridge + 620.0f * (broad - .5f) - 1180.0f * fmaxf(fjord, .72f * tributary);
        showcase_hm[ix * SHOWCASE_HM_N + iy] = h;
    }
    env.world.terrain_id = 0; env.world.heightmap = showcase_hm; env.heightmap = showcase_hm;
    env.world.hm_n = SHOWCASE_HM_N; env.world.hm_cell = SHOWCASE_HM_CELL;
    env.world.hm_x0 = x0; env.world.hm_y0 = y0; env.world.hm_scale = 1.0f; env.world.ground_elev = 0.0f; env.world.los_mode = 0;
    g_terrain_gen++;
    for (int i = 0; i < VIPER_MAX_SAMS; i++) if (env.sams[i].alive)
        env.sams[i].pos.z = -viper_ground_height(&env.world, env.sams[i].pos.x, env.sams[i].pos.y);
    for (int i = 0; i < VIPER_MAX_GROUND; i++) if (env.ground[i].alive)
        env.ground[i].pos.z = -viper_ground_height(&env.world, env.ground[i].pos.x, env.ground[i].pos.y);
}


static Vector3 ned2r(Vec3 v) { Vector3 r = { v.y, -v.z, -v.x }; return r; }       /* NED -> raylib Y-up */
static void fx_explosion(Vector3 p, float s);
static Vector3 g_listener;
static void audio_explosion(Vec3 pos, Vector3 cam);
static void add_blast(Vec3 pos) {
    fx_explosion(ned2r(pos), 1.0f);
    audio_explosion(pos, g_listener);
    for (int i=0;i<32;i++) if (!blasts[i].active) { blasts[i]=(Blast){ned2r(pos),0,1}; return; }
}
static Vec3 body2ned(const Pose* p, float bx, float by, float bz, float s) { Vec3 w = qrot(p->q, v3(bx * s, by * s, bz * s)); return v3add(p->pos, w); }
static Vector3 body2r(const Pose* p, float bx, float by, float bz, float s) { return ned2r(body2ned(p, bx, by, bz, s)); }

static void trail_push(Trail* t, Vector3 p) { t->p[t->head] = p; t->head = (t->head + 1) % TRAIL; if (t->n < TRAIL) t->n++; }
static void clear_trails(void) { memset(jtrail, 0, sizeof(jtrail)); memset(mtrail, 0, sizeof(mtrail)); }

static int g_sim_agents = 1;              /* blue jets in the next reset (2 for the furball) */
static void sim_reset(void) {
    memset(act_buf, 0, sizeof(act_buf));
    env.observations = obs_buf; env.final_observations = fobs_buf; env.final_privileged = fpriv_buf; env.actions = act_buf;
    env.rewards = rew_buf; env.terminals = term_buf; env.truncations = trunc_buf; env.heightmap = NULL; env.masks = mask_buf;
    viper_env_init(&env, seed * 2654435761u + 7u, g_sim_agents, scen_idx, level);
    env.use_vmap = (uint8_t)(g_island && viper_vmap() != NULL);   /* scenario episodes over the island too */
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

/* per-slot identity (set by the match setup), read by the airframe painter and the HUD */
enum { LIV_VIPER = 0, LIV_WING, LIV_CRIMSON, LIV_KESTREL, LIV_SPLINTER, LIV_BOSS, LIV_CHARRED, LIV_COUNT };
static char g_callsign[VIPER_MAX_JETS][16];
static uint8_t g_livery[VIPER_MAX_JETS];
static float g_water_level;                    /* raylib Y of the showcase sea (0 = none), set by draw_terrain */
static Vector3 g_view_pos;                     /* camera of the frame being drawn: close-up level of detail */

#include "viper_airframe.h"

static void renderer_init(void) {
    airframe_load();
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
    terrain_grid_loc=GetShaderLocation(terrain_shader,"uGridOrigin");
    terrain_water_loc=GetShaderLocation(terrain_shader,"uWaterLevel");
    terrain_water_pass_loc=GetShaderLocation(terrain_shader,"uWaterPass");
    terrain_time_loc=GetShaderLocation(terrain_shader,"uTerrainTime");
    terrain_light_loc=GetShaderLocation(terrain_shader,"uTerrainSunColor");
    terrain_sky_loc=GetShaderLocation(terrain_shader,"uTerrainSky");
    unit_camera_loc=GetShaderLocation(unit_shader,"uCameraPos"); unit_sun_loc=GetShaderLocation(unit_shader,"uSunDir");
    unit_shader.locs[SHADER_LOC_MATRIX_MODEL]=GetShaderLocation(unit_shader,"matModel");

    terrain_mesh.vertexCount=TERRAIN_VERTS; terrain_mesh.triangleCount=TERRAIN_CELLS*TERRAIN_CELLS*2;
    terrain_mesh.vertices=MemAlloc((unsigned int)(TERRAIN_VERTS*3*sizeof(float)));
    terrain_mesh.normals=MemAlloc((unsigned int)(TERRAIN_VERTS*3*sizeof(float)));
    UploadMesh(&terrain_mesh,true);
    sea_skirt.vertexCount=24; sea_skirt.triangleCount=8;
    sea_skirt.vertices=MemAlloc(24*3*sizeof(float)); sea_skirt.normals=MemAlloc(24*3*sizeof(float));
    for (int k=0;k<24;k++) sea_skirt.normals[3*k+1]=1.0f;
    UploadMesh(&sea_skirt,true);
    static float empty[TERRAIN_GRID_VERTS];
    terrain_height_tex=LoadTextureFromImage((Image){empty,TERRAIN_STRIDE,TERRAIN_STRIDE,1,PIXELFORMAT_UNCOMPRESSED_R32});
    SetTextureFilter(terrain_height_tex,TEXTURE_FILTER_BILINEAR);
    SetTextureWrap(terrain_height_tex,TEXTURE_WRAP_CLAMP);
    terrain_material.maps[MATERIAL_MAP_DIFFUSE].texture=terrain_height_tex;
}

static void renderer_unload(void) {
    airframe_unload();
    UnloadMesh(terrain_mesh); UnloadMesh(sea_skirt); UnloadMaterial(terrain_material);
    /* UnloadMaterial releases terrain_shader in this raylib build. */
    if (IsShaderValid(unit_shader)) UnloadShader(unit_shader);
    if (IsShaderValid(blast_shader)) UnloadShader(blast_shader);
}

static Vector3 viewer_sun_dir(void) {
    Vector3 s=g_sun; float n=sqrtf(s.x*s.x+s.y*s.y+s.z*s.z)+1.0e-8f;
    return (Vector3){s.x/n,s.y/n,s.z/n};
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
    float d = Vector3Distance(p, camera);
    float t = vclampf((d - 1500.0f) / 8500.0f, 0.0f, 1.0f);
    t = t * t * (3.0f - 2.0f * t);
    return 1.0f + 1.2f * t;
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
    const float cell=200.0f;
    float gx=floorf(focus.x/(8*cell)+.5f)*(8*cell)-(TERRAIN_CELLS/2)*cell;
    float gy=floorf(focus.y/(8*cell)+.5f)*(8*cell)-(TERRAIN_CELLS/2)*cell;
    static float hgt[TERRAIN_STRIDE][TERRAIN_STRIDE], top, cached_gx, cached_gy;
    static Vector3 nrm[TERRAIN_STRIDE][TERRAIN_STRIDE];
    if (terrain_dirty || gx != cached_gx || gy != cached_gy) {
        top=-1.0e30f;
        for(int i=0;i<=TERRAIN_CELLS;i++) for(int j=0;j<=TERRAIN_CELLS;j++) {
            float h=viper_ground_height(&env.world,gx+i*cell,gy+j*cell); hgt[i][j]=h; if(h>top) top=h;
        }
        for(int i=0;i<=TERRAIN_CELLS;i++) for(int j=0;j<=TERRAIN_CELLS;j++) {
            int il=i>0?i-1:i, ir=i<TERRAIN_CELLS?i+1:i, jl=j>0?j-1:j, jr=j<TERRAIN_CELLS?j+1:j;
            float dh_dn=(hgt[ir][j]-hgt[il][j])/(float)(ir-il?ir-il:1)/cell;
            float dh_de=(hgt[i][jr]-hgt[i][jl])/(float)(jr-jl?jr-jl:1)/cell;
            Vector3 n={-dh_de,1.0f,dh_dn}; float nl=sqrtf(n.x*n.x+n.y*n.y+n.z*n.z)+1.0e-8f;
            nrm[i][j]=(Vector3){n.x/nl,n.y/nl,n.z/nl};
        }
        int v=0;
        for(int i=0;i<TERRAIN_CELLS;i++) for(int j=0;j<TERRAIN_CELLS;j++) {
            int ii[6]={i,i,i+1,i,i+1,i+1}, jj[6]={j,j+1,j,j+1,j+1,j};
            for(int k=0;k<6;k++) {
                int a=ii[k],b=jj[k],q=v*3;
                terrain_mesh.vertices[q+0]=gy+b*cell; terrain_mesh.vertices[q+1]=hgt[a][b]; terrain_mesh.vertices[q+2]=-(gx+a*cell);
                terrain_mesh.normals[q+0]=nrm[a][b].x; terrain_mesh.normals[q+1]=nrm[a][b].y; terrain_mesh.normals[q+2]=nrm[a][b].z; v++;
            }
        }
        UpdateMeshBuffer(terrain_mesh,0,terrain_mesh.vertices,TERRAIN_VERTS*3*(int)sizeof(float),0);
        UpdateMeshBuffer(terrain_mesh,2,terrain_mesh.normals,TERRAIN_VERTS*3*(int)sizeof(float),0);
        UpdateTexture(terrain_height_tex, hgt);
        { const float W=TERRAIN_CELLS*cell; sea_skirt_build(gy, gy+W, -(gx+W), -gx); }
        terrain_dirty=0; cached_gx=gx; cached_gy=gy;
    }
    Vector3 sun=viewer_sun_dir(); float cam[3]={camera.x,camera.y,camera.z}, sunv[3]={sun.x,sun.y,sun.z};
    float fog[3]={g_fog[0],g_fog[1],g_fog[2]}, snowline=fmaxf(1380.0f,top-640.0f); int contours=topo_lines;
    SetShaderValue(terrain_shader,terrain_camera_loc,cam,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_sun_loc,sunv,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_fog_loc,fog,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_snow_loc,&snowline,SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain_shader,terrain_contour_loc,&contours,SHADER_UNIFORM_INT);
    float grid[2]={gy,-gx}, water=0.0f, time=(float)GetTime();
    terrain_grid_origin=(Vector2){grid[0],grid[1]};
    float light[3]={g_terrain_sun_color.x,g_terrain_sun_color.y,g_terrain_sun_color.z};
    float sky[3]={g_terrain_sky.x,g_terrain_sky.y,g_terrain_sky.z};
    SetShaderValue(terrain_shader,terrain_grid_loc,grid,SHADER_UNIFORM_VEC2);
    SetShaderValue(terrain_shader,terrain_light_loc,light,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_sky_loc,sky,SHADER_UNIFORM_VEC3);
    SetShaderValue(terrain_shader,terrain_time_loc,&time,SHADER_UNIFORM_FLOAT);
    int island = world_is_island();
    int water_enabled = env.world.hm_n > 0 && (top > 1000.0f || island) && terrain_water_loc >= 0;
    water = !water_enabled ? 0.0f : island ? 1.0f : 330.0f;       /* the island's sea is 0 m, its land above 0.5 m */
    g_water_level = water;
    int water_pass = 0;
    SetShaderValue(terrain_shader,terrain_water_loc,&water,SHADER_UNIFORM_FLOAT);
    SetShaderValue(terrain_shader,terrain_water_pass_loc,&water_pass,SHADER_UNIFORM_INT);
    DrawMesh(terrain_mesh,terrain_material,MatrixIdentity());
    if (island) DrawMesh(sea_skirt,terrain_material,MatrixIdentity());
    if (water_enabled) {
        water_pass = 1;
        SetShaderValue(terrain_shader,terrain_water_pass_loc,&water_pass,SHADER_UNIFORM_INT);
        BeginBlendMode(BLEND_ALPHA);
        DrawMesh(terrain_mesh,terrain_material,MatrixIdentity());
        if (island) DrawMesh(sea_skirt,terrain_material,MatrixIdentity());
        EndBlendMode();
        water_pass = 0;
        water=0.0f;
        SetShaderValue(terrain_shader,terrain_water_pass_loc,&water_pass,SHADER_UNIFORM_INT);
        SetShaderValue(terrain_shader,terrain_water_loc,&water,SHADER_UNIFORM_FLOAT);
    }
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

static void draw_mach_vapor(const Pose* pose, float scale, float mach) {
    if (mach < .96f || mach > 1.04f) return;
    float strength=1.0f-fabsf(mach-1.0f)/.04f;
    unsigned char alpha=(unsigned char)(38.0f+42.0f*strength);
    Color vapor={191,224,235,alpha};
    const int sides=20;
    for(int k=0;k<sides;k++) {
        float a0=2.0f*PI_F*k/sides, a1=2.0f*PI_F*(k+1)/sides;
        Vector3 near0=body2r(pose,2.2f,1.05f*cosf(a0),1.05f*sinf(a0),scale);
        Vector3 near1=body2r(pose,2.2f,1.05f*cosf(a1),1.05f*sinf(a1),scale);
        Vector3 far0=body2r(pose,-3.0f,4.2f*cosf(a0),4.2f*sinf(a0),scale);
        Vector3 far1=body2r(pose,-3.0f,4.2f*cosf(a1),4.2f*sinf(a1),scale);
        tri(near0,far0,far1,vapor); tri(near0,far1,near1,vapor);
    }
}

/* true-to-scale round for close cameras (missile cam, replay tracking shots): 3 m body, seeker dome, canards and tail */
static void draw_missile_close(Vector3 c, Vector3 dir, Color band) {
    Vector3 axis = fabsf(dir.y) < 0.9f ? (Vector3){ 0, 1, 0 } : (Vector3){ 1, 0, 0 };
    Vector3 side = norm3(Vector3CrossProduct(dir, axis)), up = norm3(Vector3CrossProduct(dir, side));
    Vector3 tail = Vector3Subtract(c, Vector3Scale(dir, 1.55f)), nose = Vector3Add(c, Vector3Scale(dir, 1.25f));
    Color body = { 214, 216, 210, 255 }, dark = { 46, 50, 56, 255 };
    DrawCylinderEx(tail, nose, .13f, .13f, 14, body);
    DrawCylinderEx(nose, Vector3Add(nose, Vector3Scale(dir, .34f)), .13f, .045f, 14, dark);
    DrawCylinderEx(Vector3Add(c, Vector3Scale(dir, .62f)), Vector3Add(c, Vector3Scale(dir, .74f)), .137f, .137f, 14, band);
    DrawCylinderEx(Vector3Subtract(tail, Vector3Scale(dir, .16f)), tail, .085f, .11f, 12, dark);
    for (int k = 0; k < 4; k++) {
        Vector3 r = Vector3Normalize(Vector3Add(Vector3Scale(side, (k == 0 || k == 3) ? 1.0f : -1.0f), Vector3Scale(up, k < 2 ? 1.0f : -1.0f)));
        const float fin[2][4] = { { .15f, .62f, .40f, .20f }, { 1.02f, .26f, .21f, .05f } };      /* station, root chord, span, tip chord */
        for (int n = 0; n < 2; n++) {
            Vector3 root = n ? Vector3Add(c, Vector3Scale(dir, fin[n][0])) : Vector3Add(tail, Vector3Scale(dir, fin[n][0] + .45f));
            Vector3 a = Vector3Add(root, Vector3Scale(r, .12f)), b = Vector3Subtract(a, Vector3Scale(dir, fin[n][1]));
            Vector3 t = Vector3Add(Vector3Subtract(b, Vector3Scale(dir, -fin[n][3])), Vector3Scale(r, fin[n][2])), u = Vector3Add(b, Vector3Scale(r, fin[n][2]));
            tri(a, b, u, body); tri(a, u, t, body); tri(u, b, a, shade(body, .72f)); tri(t, u, a, shade(body, .72f));
        }
    }
}

static void draw_world(float f, int overlay, float scale, Vector3 camera, int hidden_jet) {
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
        if (overlay) { draw_ring(p, 35000.0f, (Color){ 255, 40, 40, 70 }); draw_ring(p, 20000.0f, (Color){ 255, 60, 40, 50 }); }
        if (overlay && s->state >= SAM_SEARCH) {                                         /* active radar cone toward the blue jet + LOS ray */
            Vec3 bp = env.jets[0].rb.pos; Vec3 sp = s->pos; sp.z -= 12.0f;
            int clear = viper_los_clear(&env.world, sp, bp);
            DrawLine3D(p, ned2r(bp), clear ? (Color){ 255, 80, 80, 255 } : (Color){ 90, 90, 90, 255 });
        }
    }
    for (int i = 0; i < VIPER_MAX_TRAFFIC; i++) if (env.traffic[i].active) { Pose pp = lerp_pose(prev_t[i], (Pose){ env.traffic[i].rb.pos, env.traffic[i].rb.q }, f); draw_jet(&pp, aircraft_scale(ned2r(pp.pos),camera), NULL); }
    for (int i = 0; i < env.n_jets; i++) {
        const JetState* j = &env.jets[i]; if (!j->alive) continue;
        Pose pp = lerp_pose(prev_j[i], (Pose){ j->rb.pos, j->rb.q }, f);
        float js=aircraft_scale(ned2r(pp.pos),camera);
        if (!fx_active) draw_trail_ribbon(&jtrail[i], j->team == 0 ? (Color){ 90, 190, 255, 255 } : (Color){ 255, 95, 85, 255 }, camera, fmaxf(0.5f,Vector3Distance(ned2r(pp.pos),camera)*0.00045f), ned2r(pp.pos), 12.0f*js);
        if (i != hidden_jet) {
            draw_jet(&pp, js, j);
            draw_mach_vapor(&pp,js,j->mach);
        }
        if (overlay) {
            Vector3 c0 = ned2r(pp.pos), c1 = ned2r(v3add(pp.pos, v3scale(j->rb.vel, 6.0f)));
            Vector3 start=Vector3Add(c0,Vector3Scale(norm3(Vector3Subtract(c1,c0)),12.0f*js));
            bold_segment(start, c1, camera, fmaxf(0.5f,Vector3Distance(c0,camera)*0.0005f), GREEN);
            if (j->radar_on && j->team == 0) { Vec3 fwd = qrot(pp.q, v3(1, 0, 0)); for (int k = 0; k < 8; k++) { float a = k * PI_F / 4; Vec3 d = qrot(pp.q, v3(cosf(1.0f) * 1.0f, sinf(1.0f) * cosf(a), sinf(1.0f) * sinf(a))); (void)fwd; DrawLine3D(c0, ned2r(v3add(pp.pos, v3scale(d, 15000.0f))), (Color){ 60, 220, 255, 80 }); } }
        }
    }
    for (int i = 0; i < VIPER_MAX_MISSILES; i++) {
        const MissileState* m = &env.missiles[i]; if (!m->active) continue;
        Vec3 p = g_mrender_on ? g_mrender[i] : v3add(prev_m[i].pos, v3scale(v3sub(m->pos, prev_m[i].pos), f));
        Color c = m->type == MSL_BOMB ? (Color){ 230, 200, 60, 255 } : (m->team == 0 ? (Color){ 75, 220, 255, 255 } : (Color){ 255, 65, 35, 255 });
        Vector3 center=ned2r(p), dir=norm3(ned2r(m->vel)); float s=object_scale(center,camera,500.0f,80.0f);
        float cue_width=fmaxf(0.8f,Vector3Distance(center,camera)*0.0007f);
        if (!fx_active) draw_trail_ribbon(&mtrail[i],c,camera,cue_width,center,10.0f*s);
        if (overlay) { float start=8.0f*s; Vector3 ahead=Vector3Add(center,Vector3Scale(dir,start+500.0f)); bold_segment(Vector3Add(center,Vector3Scale(dir,start)),ahead,camera,cue_width,c); }
        if (m->type != MSL_BOMB && Vector3Distance(center,camera) < 90.0f) { draw_missile_close(center,dir,c); continue; }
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

#include "viewer_fx.inc"
#include "viewer_cloud.inc"
/* the mouse and the confirm key, with a scripted override so the headless tests can click through the menus */
static int g_test_mouse, g_test_button;            /* g_test_button: 1 pressed this frame, 2 held, 3 released */
static Vector2 g_test_point;
static Vector2 viewer_mouse(void) { return g_test_mouse ? g_test_point : GetMousePosition(); }
static int viewer_mouse_pressed(void) { return g_test_mouse ? g_test_button == 1 : IsMouseButtonPressed(MOUSE_BUTTON_LEFT); }
static int viewer_mouse_down(void) { return g_test_mouse ? g_test_button == 1 || g_test_button == 2 : IsMouseButtonDown(MOUSE_BUTTON_LEFT); }
static int viewer_mouse_released(void) { return g_test_mouse ? g_test_button == 3 : IsMouseButtonReleased(MOUSE_BUTTON_LEFT); }
static int viewer_alt_down(void) { return IsKeyDown(KEY_LEFT_ALT) || IsKeyDown(KEY_RIGHT_ALT); }
static int viewer_enter_pressed(void) { return (IsKeyPressed(KEY_ENTER) || IsKeyPressed(KEY_KP_ENTER)) && !viewer_alt_down(); }
static void viewer_cursor(int show) {
    if (IsWindowHidden()) return;
    if (show) EnableCursor(); else DisableCursor();
}

#include "viewer_game.inc"
#include "viper_audio.h"
#include "viper_replay.h"
#include "viewer_main.inc"
