"""Isolated read-only CPU pilot diagnostic.

Run from the repository root with: python tests/diagnose_pilot.py
Requires MSVC 2022 Community and the existing frozen pilot and DLZ binary.
Only generated copies under build/diagnostic are instrumented.

Runs 0/1 are 200-episode symmetric BVR/WVR, using 100 paired seeds with
physical sides swapped. Aircraft hardware/loadout, MSL altitude, speed, and
intent match; terrain and weather retain DR-1. Runs 2/3 audit 500 normal
BVR episodes against scripted/frozen brain Red. Runs 4/5 repeat the
symmetric test with the Blue-only runway track suppressed for attribution.

shots.csv records each Blue missile launch. result 1 means damage-producing
proximity-fuze contact, 0 means no contact before expiry or episode end,
and 2 means still flying at episode end (excluded from hit/miss averages).
pk is the launch-time FCC defended-target estimate. dlz_norm is the FCC
AMRAAM range/R50 against NOTCH_CM, capped at 2, including on IR shots.
It is not an uncapped range/Rmax ratio. Terminal ammo is captured before
automatic reset. killer is fatal missile type plus one, zero otherwise.
CRASH_HULL includes terrain contact and possible aircraft collisions.

The reported exchange follows test_opponent: Red shot-downs / all Blue
aircraft losses. This asymmetric metric and Blue-terminated episodes
prevent a near-one expectation from serving as proof of hook parity.
"""
from pathlib import Path
import subprocess, os, csv, json
from collections import Counter
R = Path(__file__).resolve().parents[1]
D = R / 'build/diagnostic'
D.mkdir(parents=True, exist_ok=True)

def edit(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)
src = []
for p in (R / 'core/src').glob('*.c'):
    s = p.read_text()
    if p.name == 'viper_scenarios.c':
        s = 'extern int symmetric;\nextern __declspec(thread) int side_flip;\n' + s
        s = edit(s, 'int slow_low = (viper_rnd(e) % 100u) < 18u;', 'int slow_low = (viper_rnd(e) % 100u) < 18u; if(symmetric) { slow_low=0; defensive=0; }')
        marker = '    e->max_ticks = 3000;\n}\n\nstatic void gen_sead(ViperEnv* e)'
        s = edit(s, marker, '\n    if(symmetric) {\n        JetState original=e->jets[0];\n        float alt=-original.rb.pos.z, speed=v3len(original.rb.vel);\n        for(int j=0;j<2;j++) {\n            float sign=(j?1.0f:-1.0f)*(side_flip?-1.0f:1.0f);\n            spawn_air(e,j,bx+sign*sep*.5f*ux,by+sign*sep*.5f*uy,\n                alt-ground_msl(e,bx+sign*sep*.5f*ux,by+sign*sep*.5f*uy),bearing+((j^side_flip)?3.14159265f:0),speed,j,4,2,0,0);\n            JetState pose=e->jets[j];\n            e->jets[j]=original; e->jets[j].rb=pose.rb; e->jets[j].team=j;\n            viper_jet_refresh(&e->jets[j],&e->world); viper_flcs_prime(&e->jets[j]);\n            agent_intent(e,j,MODE_ENGAGE_AIR,v3(bx-sign*sep*.5f*ux,by-sign*sep*.5f*uy,-alt),alt,speed,1);\n        }\n    }\n' + marker)
    if p.name == 'viper_fcc.c':
        s = 'extern int symmetric;\n' + s
        s = edit(s, 'if (code == ENT_RUNWAY) {', 'if (code == ENT_RUNWAY) { if (symmetric == 2) return 0;')
    if p.name == 'viper_weapons.c':
        s = '#include "viper_env.h"\nextern void audit_launch(ViperEnv*,int);\nextern void audit_hit(ViperEnv*,int,float);\n' + s
        s = edit(s, 'm->owner = (int8_t)jet; m->target = (int8_t)target; m->type = (uint8_t)type; m->active = 1; m->team = j->team;', 'm->owner = (int8_t)jet; m->target = (int8_t)target; m->type = (uint8_t)type; m->active = 1; m->team = j->team; audit_launch(e,(int)(m-e->missiles));')
        s = edit(s, 'viper_jet_damage(e, m->target, dmg, m->type == MSL_SAM ? -1 : m->owner);', 'audit_hit(e,mi,dmg); viper_jet_damage(e, m->target, dmg, m->type == MSL_SAM ? -1 : m->owner);')
    if p.name == 'viper_env.c':
        s = '#include "viper_env.h"\nextern void audit_terminal(ViperEnv*);\n' + s
        s = edit(s, '        e->log.n_episodes++;', '        audit_terminal(e);\n        e->log.n_episodes++;')
    t = D / p.name
    t.write_text(s)
    src.append(str(t))
h = r"""
#define main unused_main
#include "HARNESS"
#undef main
#include "viper_fcc.h"
int symmetric;
__declspec(thread) int side_flip;
typedef struct {int type,result; float pk,rn;} Shot;
typedef struct {Shot shots[256]; int count,slot[VIPER_MAX_MISSILES],ammo,ir,reason,killer,outcome,rs,bl;} Record;
__declspec(thread) static Record* rec;
void audit_launch(ViperEnv* e,int m) {
    rec->slot[m]=-1;
    MissileState* ms=&e->missiles[m];
    if(ms->owner!=0 || rec->count>=256) return;
    int k=rec->count++; rec->slot[m]=k;
    Shot* s=&rec->shots[k]; s->type=ms->type; s->pk=s->rn=-1;
    int slot=viper_fcc_slot_of(e,0,ms->target);
    if(slot>=0) {FccTrack* t=&e->fcc[0].trk[slot]; s->pk=ms->type==MSL_AMRAAM?t->pk_aam:t->pk_ir; s->rn=t->rn[DLZ_DEF_NOTCH_CM];}
}
void audit_hit(ViperEnv* e,int m,float damage) {
    MissileState* ms=&e->missiles[m];
    if(ms->owner==0 && rec->slot[m]>=0) rec->shots[rec->slot[m]].result=1;
    if(ms->target==0 && damage>=e->jets[0].health) rec->killer=ms->type+1;
}
void audit_terminal(ViperEnv* e) {
    rec->ammo=e->jets[0].n_amraam; rec->ir=e->jets[0].n_aim9; rec->reason=e->jets[0].crash_reason;
    rec->outcome=e->episode_success?1:(!e->jets[0].alive?-1:0);
    for(int m=0;m<VIPER_MAX_MISSILES;m++)
        if(e->missiles[m].active && e->missiles[m].owner==0 && rec->slot[m]>=0) rec->shots[rec->slot[m]].result=2;
}
int main(int argc,char** argv) {
    if(argc!=2 || !viper_dlz_load("core/data/dlz_lut.bin")) return 2;
    ViperNN* nn=viper_nn_load(argv[1]); if(!nn)return 2;
    Host initial; memset(&initial,0,sizeof(initial)); viper_env_init(&initial.env,1,1,SCEN_BVR,2);
    FILE* f=fopen("build/diagnostic/episodes.csv","w");
    FILE* g=fopen("build/diagnostic/shots.csv","w");
    if(!f || !g)return 2;
    fprintf(f,"run,episode,outcome,amraam,aim9,crash,killer,redshot,bluelost\n");
    fprintf(g,"run,episode,shot,type,result,pk,dlz_norm\n");
    for(int run=0;run<6;run++) {
        int n=(run<2 || run>=4)?200:500,k; symmetric=run>=4?2:(run<2);
        Record* records=calloc(n,sizeof(Record)); if(!records)return 2;
#pragma omp parallel for schedule(dynamic,1)
        for(k=0;k<n;k++) {
            Host* h=malloc(sizeof(Host)); rec=&records[k];
            for(int m=0;m<VIPER_MAX_MISSILES;m++)rec->slot[m]=-1;
            side_flip=symmetric ? k%2 : 0;
            uint32_t seed=(uint32_t)((8200019ull+7919ull*(symmetric?k/2:k))%0x00FFFFFFu+1);
            episode(h,run==2?NULL:nn,nn,(run==1 || run==5)?SCEN_WVR:SCEN_BVR,2,seed);
            rec->rs=(int)h->env.last_metrics[VM_RED_SHOT]; rec->bl=(int)h->env.last_metrics[VM_BLUE_LOST];
            free(h);
        }
        for(k=0;k<n;k++) {
            Record* r=&records[k];
            fprintf(f,"%d,%d,%d,%d,%d,%d,%d,%d,%d\n",run,k,r->outcome,r->ammo,r->ir,r->reason,r->killer,r->rs,r->bl);
            for(int j=0;j<r->count;j++) {
                Shot* s=&r->shots[j];
                fprintf(g,"%d,%d,%d,%d,%d,%.8g,%.8g\n",run,k,j,s->type,s->result,s->pk,s->rn);
            }
        }
        free(records); fflush(f); fflush(g); printf("completed run %d\n",run); fflush(stdout);
    }
    fclose(f); fclose(g); viper_nn_free(nn); return 0;
}
"""
(D / 'audit.c').write_text(h.replace('HARNESS', (R / 'tests/test_opponent.c').as_posix()))
vc = 'C:\\Program Files\\Microsoft Visual Studio\\2022\\Community\\VC\\Auxiliary\\Build\\vcvars64.bat'
cmd = f'''call "{vc}" >nul 2>&1 && cl /nologo /O2 /std:c11 /fp:precise /arch:AVX2 /openmp /Icore/include /Fo:build/diagnostic/ /Fe:build/diagnostic/audit.exe "{D / 'audit.c'}" ''' + ' '.join((f'"{s}"' for s in src))
(D / 'compile.bat').write_text('@echo off\n' + cmd + '\n')
subprocess.run(['cmd', '/c', str(D / 'compile.bat')], cwd=R, check=True)
subprocess.run([str(D / 'audit.exe'), 'train/checkpoints/final/viper_pilot.bin'], cwd=R, check=True, env=os.environ | {'OMP_NUM_THREADS': '8'})
rows = list(csv.DictReader((D / 'episodes.csv').open()))
shots = list(csv.DictReader((D / 'shots.csv').open()))
summary = {}
for run in range(6):
    rr = [r for r in rows if int(r['run']) == run]
    result = {'wlt': [sum((int(r['outcome']) == v for r in rr)) for v in (1, -1, 0)], 'exchange': sum((int(r['redshot']) for r in rr)) / max(1, sum((int(r['bluelost']) for r in rr))), 'crashes': dict(Counter((r['crash'] for r in rr if int(r['outcome']) == -1))), 'fatal_missile_type_plus_one': dict(Counter((r['killer'] for r in rr if int(r['outcome']) == -1)))}
    for outcome in (-1, 0):
        ss = [r for r in rr if int(r['outcome']) == outcome]
        result[str(outcome)] = {'n': len(ss), **{k: sum((int(r[k]) for r in ss)) / max(1, len(ss)) for k in ('amraam', 'aim9')}, 'zero_amraam_pct': 100 * sum((int(r['amraam']) == 0 for r in ss)) / max(1, len(ss))}
    for outcome in (0, 1, 2):
        ss = [s for s in shots if int(s['run']) == run and int(s['result']) == outcome]
        result[f'shot_{outcome}'] = {'n': len(ss), **{k: sum((float(s[k]) for s in ss)) / max(1, len(ss)) for k in ('pk', 'dlz_norm')}}
    summary[run] = result
(D / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))
