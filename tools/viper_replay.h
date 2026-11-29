/* Viewer-only recording. Position snapshots are kept at 10 Hz; missiles use
 * a sparse stream keyed by frame and simulator slot. */
enum { REPLAY_FRAMES = 3601, REPLAY_MISSILES = 12288, REPLAY_DECISIONS = 5120 };
enum { RP_LAUNCH = 1, RP_FLARE = 2, RP_HIT = 4, RP_KILL = 8 };
typedef struct {
    Vector3 position;
    int16_t forward[3], up[3];
    float mach, g, health;
    uint8_t ref, confidence, events, charges;
} ReplayJet;
typedef struct {
    ReplayJet jet[2];
    uint16_t missile_start;
    uint8_t missile_count;
} ReplayFrame;
typedef struct {
    Vector3 position;
    uint8_t slot, team;
    int8_t owner;
} ReplayMissile;
typedef struct {
    uint16_t tick;
    uint8_t side, ref, weapon, cm, ref_pct, weapon_pct, cm_pct;
} ReplayDecision;
static struct {
    ReplayFrame frame[REPLAY_FRAMES];
    ReplayMissile missile[REPLAY_MISSILES];
    ReplayDecision decision[REPLAY_DECISIONS];
    int count, missile_count, decision_count, merge_frame, launches;
    float next, closest, peak_g, cursor, yaw, pitch, zoom, speed;
    int playing, auto_frame;
} replay;

static void replay_reset(void) {
    replay.count = replay.missile_count = replay.decision_count = replay.launches = 0;
    replay.next = 0;
    replay.merge_frame = 0;
    replay.closest = INFINITY;
    replay.peak_g = 0;
}

static void replay_decision(int jet, const ViperNetTrace* trace) {
    if (replay.decision_count >= REPLAY_DECISIONS || g_match_t > 360.f) return;
    if (jet != 0) {
        if (env.jets[jet].team == env.jets[0].team) return;
        for (int i = 1; i < jet; ++i)
            if (env.jets[i].team != env.jets[0].team) return;
    }
    const int cm_offset = VIPER_N_TGT+VIPER_N_WPN+VIPER_N_REF+VIPER_N_DAZ+VIPER_N_DEL+
                          VIPER_N_GFRAC+VIPER_N_SPEED+VIPER_N_FLOOR;
    int ref=trace->action[A_REF], weapon=trace->action[A_WPN], cm=trace->action[A_CM];
    replay.decision[replay.decision_count++] = (ReplayDecision){
        (uint16_t)roundf(100*g_match_t),(uint8_t)(jet!=0),(uint8_t)ref,(uint8_t)weapon,(uint8_t)cm,
        (uint8_t)roundf(100*trace->probability[VIPER_N_TGT+VIPER_N_WPN+ref]),
        (uint8_t)roundf(100*trace->probability[VIPER_N_TGT+weapon]),
        (uint8_t)roundf(100*trace->probability[cm_offset+cm])
    };
}

static void replay_capture(int terminal) {
    if (replay.count >= REPLAY_FRAMES || (!terminal && g_match_t+.0001f < replay.next)) return;
    int frame_index = replay.count++;
    replay.next = replay.count*.1f;
    ReplayFrame* frame = &replay.frame[frame_index];
    ReplayFrame* prev = frame_index ? frame-1 : NULL;
    memset(frame,0,sizeof *frame);
    int jets[] = {0,1};
    for (int i = 1; i < env.n_jets; ++i) {
        if (env.jets[i].team != env.jets[0].team) { jets[1] = i; break; }
    }
    for (int side = 0; side < 2; ++side) {
        int i = jets[side];
        const JetState* source = &env.jets[i];
        ReplayJet* j = &frame->jet[side];
        j->position = ned2r(source->rb.pos);
        Vector3 f = ned2r(qrot(source->rb.q,v3(1,0,0)));
        Vector3 u = ned2r(qrot(source->rb.q,v3(0,0,-1)));
        j->forward[0]=(int16_t)(32767*f.x); j->forward[1]=(int16_t)(32767*f.y); j->forward[2]=(int16_t)(32767*f.z);
        j->up[0]=(int16_t)(32767*u.x); j->up[1]=(int16_t)(32767*u.y); j->up[2]=(int16_t)(32767*u.z);
        j->mach = source->mach;
        j->g = source->nz;
        j->health = source->alive ? source->health : 0;
        j->ref = (uint8_t)gp.last[i][A_REF];
        j->charges = source->cm_charges;
        const ViperNetTrace* trace = &gp.trace[i];
        if (trace->hidden_count && j->ref < VIPER_N_REF) {
            int ref = trace->action[A_REF];
            if (ref == j->ref) {
                float p = trace->probability[VIPER_N_TGT+VIPER_N_WPN+ref];
                j->confidence = (uint8_t)(1+roundf(vclampf(p,0,1)*100));
            }
        }
        if (prev) {
            const ReplayJet* before = &prev->jet[side];
            if (j->health < before->health) j->events |= RP_HIT;
            if (j->health <= 0 && before->health > 0) j->events |= RP_KILL;
            if (j->charges < before->charges) j->events |= RP_FLARE;
        }
        if (side == 0) replay.peak_g = fmaxf(replay.peak_g,fabsf(j->g));
    }
    float distance = Vector3Distance(frame->jet[0].position,frame->jet[1].position);
    if (distance < replay.closest) { replay.closest = distance; replay.merge_frame = frame_index; }
    frame->missile_start = (uint16_t)replay.missile_count;
    for (int i = 0; i < VIPER_MAX_MISSILES && replay.missile_count < REPLAY_MISSILES; ++i) {
        const MissileState* m = &env.missiles[i];
        if (!m->active) continue;
        ReplayMissile* sample = &replay.missile[replay.missile_count++];
        *sample = (ReplayMissile){ned2r(m->pos),(uint8_t)i,m->team,m->owner};
        frame->missile_count++;
        int seen = 0;
        if (prev) for (int q=0;q<prev->missile_count;++q) {
            const ReplayMissile* preceding = &replay.missile[prev->missile_start+q];
            if (preceding->slot == i && preceding->owner == m->owner) { seen=1; break; }
        }
        if (!seen || m->age < .05f) {
            if (m->owner == jets[0]) frame->jet[0].events |= RP_LAUNCH;
            if (m->owner == jets[1]) frame->jet[1].events |= RP_LAUNCH;
        }
    }
    if (frame->jet[0].events & RP_LAUNCH) replay.launches++;
}

static void replay_open(int end) {
    if (!replay.count) return;
    g_state = ST_REPLAY;
    replay.cursor = end ? (float)(replay.count-1) : 0;
    replay.yaw = .64f;
    replay.pitch = .74f;
    replay.zoom = 24500;
    replay.speed = 1;
    replay.playing = !end;
    replay.auto_frame = 1;
    viewer_cursor(1);
    audio_ui_confirm();
}

static void replay_update(float dt) {
    if (IsKeyPressed(KEY_ESCAPE)) { g_state = ST_DEBRIEF; return; }
    if (IsKeyPressed(KEY_R)) { viewer_reset_match(g_mode,g_diff,g_spectate,ST_COUNTDOWN); return; }
    if (IsKeyPressed(KEY_SPACE)) {
        if (!replay.playing && replay.cursor >= replay.count-1) replay.cursor = 0;
        replay.playing ^= 1;
    }
    if (IsKeyPressed(KEY_ONE)) replay.speed = 1;
    if (IsKeyPressed(KEY_TWO)) replay.speed = 2;
    if (IsKeyPressed(KEY_THREE)) replay.speed = 4;
    if (IsKeyPressed(KEY_F)) replay.auto_frame ^= 1;
    if (IsKeyPressed(KEY_LEFT)) { replay.cursor -= 10; replay.playing = 0; }
    if (IsKeyPressed(KEY_RIGHT)) { replay.cursor += 10; replay.playing = 0; }
    if (IsMouseButtonDown(MOUSE_BUTTON_LEFT) && !IsWindowHidden()) {
        Vector2 point = GetMousePosition();
        if (point.y > GetScreenHeight()-66) {
            replay.cursor = (point.x-36)*(replay.count-1)/fmaxf(GetScreenWidth()-72.f,1);
            replay.playing = 0;
        } else {
            Vector2 movement = GetMouseDelta();
            replay.yaw -= movement.x*.006f;
            replay.pitch = vclampf(replay.pitch-movement.y*.006f,.16f,1.42f);
        }
    }
    replay.zoom = vclampf(replay.zoom*expf(-GetMouseWheelMove()*.12f),4500,68000);
    if (replay.playing) replay.cursor += 10*dt*replay.speed;
    replay.cursor = vclampf(replay.cursor,0,(float)(replay.count-1));
    if (replay.cursor >= replay.count-1) replay.playing = 0;
}

static float replay_ground(Vector3 p) {
    return viper_ground_height(&env.world,-p.z,p.x);
}

static void replay_drop(Vector3 p, Color color) {
    Vector3 ground = {p.x,replay_ground(p),p.z};
    DrawLine3D(p,ground,color);
    DrawLine3D(Vector3Add(ground,(Vector3){-95,0,-95}),Vector3Add(ground,(Vector3){95,0,95}),color);
    DrawLine3D(Vector3Add(ground,(Vector3){95,0,-95}),Vector3Add(ground,(Vector3){-95,0,95}),color);
}

static void replay_box(int x,int y,int w,int h,const char* title) {
    Color ice = {154,209,255,220};
    DrawRectangle(x,y,w,h,(Color){4,15,35,218});
    DrawRectangleLines(x,y,w,h,Fade(ice,.66f));
    g_display_face = 1;
    DrawText(title,x+10,y+8,14,ice);
    g_display_face = 0;
}

static void replay_render(void) {
    int W = GetScreenWidth(), H = GetScreenHeight(), index = (int)replay.cursor;
    const ReplayFrame* frame = &replay.frame[index];
    const ReplayFrame* next = index+1 < replay.count ? frame+1 : frame;
    float interpolation = replay.cursor-index;
    Vector3 aircraft[2] = {
        Vector3Lerp(frame->jet[0].position,next->jet[0].position,interpolation),
        Vector3Lerp(frame->jet[1].position,next->jet[1].position,interpolation)
    };
    Color ice={153,214,255,255}, teams[]={{116,224,255,255},{255,103,78,255}};
    Color amber={255,189,91,255};
    Vector3 center = replay.auto_frame ? Vector3Scale(Vector3Add(aircraft[0],aircraft[1]),.5f)
                                       : replay.frame[0].jet[0].position;
    center.y *= .38f;
    float radius = replay.zoom*fmaxf(1,Vector3Distance(aircraft[0],aircraft[1])/20000.f);
    Camera3D camera = {0};
    camera.target = center;
    camera.position = Vector3Add(center,(Vector3){cosf(replay.yaw)*cosf(replay.pitch)*radius,sinf(replay.pitch)*radius,sinf(replay.yaw)*cosf(replay.pitch)*radius});
    camera.up = (Vector3){0,1,0}; camera.fovy = 47; camera.projection = CAMERA_PERSPECTIVE;
    BeginDrawing();
    DrawRectangleGradientV(0,0,W,H,(Color){2,9,24,255},(Color){5,22,51,255});
    rlSetClipPlanes(20,140000);
    BeginMode3D(camera);
    const int grid_step = 450, grid_radius = 39;
    float x0 = floorf(center.x/grid_step)*grid_step, z0 = floorf(center.z/grid_step)*grid_step;
    rlBegin(RL_LINES);
    for (int a=-grid_radius; a<=grid_radius; ++a) {
        for (int b=-grid_radius; b<=grid_radius; ++b) {
            Vector3 p = {x0+a*grid_step,0,z0+b*grid_step};
            p.y = replay_ground(p);
            float peak = vclampf((p.y+350)/3700,0,1);
            float edge = 1.f-.53f*(float)(abs(a)>abs(b)?abs(a):abs(b))/grid_radius;
            rlColor4ub((unsigned char)(18+43*peak),(unsigned char)((70+115*peak)*edge),(unsigned char)((156+90*peak)*edge),255);
            rlVertex3f(p.x-30,p.y,p.z); rlVertex3f(p.x+30,p.y,p.z);
        }
    }
    rlEnd();
    for (int k=1;k<=index;++k) {
        const ReplayFrame* curr=&replay.frame[k];
        const ReplayFrame* last=curr-1;
        for (int side=0;side<2;++side) {
            const ReplayJet* j=&curr->jet[side];
            DrawLine3D(last->jet[side].position,j->position,teams[side]);
            if (j->ref != last->jet[side].ref || j->events) {
                Color event = j->events&RP_KILL ? RED : j->events&RP_LAUNCH ? amber : j->events&RP_FLARE ? RAYWHITE : teams[side];
                DrawCircle3D(j->position,j->events?160.f:65.f,(Vector3){1,0,0},90,event);
                if (j->events&(RP_LAUNCH|RP_KILL)) replay_drop(j->position,Fade(event,.5f));
            }
        }
        if ((k&1) == 0) continue;
        for (int q=0;q<curr->missile_count;++q) {
            const ReplayMissile* m=&replay.missile[curr->missile_start+q];
            for (int p=0;p<last->missile_count;++p) {
                const ReplayMissile* before=&replay.missile[last->missile_start+p];
                if (m->slot==before->slot && m->owner==before->owner) {
                    DrawLine3D(before->position,m->position,m->team?ORANGE:amber);
                    break;
                }
            }
        }
    }
    for (int side=0;side<2;++side) {
        const ReplayJet* j=&frame->jet[side];
        Vector3 f = Vector3Scale((Vector3){j->forward[0],j->forward[1],j->forward[2]},1.f/32767);
        Vector3 up = Vector3Scale((Vector3){j->up[0],j->up[1],j->up[2]},1.f/32767);
        Vector3 right = Vector3CrossProduct(f,up);
        Vector3 nose=Vector3Add(aircraft[side],Vector3Scale(f,420));
        Vector3 tail=Vector3Subtract(aircraft[side],Vector3Scale(f,240));
        DrawLine3D(nose,Vector3Add(tail,Vector3Scale(right,210)),teams[side]);
        DrawLine3D(nose,Vector3Subtract(tail,Vector3Scale(right,210)),teams[side]);
        DrawLine3D(j->position,aircraft[side],teams[side]);
        replay_drop(aircraft[side],Fade(ice,.75f));
    }
    EndMode3D();
    for (int y=3;y<H;y+=4) DrawLine(0,y,W,y,(Color){1,5,13,44});
    DrawRectangleLines(18,18,W-36,H-36,Fade(ice,.76f));
    DrawRectangleLines(W/2-194,H/2-97,388,194,(Color){194,53,59,69});
    replay_box(34,34,252,120,"FLIGHT RECORD");
    DrawText(TextFormat("TIME > %05.1f S",replay.cursor*.1f),45,62,14,ice);
    DrawText(TextFormat("SCENARIO > %s",MODE_NAMES[g_mode]),45,84,14,ice);
    Vector3 p=aircraft[0];
    DrawText(TextFormat("X %+.0f  Y %+.0f",p.x,-p.z),45,106,14,ice);
    DrawText(TextFormat("ALT %.0f M   MACH %.2f",p.y,frame->jet[0].mach),45,128,14,ice);
    replay_box(W-294,34,260,137,"EVALUATION");
    int victory=g_result && (!strcmp(g_result,"VICTORY") || !strcmp(g_result,"BLUE WINS"));
    float surviving_health=replay.frame[replay.count-1].jet[0].health;
    int efficient=replay.launches>0 ? replay.launches<=2 :
                  g_shots>0 && (float)g_hits/g_shots>=.2f;
    const char* rank=victory ? (g_end_t<90 && efficient && surviving_health>=.75f ? "S" : "A") :
                     surviving_health>0 ? "B" : "C";
    DrawText(g_result?rank:"-",W-98,55,44,RAYWHITE);
    DrawText(TextFormat("ENEMY > %s",frame->jet[1].health>0?"ACTIVE":"LOST"),W-283,62,14,ice);
    DrawText(TextFormat("MISSILES > %d",frame->missile_count),W-283,86,14,ice);
    DrawText(TextFormat("PEAK G > %.1f",replay.peak_g),W-283,110,14,ice);
    DrawText(TextFormat("MERGE > %.2f KM",replay.closest*.001f),W-283,134,14,ice);
    int panel_y=H-236;
    replay_box(W-294,panel_y,260,148,"NEURAL INTENT");
    for (int side=0;side<2;++side) {
        const ReplayJet* j=&frame->jet[side];
        const char* ref=j->ref<VIPER_N_REF?REF_NAMES[j->ref]:"HOLD";
        const char* confidence=j->confidence?TextFormat(" %d%%",j->confidence-1):"";
        DrawText(TextFormat("%s  %s%s",side?"RED":"BLUE",ref,confidence),W-283,panel_y+34+side*22,14,teams[side]);
    }
    DrawText("AI DECISION LOG",W-283,panel_y+83,12,ice);
    int lines = 0;
    static const char* weapon_names[] = {"HOLD","AIM-120","AIM-9X","HARM","BOMB","GUN"};
    for (int k=replay.decision_count-1;k>=0 && lines<2;--k) {
        const ReplayDecision* d=&replay.decision[k];
        if (d->tick > replay.cursor*10) continue;
        const ReplayDecision* previous=NULL;
        for (int b=k-1;b>=0;--b)
            if (replay.decision[b].side == d->side) { previous=&replay.decision[b]; break; }
        const char* text=NULL;
        unsigned int probability=0;
        if (d->weapon && (!previous || d->weapon!=previous->weapon)) {
            text=TextFormat("FIRE %s",weapon_names[d->weapon]);
            probability=d->weapon_pct;
        } else if (d->cm>=VCM_FLARE && (!previous || d->cm!=previous->cm)) {
            text="FLARE"; probability=d->cm_pct;
        } else if (!previous || d->ref!=previous->ref) {
            text=REF_NAMES[d->ref]; probability=d->ref_pct;
        }
        if (!text) continue;
        DrawText(TextFormat("%05.1f %s %s %u%%",d->tick*.01f,d->side?"R":"B",text,probability),
                 W-283,panel_y+103+lines*19,12,teams[d->side]);
        ++lines;
    }
    replay_box(34,H-234,218,146,"PLAN VIEW");
    DrawRectangleLines(53,H-196,180,87,(Color){222,72,79,180});
    for (int k=1;k<=index;++k) for (int side=0;side<2;++side) {
        Vector3 a = replay.frame[k-1].jet[side].position,b = replay.frame[k].jet[side].position;
        DrawLine(143+(int)vclampf((a.x-center.x)*.0038f,-89,89),H-153+(int)vclampf((a.z-center.z)*.0038f,-43,43),
                 143+(int)vclampf((b.x-center.x)*.0038f,-89,89),H-153+(int)vclampf((b.z-center.z)*.0038f,-43,43),teams[side]);
    }
    int left=36, width=W-72, y=H-57;
    DrawLine(left,y,left+width,y,ice);
    for (int k=0;k<replay.count;++k) {
        int flags=replay.frame[k].jet[0].events|replay.frame[k].jet[1].events;
        if (!flags && k!=replay.merge_frame) continue;
        Color tick=flags&RP_KILL?RED:flags&RP_LAUNCH?amber:flags&RP_FLARE?RAYWHITE:ice;
        int x=left+k*width/(replay.count>1?replay.count-1:1);
        DrawLine(x,y-7,x,y+6,tick);
    }
    DrawRectangle(left+(int)(replay.cursor*width/fmaxf(1,(float)(replay.count-1)))-2,y-9,5,19,RAYWHITE);
    DrawText(TextFormat("[SPACE] %s   [1/2/3] %.0fX   [F] %s   [R] REMATCH   [ESC] BACK",
                        replay.playing?"PAUSE":"PLAY",replay.speed,replay.auto_frame?"AUTO":"ORBIT"),left,y+15,14,ice);
    EndDrawing();
}
