/* binding.c - zero-copy CPython bridge from numpy buffers to libviper (v2 interface).
 *
 * The caller (viper_puffer.py) allocates the shared contiguous buffers once:
 *   obs  float32 [n, OBS_DIM]    mask uint8 [n, MASK_DIM]    actions int32 [n, 11]    rew float32 [n]
 *   term / trunc uint8 [n]       final_obs, final_mask, final_priv for truncation bootstrap          (n = n_envs * n_agents)
 * Each ViperEnv gets pointers into its slice; step() releases the GIL and fans env slices out to a persistent worker pool. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include "viper_env.h"
#include "viper_alloc.h"
#include "viper_math.h"
#include "viper_dlz_lut.h"
#include "viper_acmi.h"
#include "viper_sim.h"
#include "viper_vmap.h"
#include "viper_live.h"
#include "viper_nn.h"
#include "viper_sam.h"
#include "viper_helo_env.h"

#ifdef _WIN32
#include <windows.h>
typedef CRITICAL_SECTION mtx_t_;
typedef CONDITION_VARIABLE cnd_t_;
typedef HANDLE thr_t_;
#define MTX_INIT(m) InitializeCriticalSection(m)
#define MTX_LOCK(m) EnterCriticalSection(m)
#define MTX_UNLOCK(m) LeaveCriticalSection(m)
#define MTX_DESTROY(m) DeleteCriticalSection(m)
#define CND_INIT(c) InitializeConditionVariable(c)
#define CND_WAIT(c, m) SleepConditionVariableCS(c, m, INFINITE)
#define CND_BCAST(c) WakeAllConditionVariable(c)
#define CND_SIGNAL(c) WakeConditionVariable(c)
#define CND_DESTROY(c) ((void)0)
#define ATOMIC_ADD(p, v) ((int)InterlockedExchangeAdd((volatile LONG*)(p), (LONG)(v)))
#else
#define ATOMIC_ADD(p, v) __atomic_fetch_add((p), (v), __ATOMIC_RELAXED)
#include <pthread.h>
typedef pthread_mutex_t mtx_t_;
typedef pthread_cond_t cnd_t_;
typedef pthread_t thr_t_;
#define MTX_INIT(m) pthread_mutex_init(m, 0)
#define MTX_LOCK(m) pthread_mutex_lock(m)
#define MTX_UNLOCK(m) pthread_mutex_unlock(m)
#define MTX_DESTROY(m) pthread_mutex_destroy(m)
#define CND_INIT(c) pthread_cond_init(c, 0)
#define CND_WAIT(c, m) pthread_cond_wait(c, m)
#define CND_BCAST(c) pthread_cond_broadcast(c)
#define CND_SIGNAL(c) pthread_cond_signal(c)
#define CND_DESTROY(c) pthread_cond_destroy(c)
#endif

typedef struct Pool Pool;
typedef struct {
    int n_envs, n_agents, n_threads;
    ViperEnv* envs;                 /* calloc'd once at create time (never during step) */
    Py_buffer b_obs, b_mask, b_act, b_rew, b_term, b_trunc, b_final_obs, b_final_mask, b_final_priv;
    Pool* pool;
    ViperAcmi acmi; int acmi_env; uint32_t acmi_last;
    ViperBrainPilot* blue_pilot;    /* set_pilots: one C99 brain pilot per env for the agents, NULL = actions from Python */
    ViperBrainPilot* red_pilot;     /* set_pilots: one per env for the red jets (the env's red hook), NULL = scripted */
    int job;                        /* what the worker pool runs: 0 step, 1 brain actions, 2 ground-defence brain actions */
    float* sam_h;                   /* sam_brain_actions: memory [n_envs, VIPER_SAM_AGENTS, hidden] and, per env, the episode */
    uint32_t* sam_ep; float* sam_t; /* count and time it belongs to (a new episode starts with fresh memory) */
} Vec;

static ViperNN* g_sam;              /* load_sam_brain: the ground-defence operator */

typedef struct { int next, end; char pad[56]; } HomeBlock;     /* one cache line each */
typedef struct { Pool* pl; int id; } PoolArg;

struct Pool {
    Vec* v;
    mtx_t_ m; cnd_t_ work, done;
    int n_threads, generation, active, quit;
    thr_t_* th;
    PoolArg* args;
    HomeBlock* home;
};

/* the C99 brain (the shipped pilot, parity-tested against PyTorch) deciding for every agent of env i from its own sensor
 * view, written into the shared action buffer: the same path as the game's viper_brain_hook */
static void brain_env(Vec* v, int i) {
    ViperEnv* e = &v->envs[i];
    for (int a = 0; a < v->n_agents; a++) {
        int32_t* act = e->actions + a * VIPER_ACT_BRANCHES;
        memset(act, 0, sizeof(int32_t) * VIPER_ACT_BRANCHES);
        if (e->jets[a].alive) viper_brain_hook(e, a, act, &v->blue_pilot[i]);
    }
}

/* the ground-defence operator deciding for every site of env i */
static void sam_env(Vec* v, int i) {
    ViperEnv* e = &v->envs[i];
    const size_t n = (size_t)VIPER_SAM_AGENTS * viper_nn_hidden(g_sam);
    float* h = v->sam_h + (size_t)i * n;
    if (e->log.n_episodes != v->sam_ep[i] || e->time_s < v->sam_t[i]) memset(h, 0, n * sizeof(float));
    v->sam_ep[i] = e->log.n_episodes; v->sam_t[i] = e->time_s;
    viper_sam_think(e, g_sam, h);
}

static void step_range_serial(Vec* v, int start, int count) {
    if (v->job == 1) { for (int i = start; i < start + count; i++) brain_env(v, i); return; }
    if (v->job == 2) { for (int i = start; i < start + count; i++) sam_env(v, i); return; }
    for (int i = start; i < start + count; i++) viper_env_step(&v->envs[i]);
}

/* Work distribution over [start, start+count): every thread has a home block of envs, stepped by the same thread each time
 * (an env is large, so keeping it in one core's cache matters more than perfect balance), claimed in chunks with one atomic
 * add so no lock is held while stepping; a thread that finishes early takes chunks from the other blocks. */
static void pool_work(Pool* pl, int id) {
    const int slots = pl->n_threads + 1;
    for (int s = 0; s < slots; s++) {
        HomeBlock* h = &pl->home[(id + s) % slots];
        for (;;) {
            const int lo = ATOMIC_ADD(&h->next, 4);
            if (lo >= h->end) break;
            step_range_serial(pl->v, lo, (lo + 4 > h->end ? h->end : lo + 4) - lo);
        }
    }
}

#ifdef _WIN32
static DWORD WINAPI pool_main(LPVOID p)
#else
static void* pool_main(void* p)
#endif
{
    PoolArg* arg = (PoolArg*)p;
    Pool* pl = arg->pl;
    int seen = 0;
    for (;;) {
        MTX_LOCK(&pl->m);
        while (pl->generation == seen && !pl->quit) CND_WAIT(&pl->work, &pl->m);
        if (pl->quit) { MTX_UNLOCK(&pl->m); break; }
        seen = pl->generation;
        MTX_UNLOCK(&pl->m);
        pool_work(pl, arg->id);
        MTX_LOCK(&pl->m);
        if (--pl->active == 0) CND_SIGNAL(&pl->done);
        MTX_UNLOCK(&pl->m);
    }
#ifdef _WIN32
    return 0;
#else
    return 0;
#endif
}

static Pool* pool_create(Vec* v, int n) {
    Pool* pl = (Pool*)calloc(1, sizeof(Pool));
    pl->v = v; pl->n_threads = n;
    MTX_INIT(&pl->m); CND_INIT(&pl->work); CND_INIT(&pl->done);
    pl->th = (thr_t_*)calloc((size_t)n, sizeof(thr_t_));
    pl->args = (PoolArg*)calloc((size_t)n, sizeof(PoolArg));
    pl->home = (HomeBlock*)calloc((size_t)n + 1, sizeof(HomeBlock));
    for (int i = 0; i < n; i++) {
        pl->args[i].pl = pl; pl->args[i].id = i;
#ifdef _WIN32
        pl->th[i] = CreateThread(0, 0, pool_main, &pl->args[i], 0, 0);
#else
        pthread_create(&pl->th[i], 0, pool_main, &pl->args[i]);
#endif
    }
    return pl;
}

static void pool_run(Pool* pl, int start, int count) {
    MTX_LOCK(&pl->m);
    const int slots = pl->n_threads + 1;
    for (int q = 0; q < slots; q++) {
        pl->home[q].next = start + (int)((long long)count * q / slots);
        pl->home[q].end = start + (int)((long long)count * (q + 1) / slots);
    }
    pl->active = pl->n_threads;
    pl->generation++;
    CND_BCAST(&pl->work);
    MTX_UNLOCK(&pl->m);
    pool_work(pl, pl->n_threads);                     /* the caller works too instead of only waiting */
    MTX_LOCK(&pl->m);
    while (pl->active > 0) CND_WAIT(&pl->done, &pl->m);
    MTX_UNLOCK(&pl->m);
}

static void pool_destroy(Pool* pl) {
    if (!pl) return;
    MTX_LOCK(&pl->m); pl->quit = 1; CND_BCAST(&pl->work); MTX_UNLOCK(&pl->m);
    for (int i = 0; i < pl->n_threads; i++) {
#ifdef _WIN32
        WaitForSingleObject(pl->th[i], INFINITE); CloseHandle(pl->th[i]);
#else
        pthread_join(pl->th[i], 0);
#endif
    }
    free(pl->th); free(pl->args); free(pl->home); MTX_DESTROY(&pl->m); CND_DESTROY(&pl->work); CND_DESTROY(&pl->done); free(pl);
}

/* ---------------------------------------------------------------- Python API */
static void vec_free(Vec* v) {
    if (!v) return;
    viper_acmi_close(&v->acmi);
    pool_destroy(v->pool);
    viper_free64(v->envs); free(v->blue_pilot); free(v->red_pilot); free(v->sam_h); free(v->sam_ep); free(v->sam_t);
    if (v->b_obs.obj) PyBuffer_Release(&v->b_obs);
    if (v->b_act.obj) PyBuffer_Release(&v->b_act);
    if (v->b_rew.obj) PyBuffer_Release(&v->b_rew);
    if (v->b_term.obj) PyBuffer_Release(&v->b_term);
    if (v->b_trunc.obj) PyBuffer_Release(&v->b_trunc);
    if (v->b_final_obs.obj) PyBuffer_Release(&v->b_final_obs);
    if (v->b_final_priv.obj) PyBuffer_Release(&v->b_final_priv);
    if (v->b_mask.obj) PyBuffer_Release(&v->b_mask);
    if (v->b_final_mask.obj) PyBuffer_Release(&v->b_final_mask);
    free(v);
}
static void capsule_destructor(PyObject* cap) { vec_free((Vec*)PyCapsule_GetPointer(cap, "viper.vec")); }

static Vec* get_vec(PyObject* cap) { return (Vec*)PyCapsule_GetPointer(cap, "viper.vec"); }

static int check_buf(Py_buffer* b, const char* name, Py_ssize_t need_bytes, int writable) {
    if (b->len != need_bytes) {
        PyErr_Format(PyExc_ValueError, "%s buffer has %zd bytes, expected %zd", name, b->len, need_bytes);
        return 0;
    }
    if (writable && b->readonly) { PyErr_Format(PyExc_ValueError, "%s buffer must be writable", name); return 0; }
    return 1;
}

/* create(n_envs, n_agents, scenario, curriculum, seed, obs, mask, actions, rewards, terminals, truncations,
 *        final_obs, final_mask, final_privileged, n_threads) */
static PyObject* py_create(PyObject* self, PyObject* args) {
    int n_envs, n_agents, scenario, curriculum, n_threads; unsigned int seed;
    PyObject* o[9];
    if (!PyArg_ParseTuple(args, "iiiiIOOOOOOOOOi", &n_envs, &n_agents, &scenario, &curriculum, &seed,
                          &o[0], &o[1], &o[2], &o[3], &o[4], &o[5], &o[6], &o[7], &o[8], &n_threads)) return 0;
    if (n_envs < 1 || n_agents < 1 || n_agents > 4) { PyErr_SetString(PyExc_ValueError, "bad n_envs/n_agents"); return 0; }
    if (!viper_dlz_loaded()) { PyErr_SetString(PyExc_RuntimeError, "load_dlz() must succeed before create()"); return 0; }
    Vec* v = (Vec*)calloc(1, sizeof(Vec));
    v->n_envs = n_envs; v->n_agents = n_agents; v->n_threads = n_threads;
    size_t na = (size_t)n_envs * (size_t)n_agents;
    Py_buffer* bufs[9] = { &v->b_obs, &v->b_mask, &v->b_act, &v->b_rew, &v->b_term, &v->b_trunc, &v->b_final_obs, &v->b_final_mask, &v->b_final_priv };
    const char* names[9] = { "observations", "masks", "actions", "rewards", "terminals", "truncations", "final observations", "final masks", "final privileged state" };
    const size_t bytes[9] = { na * VIPER_OBS_DIM * sizeof(float), na * VIPER_MASK_DIM, na * VIPER_ACT_BRANCHES * sizeof(int32_t), na * sizeof(float), na, na,
                              na * VIPER_OBS_DIM * sizeof(float), na * VIPER_MASK_DIM, na * VIPER_PRIV_DIM * sizeof(float) };
    for (int k = 0; k < 9; k++) {
        if (PyObject_GetBuffer(o[k], bufs[k], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) { vec_free(v); return 0; }
        if (!check_buf(bufs[k], names[k], (Py_ssize_t)bytes[k], 1)) { vec_free(v); return 0; }
    }
    v->envs = (ViperEnv*)viper_calloc64((size_t)n_envs, sizeof(ViperEnv));
    if (!v->envs) { vec_free(v); return PyErr_NoMemory(); }
    for (int i = 0; i < n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        size_t at = (size_t)i * n_agents;
        e->observations = (float*)v->b_obs.buf + at * VIPER_OBS_DIM;
        e->masks = (unsigned char*)v->b_mask.buf + at * VIPER_MASK_DIM;
        e->final_observations = (float*)v->b_final_obs.buf + at * VIPER_OBS_DIM;
        e->final_masks = (unsigned char*)v->b_final_mask.buf + at * VIPER_MASK_DIM;
        e->final_privileged = (float*)v->b_final_priv.buf + at * VIPER_PRIV_DIM;
        e->actions = (int32_t*)v->b_act.buf + at * VIPER_ACT_BRANCHES;
        e->rewards = (float*)v->b_rew.buf + at;
        e->terminals = (unsigned char*)v->b_term.buf + at;
        e->truncations = (unsigned char*)v->b_trunc.buf + at;
        viper_env_init(e, seed * 2654435761u + (unsigned)i * 40503u + 1u, n_agents, scenario, curriculum);   /* staggers tick */
        viper_env_write_obs(e);
    }
    if (n_threads > 1) v->pool = pool_create(v, n_threads - 1);   /* the calling thread is the n-th worker */
    return PyCapsule_New(v, "viper.vec", capsule_destructor);
}

/* reset(handle): re-randomise every env and rewrite observations */
static PyObject* py_reset(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) { viper_env_reset(&v->envs[i]); viper_env_write_obs(&v->envs[i]); }
    memset(v->b_rew.buf, 0, (size_t)v->b_rew.len);
    memset(v->b_term.buf, 0, (size_t)v->b_term.len);
    memset(v->b_trunc.buf, 0, (size_t)v->b_trunc.len);
    Py_RETURN_NONE;
}

/* step(handle, start=0, count=-1): steps envs [start, start+count) with the GIL released */
static PyObject* py_step(PyObject* self, PyObject* args) {
    PyObject* cap; int start = 0, count = -1;
    if (!PyArg_ParseTuple(args, "O|ii", &cap, &start, &count)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (count < 0) count = v->n_envs - start;
    if (start < 0 || start + count > v->n_envs) { PyErr_SetString(PyExc_ValueError, "env range out of bounds"); return 0; }
    Py_BEGIN_ALLOW_THREADS
    if (v->pool && count > 1) pool_run(v->pool, start, count);
    else step_range_serial(v, start, count);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

/* log(handle) -> dict of cumulative counters, then they keep accumulating */
static PyObject* py_log(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    double ep = 0, ok = 0, cr = 0, len = 0;
    for (int i = 0; i < v->n_envs; i++) {
        ep += v->envs[i].log.n_episodes; ok += v->envs[i].log.n_success; cr += v->envs[i].log.n_crash;
    }
    (void)len;
    return Py_BuildValue("{s:d,s:d,s:d}", "episodes", ep, "successes", ok, "crashes", cr);
}

/* ticks(handle) -> list of per-env tick counters (for staggering checks) */
static PyObject* py_ticks(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    PyObject* l = PyList_New(v->n_envs);
    for (int i = 0; i < v->n_envs; i++) PyList_SET_ITEM(l, i, PyLong_FromUnsignedLong(v->envs[i].tick));
    return l;
}

/* privileged(handle, out) : fills float32 [n_envs*n_agents, PRIV_DIM] critic-only state */
static PyObject* py_privileged(PyObject* self, PyObject* args) {
    PyObject *cap, *out; if (!PyArg_ParseTuple(args, "OO", &cap, &out)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer b;
    if (PyObject_GetBuffer(out, &b, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return 0;
    size_t need = (size_t)v->n_envs * v->n_agents * VIPER_PRIV_DIM * sizeof(float);
    if ((size_t)b.len != need) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad privileged buffer size"); return 0; }
    float* o = (float*)b.buf;
    for (int i = 0; i < v->n_envs; i++)
        for (int a = 0; a < v->n_agents; a++) viper_env_privileged(&v->envs[i], a, o + ((size_t)i * v->n_agents + a) * VIPER_PRIV_DIM);
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

/* autopilot_actions(handle, out): BC teacher actions for every agent -> int32 [n_envs*n_agents, 7] */
static PyObject* py_autopilot(PyObject* self, PyObject* args) {
    PyObject *cap, *out; if (!PyArg_ParseTuple(args, "OO", &cap, &out)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer b;
    if (PyObject_GetBuffer(out, &b, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return 0;
    size_t need = (size_t)v->n_envs * v->n_agents * VIPER_ACT_BRANCHES * sizeof(int32_t);
    if ((size_t)b.len != need) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad action buffer size"); return 0; }
    int32_t* o = (int32_t*)b.buf;
    for (int i = 0; i < v->n_envs; i++)
        for (int a = 0; a < v->n_agents; a++)
            viper_autopilot_action(&v->envs[i], a, o + ((size_t)i * v->n_agents + a) * VIPER_ACT_BRANCHES);
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

static PyObject* py_close(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    pool_destroy(v->pool); v->pool = 0;
    Py_RETURN_NONE;
}


/* set_curriculum(handle, level) : applies from each env's next reset */
static PyObject* py_set_curriculum(PyObject* self, PyObject* args) {
    PyObject* cap; int lvl; if (!PyArg_ParseTuple(args, "Oi", &cap, &lvl)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].curriculum_level = (uint8_t)lvl;
    Py_RETURN_NONE;
}

/* acmi_start(handle, env_idx, path, title) : record one env to a Tacview .acmi until its episode ends */
static PyObject* py_acmi_start(PyObject* self, PyObject* args) {
    PyObject* cap; int idx; const char* path; const char* title = "VIPER";
    if (!PyArg_ParseTuple(args, "Ois|s", &cap, &idx, &path, &title)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (idx < 0 || idx >= v->n_envs) { PyErr_SetString(PyExc_ValueError, "bad env index"); return 0; }
    viper_acmi_close(&v->acmi);
    if (!viper_acmi_open(&v->acmi, path, title, 36.2, -115.0)) { PyErr_SetString(PyExc_OSError, "cannot open acmi"); return 0; }
    v->acmi_env = idx; v->acmi_last = 0;
    Py_RETURN_NONE;
}

/* acmi_record(handle) -> True while recording; call after every step */
static PyObject* py_acmi_record(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (!v->acmi.fp) Py_RETURN_FALSE;
    ViperEnv* e = &v->envs[v->acmi_env];
    if (e->tick < v->acmi_last || e->tick == 0) { viper_acmi_close(&v->acmi); Py_RETURN_FALSE; }   /* auto-reset happened */
    v->acmi_last = e->tick;
    viper_acmi_time(&v->acmi, (double)e->time_s);
    for (int i = 0; i < e->n_jets; i++)
        viper_acmi_jet(&v->acmi, 0x100 + i, i < e->n_agents ? "F-16C Agent" : "F-16C Red", &e->jets[i], e->jets[i].team == 0);
    for (int k = 0; k < e->n_traffic; k++)
        if (e->traffic[k].active) viper_acmi_point(&v->acmi, 0x200 + k, "Traffic", "Air+FixedWing", e->traffic[k].rb.pos, 1);
    for (int s = 0; s < VIPER_MAX_SAMS; s++)
        if (e->sams[s].alive) viper_acmi_point(&v->acmi, 0x300 + s, "SAM", "Ground+AntiAircraft+Static", e->sams[s].pos, 0);
    for (int g = 0; g < VIPER_MAX_GROUND; g++)
        if (e->ground[g].alive) viper_acmi_point(&v->acmi, 0x400 + g, "Unit", "Ground+Vehicle", e->ground[g].pos, e->ground[g].type == GU_FRIENDLY_TROOPS);
    for (int m = 0; m < VIPER_MAX_MISSILES; m++)
        if (e->missiles[m].active) viper_acmi_point(&v->acmi, 0x500 + m, "Missile", "Weapon+Missile", e->missiles[m].pos, e->missiles[m].team == 0);
    Py_RETURN_TRUE;
}

static PyObject* py_acmi_stop(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    viper_acmi_close(&v->acmi);
    Py_RETURN_NONE;
}

/* set_red(handle, external, profile) : external=1 -> red jets are driven by red_actions; profile applies from next reset */
static PyObject* py_set_red(PyObject* self, PyObject* args) {
    PyObject* cap; int ext, prof; if (!PyArg_ParseTuple(args, "Oii", &cap, &ext, &prof)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) { v->envs[i].red_external = (uint8_t)ext; v->envs[i].red_profile = (uint8_t)prof; }
    Py_RETURN_NONE;
}

/* set_red_envs(handle, mask uint8[n_envs], profiles uint8[n_envs]) : per-env external flag + exploiter profile */
static PyObject* py_set_red_envs(PyObject* self, PyObject* args) {
    PyObject *cap, *m, *pr; if (!PyArg_ParseTuple(args, "OOO", &cap, &m, &pr)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer bm, bp;
    if (PyObject_GetBuffer(m, &bm, PyBUF_C_CONTIGUOUS) < 0) return 0;
    if (PyObject_GetBuffer(pr, &bp, PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&bm); return 0; }
    if (bm.len != v->n_envs || bp.len != v->n_envs) { PyBuffer_Release(&bm); PyBuffer_Release(&bp); PyErr_SetString(PyExc_ValueError, "bad mask size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) { v->envs[i].red_external = ((unsigned char*)bm.buf)[i]; v->envs[i].red_profile = ((unsigned char*)bp.buf)[i]; }
    PyBuffer_Release(&bm); PyBuffer_Release(&bp);
    Py_RETURN_NONE;
}

/* red_obs(handle, obs float32[n_envs,4,OBS_DIM], mask uint8[n_envs,4,MASK_DIM], valid uint8[n_envs,4]) */
static PyObject* py_red_obs(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer bo, bm, bv;
    if (!PyArg_ParseTuple(args, "Ow*w*w*", &cap, &bo, &bm, &bv)) return 0;
    Vec* v = get_vec(cap);
    if (!v || (size_t)bo.len != (size_t)v->n_envs * 4 * VIPER_OBS_DIM * sizeof(float) || (size_t)bm.len != (size_t)v->n_envs * 4 * VIPER_MASK_DIM || (size_t)bv.len != (size_t)v->n_envs * 4) {
        PyBuffer_Release(&bo); PyBuffer_Release(&bm); PyBuffer_Release(&bv); PyErr_SetString(PyExc_ValueError, "bad red buffer size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        for (int k = 0; k < 4; k++) {
            int j = e->n_agents + k;
            float* o = (float*)bo.buf + ((size_t)i * 4 + k) * VIPER_OBS_DIM;
            unsigned char* m = (unsigned char*)bm.buf + ((size_t)i * 4 + k) * VIPER_MASK_DIM;
            unsigned char* vl = (unsigned char*)bv.buf + (size_t)i * 4 + k;
            if (j < e->n_jets && e->jets[j].team == 1) { viper_env_write_obs_agent(e, j, 0, o, m); *vl = e->jets[j].alive; }
            else { memset(o, 0, VIPER_OBS_DIM * sizeof(float)); memset(m, 0, VIPER_MASK_DIM); *vl = 0; }
        }
    }
    PyBuffer_Release(&bo); PyBuffer_Release(&bm); PyBuffer_Release(&bv);
    Py_RETURN_NONE;
}

/* set_red_actions(handle, act int32[n_envs,4,11]) */
static PyObject* py_set_red_actions(PyObject* self, PyObject* args) {
    PyObject *cap, *act; if (!PyArg_ParseTuple(args, "OO", &cap, &act)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer ba;
    if (PyObject_GetBuffer(act, &ba, PyBUF_C_CONTIGUOUS) < 0) return 0;
    if ((size_t)ba.len != (size_t)v->n_envs * 4 * VIPER_ACT_BRANCHES * sizeof(int32_t)) { PyBuffer_Release(&ba); PyErr_SetString(PyExc_ValueError, "bad red action size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        for (int k = 0; k < 4; k++) {
            int j = e->n_agents + k;
            if (j < VIPER_MAX_JETS) memcpy(&e->red_actions[j * VIPER_ACT_BRANCHES], (int32_t*)ba.buf + ((size_t)i * 4 + k) * VIPER_ACT_BRANCHES, VIPER_ACT_BRANCHES * sizeof(int32_t));
        }
    }
    PyBuffer_Release(&ba);
    Py_RETURN_NONE;
}

static PyObject* py_last_crash(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    PyObject* l = PyList_New(v->n_envs);
    for (int i = 0; i < v->n_envs; i++) PyList_SET_ITEM(l, i, Py_BuildValue("(iff)", v->envs[i].log.last_crash, v->envs[i].log.last_x, v->envs[i].log.last_agl));
    return l;
}

static PyObject* py_build_id(PyObject* self, PyObject* args) { return PyUnicode_FromString(__DATE__ " " __TIME__); }

static PyObject* py_set_substeps(PyObject* self, PyObject* args) {
    PyObject* cap; int n; if (!PyArg_ParseTuple(args, "Oi", &cap, &n)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].substeps = (uint8_t)n;
    Py_RETURN_NONE;
}


/* set_dr_scale(handle, x, reset=0): continuous domain-randomisation scale (0 = exact flat legacy world, 1 = full DR); applies from the next episode,
   or immediately when reset=1 */
static PyObject* py_set_dr_scale(PyObject* self, PyObject* args) {
    PyObject* cap; double x; int rst = 0; if (!PyArg_ParseTuple(args, "Od|i", &cap, &x, &rst)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) {
        v->envs[i].dr_scale = (float)x;
        if (rst) { viper_env_reset(&v->envs[i]); viper_env_write_obs(&v->envs[i]); v->envs[i].tick = 0; }
    }
    Py_RETURN_NONE;
}


/* terrain_query(slot, x0, y0, scale, q[n,8] float32, out[n,2] float32): per row height at (hx,hy) and terrain line-of-sight a->b (1 = clear).
   Row layout q = (ax,ay,az, bx,by,bz, hx,hy) in NED metres. Used by the CPU-vs-GPU terrain/LOS equivalence test. */
static PyObject* py_terrain_query(PyObject* self, PyObject* args) {
    int slot; double x0, y0, sc; Py_buffer qb, ob;
    if (!PyArg_ParseTuple(args, "idddw*w*", &slot, &x0, &y0, &sc, &qb, &ob)) return 0;
    { static int ready = 0; if (!ready) { viper_terrain_pool_init(); ready = 1; } }
    ViperWorld w; viper_world_default(&w);
    w.terrain_id = slot; w.hm_n = VIPER_TERRAIN_N; w.hm_cell = 2000.0f; w.hm_x0 = (float)x0; w.hm_y0 = (float)y0; w.hm_scale = (float)sc;
    int n = (int)(qb.len / (8 * sizeof(float)));
    const float* q = (const float*)qb.buf; float* o = (float*)ob.buf;
    for (int i = 0; i < n; i++, q += 8, o += 2) {
        o[0] = viper_ground_height(&w, q[6], q[7]);
        o[1] = (float)viper_los_clear(&w, v3(q[0], q[1], q[2]), v3(q[3], q[4], q[5]));
    }
    PyBuffer_Release(&qb); PyBuffer_Release(&ob);
    Py_RETURN_NONE;
}

/* load_dlz(path) -> bool */
static PyObject* py_load_dlz(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    if (viper_dlz_load(path)) Py_RETURN_TRUE;
    Py_RETURN_FALSE;
}

/* set_config(handle, frame, obs_mode, commit_head, radar_head, crank_refs, smooth_tau, reward_tau) : applies immediately */
static PyObject* py_set_config(PyObject* self, PyObject* args) {
    PyObject* cap; int frame, mode, commit, radar, crank; double st, rt;
    if (!PyArg_ParseTuple(args, "Oiiiiidd", &cap, &frame, &mode, &commit, &radar, &crank, &st, &rt)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        e->frame_cfg = (uint8_t)frame; e->obs_mode = (uint8_t)mode; e->commit_head = (uint8_t)commit; e->radar_head = (uint8_t)radar;
        e->crank_refs = (uint8_t)crank; e->smooth_tau = (float)st; e->reward_gamma_tau = (float)rt;
        viper_env_write_obs(e);
    }
    Py_RETURN_NONE;
}

/* set_noise(handle, wind, mass, pos_per_km, vel, gimbal_drop, latency): sensor / track error hooks (zero until Ablation 4) */
static PyObject* py_set_noise(PyObject* self, PyObject* args) {
    PyObject* cap; double w, m, p, vn, g; int lat;
    if (!PyArg_ParseTuple(args, "Odddddi", &cap, &w, &m, &p, &vn, &g, &lat)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) {
        FccNoise* n = &v->envs[i].noise;
        n->wind_err = (float)w; n->mass_err = (float)m; n->pos_per_km = (float)p; n->vel_noise = (float)vn; n->gimbal_drop = (float)g; n->latency = (uint8_t)lat;
    }
    Py_RETURN_NONE;
}

/* metrics(handle, out float32[n_envs, METRICS]) : episode metrics of each env's last finished episode */
static PyObject* py_metrics(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Ow*", &cap, &b)) return 0;
    Vec* v = get_vec(cap);
    if (!v || (size_t)b.len != (size_t)v->n_envs * VIPER_METRICS * sizeof(float)) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad metrics buffer size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) viper_env_metrics(&v->envs[i], (float*)b.buf + (size_t)i * VIPER_METRICS);
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

/* set_episodes(handle, seeds uint32[n], level) : give each env a seed and restart it now (common-random-number evaluation) */
static PyObject* py_set_episodes(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; int level; if (!PyArg_ParseTuple(args, "Oy*i", &cap, &b, &level)) return 0;
    Vec* v = get_vec(cap);
    if (!v || (size_t)b.len != (size_t)v->n_envs * 4) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad seed buffer size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        e->next_episode_seed = ((const uint32_t*)b.buf)[i]; e->next_episode_level = (uint8_t)level;
        viper_env_reset(e); viper_env_write_obs(e);
        if (v->blue_pilot) memset(v->blue_pilot[i].seen, 0, sizeof v->blue_pilot[i].seen);   /* new episode: fresh memory */
        if (v->red_pilot) memset(v->red_pilot[i].seen, 0, sizeof v->red_pilot[i].seen);
        if (v->sam_t) v->sam_t[i] = 1.0e30f;                                        /* likewise the site operators */
    }
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- the C99 brain as a pilot (uncertainty sweeps, evaluation) */
static ViperNN* g_brain;

/* load_brain(path) -> bool: the exported pilot weights (train/checkpoints/final/viper_pilot.bin) for set_pilots */
static PyObject* py_load_brain(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    ViperNN* nn = viper_nn_load(path);
    if (!nn) Py_RETURN_FALSE;
    if (g_brain) viper_nn_free(g_brain);
    g_brain = nn;
    Py_RETURN_TRUE;
}

/* set_pilots(handle, blue, red, script_modes): blue 1 = brain_actions() flies the agents with the brain; red 1 = the red jets
 * fly the brain (the env's red hook) instead of the scripted tactician.  script_modes: bit per intent mode handed to the
 * scripted tactician instead (the game ships 1 << MODE_CAS; 0 = the brain flies everything). */
static PyObject* py_set_pilots(PyObject* self, PyObject* args) {
    PyObject* cap; int blue, red; unsigned int modes;
    if (!PyArg_ParseTuple(args, "OppI", &cap, &blue, &red, &modes)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if ((blue || red) && !g_brain) { PyErr_SetString(PyExc_RuntimeError, "load_brain first"); return 0; }
    free(v->blue_pilot); free(v->red_pilot); v->blue_pilot = v->red_pilot = 0;
    if (blue) v->blue_pilot = (ViperBrainPilot*)calloc((size_t)v->n_envs, sizeof(ViperBrainPilot));
    if (red) v->red_pilot = (ViperBrainPilot*)calloc((size_t)v->n_envs, sizeof(ViperBrainPilot));
    if ((blue && !v->blue_pilot) || (red && !v->red_pilot)) return PyErr_NoMemory();
    for (int i = 0; i < v->n_envs; i++) {
        if (blue) { viper_brain_pilot_init(&v->blue_pilot[i], g_brain); v->blue_pilot[i].script_modes = modes; }
        if (red) { viper_brain_pilot_init(&v->red_pilot[i], g_brain); v->red_pilot[i].script_modes = modes; }
        viper_set_red_hook(&v->envs[i], red ? viper_brain_hook : NULL, red ? &v->red_pilot[i] : NULL);
    }
    Py_RETURN_NONE;
}

/* brain_actions(handle): the brain's decision for every agent, written into the action buffer (then call step) */
static PyObject* py_brain_actions(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (!v->blue_pilot) { PyErr_SetString(PyExc_RuntimeError, "set_pilots(blue=1) first"); return 0; }
    Py_BEGIN_ALLOW_THREADS
    v->job = 1;
    if (v->pool && v->n_envs > 1) pool_run(v->pool, 0, v->n_envs);
    else step_range_serial(v, 0, v->n_envs);
    v->job = 0;
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- ground-defence operators (viper_sam.h)
 * Every array is [n_envs, VIPER_SAM_AGENTS, ...]: one row per site slot, whether or not the episode uses it. */
#define SAM_ROWS(v) ((size_t)(v)->n_envs * VIPER_SAM_AGENTS)
static int sam_buf(const Py_buffer* b, size_t need) {
    if ((size_t)b->len == need) return 1;
    PyErr_Format(PyExc_ValueError, "ground-defence buffer has %zd bytes, expected %zu", b->len, need);
    return 0;
}

/* set_sam_external(handle, on): the sites' actions come from set_sam_actions / sam_brain_actions instead of the built-in
 * logic; the held actions restart as "search, no target" */
static PyObject* py_set_sam_external(PyObject* self, PyObject* args) {
    PyObject* cap; int on; if (!PyArg_ParseTuple(args, "Op", &cap, &on)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) {
        v->envs[i].sam_external = (uint8_t)on; viper_sam_reset_actions(&v->envs[i]);
        memset(v->envs[i].sam_rew, 0, sizeof v->envs[i].sam_rew);
    }
    Py_RETURN_NONE;
}

/* set_defended_strike(handle, sites, harms): from the next reset, 1 to `sites` sites defend the convoy of every
 * ground-attack episode, and each attacking aircraft also carries `harms` anti-radiation missiles (0, 0 = off) */
static PyObject* py_set_defended_strike(PyObject* self, PyObject* args) {
    PyObject* cap; int sites, harms; if (!PyArg_ParseTuple(args, "Oii", &cap, &sites, &harms)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (sites < 0 || sites > VIPER_MAX_SAMS || harms < 0 || harms > 4) { PyErr_SetString(PyExc_ValueError, "sites 0..6, harms 0..4"); return 0; }
    for (int i = 0; i < v->n_envs; i++) { v->envs[i].def_sites = (uint8_t)sites; v->envs[i].def_harms = (uint8_t)harms; }
    Py_RETURN_NONE;
}

/* set_sam_optics(handle, range_m): the sites' passive electro-optical tracker (0 = none); applies at once */
static PyObject* py_set_sam_optics(PyObject* self, PyObject* args) {
    PyObject* cap; float r; if (!PyArg_ParseTuple(args, "Of", &cap, &r)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].sam_eo_m = r;
    Py_RETURN_NONE;
}

/* sam_obs(handle, obs float32[.., VIPER_SAM_OBS_DIM], mask uint8[.., VIPER_SAM_MASK_DIM]) */
static PyObject* py_sam_obs(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer bo, bm; if (!PyArg_ParseTuple(args, "Ow*w*", &cap, &bo, &bm)) return 0;
    Vec* v = get_vec(cap);
    const int ok = v && sam_buf(&bo, SAM_ROWS(v) * VIPER_SAM_OBS_DIM * sizeof(float)) && sam_buf(&bm, SAM_ROWS(v) * VIPER_SAM_MASK_DIM);
    if (ok)
        for (int i = 0; i < v->n_envs; i++)
            for (int s = 0; s < VIPER_SAM_AGENTS; s++) {
                const size_t r = (size_t)i * VIPER_SAM_AGENTS + s;
                viper_sam_write_obs(&v->envs[i], s, (float*)bo.buf + r * VIPER_SAM_OBS_DIM, (unsigned char*)bm.buf + r * VIPER_SAM_MASK_DIM);
            }
    PyBuffer_Release(&bo); PyBuffer_Release(&bm);
    if (!ok) return 0;
    Py_RETURN_NONE;
}

/* sam_teacher(handle, out int32[.., 4]) : what the scripted doctrine would do, in the same actions */
static PyObject* py_sam_teacher(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Ow*", &cap, &b)) return 0;
    Vec* v = get_vec(cap);
    const int ok = v && sam_buf(&b, SAM_ROWS(v) * VIPER_SAM_BRANCHES * sizeof(int32_t));
    if (ok)
        for (int i = 0; i < v->n_envs; i++)
            for (int s = 0; s < VIPER_SAM_AGENTS; s++)
                viper_sam_script_action(&v->envs[i], s, (int32_t*)b.buf + ((size_t)i * VIPER_SAM_AGENTS + s) * VIPER_SAM_BRANCHES);
    PyBuffer_Release(&b);
    if (!ok) return 0;
    Py_RETURN_NONE;
}

/* set_sam_actions(handle, act int32[.., 4]) : held until the next call (a launch or shutdown order is used up once) */
static PyObject* py_set_sam_actions(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Oy*", &cap, &b)) return 0;
    Vec* v = get_vec(cap);
    const int ok = v && sam_buf(&b, SAM_ROWS(v) * VIPER_SAM_BRANCHES * sizeof(int32_t));
    if (ok)
        for (int i = 0; i < v->n_envs; i++)
            for (int s = 0; s < VIPER_SAM_AGENTS; s++)
                viper_sam_set_action(&v->envs[i], s, (const int32_t*)b.buf + ((size_t)i * VIPER_SAM_AGENTS + s) * VIPER_SAM_BRANCHES);
    PyBuffer_Release(&b);
    if (!ok) return 0;
    Py_RETURN_NONE;
}

/* sam_rewards(handle, out float32[n_envs, VIPER_SAM_AGENTS]) : each site's reward since the last call */
static PyObject* py_sam_rewards(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Ow*", &cap, &b)) return 0;
    Vec* v = get_vec(cap);
    const int ok = v && sam_buf(&b, SAM_ROWS(v) * sizeof(float));
    if (ok)
        for (int i = 0; i < v->n_envs; i++) {
            memcpy((float*)b.buf + (size_t)i * VIPER_SAM_AGENTS, v->envs[i].sam_rew, VIPER_SAM_AGENTS * sizeof(float));
            memset(v->envs[i].sam_rew, 0, sizeof v->envs[i].sam_rew);
        }
    PyBuffer_Release(&b);
    if (!ok) return 0;
    Py_RETURN_NONE;
}

/* load_sam_brain(path) -> bool: an exported operator (sam_ew.bin) for sam_brain_actions */
static PyObject* py_load_sam_brain(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    ViperNN* nn = viper_nn_load(path);
    if (!nn) Py_RETURN_FALSE;
    if (!viper_nn_is_sam(nn)) { viper_nn_free(nn); Py_RETURN_FALSE; }
    if (g_sam) viper_nn_free(g_sam);
    g_sam = nn;
    Py_RETURN_TRUE;
}

/* sam_brain_actions(handle, out int32[.., 4] or None): every living site decides with the loaded operator (call once per
 * second of simulated time, with set_sam_external on); the held actions are also copied to out */
static PyObject* py_sam_brain_actions(PyObject* self, PyObject* args) {
    PyObject *cap, *out = Py_None; if (!PyArg_ParseTuple(args, "O|O", &cap, &out)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (!g_sam) { PyErr_SetString(PyExc_RuntimeError, "load_sam_brain first"); return 0; }
    static int hidden;                                  /* of the brain the memory was sized for */
    if (!v->sam_h || hidden != viper_nn_hidden(g_sam)) {
        hidden = viper_nn_hidden(g_sam);
        free(v->sam_h); free(v->sam_ep); free(v->sam_t);
        v->sam_h = (float*)calloc(SAM_ROWS(v) * (size_t)hidden, sizeof(float));
        v->sam_ep = (uint32_t*)calloc((size_t)v->n_envs, sizeof(uint32_t));
        v->sam_t = (float*)calloc((size_t)v->n_envs, sizeof(float));
        if (!v->sam_h || !v->sam_ep || !v->sam_t) return PyErr_NoMemory();
    }
    Py_BEGIN_ALLOW_THREADS
    v->job = 2;
    if (v->pool && v->n_envs > 1) pool_run(v->pool, 0, v->n_envs);
    else step_range_serial(v, 0, v->n_envs);
    v->job = 0;
    Py_END_ALLOW_THREADS
    if (out != Py_None) {
        Py_buffer b;
        if (PyObject_GetBuffer(out, &b, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return 0;
        const int ok = sam_buf(&b, SAM_ROWS(v) * VIPER_SAM_BRANCHES * sizeof(int32_t));
        if (ok)
            for (int i = 0; i < v->n_envs; i++)
                memcpy((int32_t*)b.buf + (size_t)i * VIPER_SAM_AGENTS * VIPER_SAM_BRANCHES, v->envs[i].sam_act,
                       VIPER_SAM_AGENTS * VIPER_SAM_BRANCHES * sizeof(int32_t));
        PyBuffer_Release(&b);
        if (!ok) return 0;
    }
    Py_RETURN_NONE;
}

/* ---------------------------------------------------------------- the helicopter mission (viper_helo_env.h): its own handle */
typedef struct {
    int n;
    ViperHeloEnv* envs;
    Py_buffer b_obs, b_mask, b_act, b_rew, b_term, b_trunc;
    float* h; uint32_t* ep;                 /* helo_brain_actions: memory [n, hidden] and the episode it belongs to */
} Helos;
static ViperNN* g_helo;                     /* load_helo_brain */
#define HELO_RESULT_N 11

static void helos_free(PyObject* cap) {
    Helos* v = (Helos*)PyCapsule_GetPointer(cap, "viper.helo");
    if (!v) return;
    viper_free64(v->envs); free(v->h); free(v->ep);
    Py_buffer* b[6] = { &v->b_obs, &v->b_mask, &v->b_act, &v->b_rew, &v->b_term, &v->b_trunc };
    for (int k = 0; k < 6; k++) if (b[k]->obj) PyBuffer_Release(b[k]);
    free(v);
}
static Helos* get_helos(PyObject* cap) { return (Helos*)PyCapsule_GetPointer(cap, "viper.helo"); }

/* helo_create(n, level, island, seed, obs, masks, actions, rewards, terminals, truncations); island needs load_vmap */
static PyObject* py_helo_create(PyObject* self, PyObject* args) {
    int n, level, island; unsigned seed; PyObject* o[6];
    if (!PyArg_ParseTuple(args, "iipIOOOOOO", &n, &level, &island, &seed, &o[0], &o[1], &o[2], &o[3], &o[4], &o[5])) return 0;
    if (n < 1 || level < 0 || level > 3) { PyErr_SetString(PyExc_ValueError, "bad helicopter env count or level"); return 0; }
    if (island && !viper_vmap()) { PyErr_SetString(PyExc_RuntimeError, "load_vmap first"); return 0; }
    Helos* v = (Helos*)calloc(1, sizeof(Helos));
    v->n = n;
    PyObject* cap = PyCapsule_New(v, "viper.helo", helos_free);
    Py_buffer* b[6] = { &v->b_obs, &v->b_mask, &v->b_act, &v->b_rew, &v->b_term, &v->b_trunc };
    const size_t need[6] = { (size_t)n * VIPER_HELO_OBS_DIM * sizeof(float), (size_t)n * VIPER_HELO_MASK_DIM,
                             (size_t)n * VIPER_HELO_BRANCHES * sizeof(int32_t), (size_t)n * sizeof(float), (size_t)n, (size_t)n };
    for (int k = 0; k < 6; k++) {
        if (PyObject_GetBuffer(o[k], b[k], PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) { Py_DECREF(cap); return 0; }
        if ((size_t)b[k]->len != need[k]) { Py_DECREF(cap); PyErr_SetString(PyExc_ValueError, "bad helicopter buffer size"); return 0; }
    }
    v->envs = (ViperHeloEnv*)viper_calloc64((size_t)n, sizeof(ViperHeloEnv));
    if (!v->envs) { Py_DECREF(cap); return PyErr_NoMemory(); }
    for (int i = 0; i < n; i++) {
        ViperHeloEnv* e = &v->envs[i];
        e->observations = (float*)v->b_obs.buf + (size_t)i * VIPER_HELO_OBS_DIM;
        e->masks = (unsigned char*)v->b_mask.buf + (size_t)i * VIPER_HELO_MASK_DIM;
        e->actions = (int32_t*)v->b_act.buf + (size_t)i * VIPER_HELO_BRANCHES;
        e->rewards = (float*)v->b_rew.buf + i;
        e->terminals = (unsigned char*)v->b_term.buf + i;
        e->truncations = (unsigned char*)v->b_trunc.buf + i;
        viper_helo_env_init(e, seed * 2654435761u + (unsigned)i * 40503u + 1u, level, island);
    }
    return cap;
}

/* helo_set_episodes(handle, seeds uint32[n]): restart every env on its seed */
static PyObject* py_helo_set_episodes(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Oy*", &cap, &b)) return 0;
    Helos* v = get_helos(cap);
    if (!v || (size_t)b.len != (size_t)v->n * 4) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad seed buffer size"); return 0; }
    for (int i = 0; i < v->n; i++) {
        const uint32_t s = ((const uint32_t*)b.buf)[i];
        v->envs[i].rng = s ? s : 1u; v->envs[i].episodes = 0;
        viper_helo_env_reset(&v->envs[i]);
    }
    if (v->ep) memset(v->ep, 0xFF, (size_t)v->n * sizeof(uint32_t));
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

static PyObject* py_helo_step(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Helos* v = get_helos(cap); if (!v) return 0;
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < v->n; i++) viper_helo_env_step(&v->envs[i]);
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

/* helo_script(handle, kind): a scripted baseline's decisions into the action buffer */
static PyObject* py_helo_script(PyObject* self, PyObject* args) {
    PyObject* cap; int kind; if (!PyArg_ParseTuple(args, "Oi", &cap, &kind)) return 0;
    Helos* v = get_helos(cap); if (!v) return 0;
    for (int i = 0; i < v->n; i++) viper_helo_env_script(&v->envs[i], kind, v->envs[i].actions);
    Py_RETURN_NONE;
}

/* helo_results(handle, out float32[n, 11], episodes int32[n]): each env's last finished episode (HeloResult) */
static PyObject* py_helo_results(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b, c; if (!PyArg_ParseTuple(args, "Ow*w*", &cap, &b, &c)) return 0;
    Helos* v = get_helos(cap);
    if (!v || (size_t)b.len != (size_t)v->n * HELO_RESULT_N * sizeof(float) || (size_t)c.len != (size_t)v->n * sizeof(int32_t)) {
        PyBuffer_Release(&b); PyBuffer_Release(&c); PyErr_SetString(PyExc_ValueError, "bad result buffer size"); return 0;
    }
    for (int i = 0; i < v->n; i++) {
        const HeloResult* r = &v->envs[i].last;
        float* o = (float*)b.buf + (size_t)i * HELO_RESULT_N;
        const float row[HELO_RESULT_N] = { r->time_s, r->ret, r->min_range, r->exposed_s, r->end, r->armour, r->teams, r->fired,
                                           r->hits, r->seekers, r->success };
        memcpy(o, row, sizeof row);
        ((int32_t*)c.buf)[i] = (int32_t)v->envs[i].episodes;
    }
    PyBuffer_Release(&b); PyBuffer_Release(&c);
    Py_RETURN_NONE;
}

static PyObject* py_load_helo_brain(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    ViperNN* nn = viper_nn_load(path);
    if (!nn) Py_RETURN_FALSE;
    if (!viper_nn_is_helo(nn)) { viper_nn_free(nn); Py_RETURN_FALSE; }
    if (g_helo) viper_nn_free(g_helo);
    g_helo = nn;
    Py_RETURN_TRUE;
}

/* helo_brain_actions(handle): the loaded brain's greedy decision for every env (fresh memory for a new episode) */
static PyObject* py_helo_brain_actions(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Helos* v = get_helos(cap); if (!v) return 0;
    if (!g_helo) { PyErr_SetString(PyExc_RuntimeError, "load_helo_brain first"); return 0; }
    const size_t H = (size_t)viper_nn_hidden(g_helo);
    if (!v->h) {
        v->h = (float*)calloc((size_t)v->n * VNN_MAX_H, sizeof(float)); v->ep = (uint32_t*)malloc((size_t)v->n * sizeof(uint32_t));
        if (!v->h || !v->ep) return PyErr_NoMemory();
        memset(v->ep, 0xFF, (size_t)v->n * sizeof(uint32_t));
    }
    Py_BEGIN_ALLOW_THREADS
    for (int i = 0; i < v->n; i++) {
        float* h = v->h + (size_t)i * H;
        if (v->envs[i].episodes != v->ep[i]) { memset(h, 0, H * sizeof(float)); v->ep[i] = v->envs[i].episodes; }
        viper_helo_think(&v->envs[i], g_helo, h);
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

/* set_uq(handle, params float32[n_envs, 15]): per-env epistemic parameters for uncertainty sweeps, in this order:
 * blue_jet_pk_mult, red_jet_pk_mult, sam_pk_mult, blue_radar_range_mult, red_radar_range_mult, sam_radar_range_mult,
 * blue_ir_range_mult, red_ir_range_mult, datalink_drop, wind_err, mass_err, pos_per_km, vel_noise, gimbal_drop, latency.
 * Multipliers of 0 mean 1; they apply from the next reset (set_episodes restarts the envs). */
#define UQ_N 15
static PyObject* py_set_uq(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b; if (!PyArg_ParseTuple(args, "Oy*", &cap, &b)) return 0;
    Vec* v = get_vec(cap);
    if (!v || (size_t)b.len != (size_t)v->n_envs * UQ_N * sizeof(float)) { PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad uq buffer size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        const float* p = (const float*)b.buf + (size_t)i * UQ_N;
        ViperEnv* e = &v->envs[i];
        e->uq.blue_jet_pk_mult = p[0]; e->uq.red_jet_pk_mult = p[1]; e->uq.sam_pk_mult = p[2];
        e->uq.blue_radar_range_mult = p[3]; e->uq.red_radar_range_mult = p[4]; e->uq.sam_radar_range_mult = p[5];
        e->uq.blue_ir_range_mult = p[6]; e->uq.red_ir_range_mult = p[7]; e->uq.datalink_drop = p[8];
        e->noise.wind_err = p[9]; e->noise.mass_err = p[10]; e->noise.pos_per_km = p[11]; e->noise.vel_noise = p[12]; e->noise.gimbal_drop = p[13];
        e->noise.latency = (uint8_t)(p[14] < 0 ? 0 : p[14] > 2 ? 2 : (int)(p[14] + 0.5f));
    }
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

/* kill_chain(handle, out float32[n_envs, VIPER_KC_MAX, 7], counts int32[n_envs]): the last finished episode's events per env
 * as (t, kind, actor, subject, weapon, side, range) */
#define KC_COLS 7
static PyObject* py_kill_chain(PyObject* self, PyObject* args) {
    PyObject* cap; Py_buffer b, c; if (!PyArg_ParseTuple(args, "Ow*w*", &cap, &b, &c)) return 0;
    Vec* v = get_vec(cap);
    if (!v || (size_t)b.len != (size_t)v->n_envs * VIPER_KC_MAX * KC_COLS * sizeof(float) || (size_t)c.len != (size_t)v->n_envs * sizeof(int32_t)) {
        PyBuffer_Release(&b); PyBuffer_Release(&c); PyErr_SetString(PyExc_ValueError, "bad kill-chain buffer size"); return 0;
    }
    for (int i = 0; i < v->n_envs; i++) {
        const ViperEnv* e = &v->envs[i];
        float* o = (float*)b.buf + (size_t)i * VIPER_KC_MAX * KC_COLS;
        ((int32_t*)c.buf)[i] = e->last_kc_n;
        for (int k = 0; k < e->last_kc_n; k++) {
            const ViperKcEvent* ev = &e->last_kc[k];
            float* r = o + KC_COLS * k;
            r[0] = ev->t; r[1] = ev->kind; r[2] = ev->actor; r[3] = ev->subject; r[4] = ev->weapon; r[5] = ev->side; r[6] = ev->range;
        }
    }
    PyBuffer_Release(&b); PyBuffer_Release(&c);
    Py_RETURN_NONE;
}

/* load_vmap(path) -> (name, n, cell, top) or None: load a real-world terrain (core/data/isle_of_man.vmap) for set_vmap */
static PyObject* py_load_vmap(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    if (!viper_vmap_load(path)) Py_RETURN_NONE;
    const ViperVmap* m = viper_vmap();
    return Py_BuildValue("(sidd)", m->name, m->n, (double)m->cell, (double)m->top);
}

/* set_vmap(handle, on): episodes from the next reset fly over the loaded terrain (traffic ops excepted) */
static PyObject* py_set_vmap(PyObject* self, PyObject* args) {
    PyObject* cap; int on; if (!PyArg_ParseTuple(args, "Op", &cap, &on)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    if (on && !viper_vmap()) { PyErr_SetString(PyExc_RuntimeError, "load_vmap first"); return 0; }
    for (int i = 0; i < v->n_envs; i++) v->envs[i].use_vmap = (uint8_t)on;
    Py_RETURN_NONE;
}

/* set_terrain_los(handle, on): exact, curved-Earth line of sight on every terrain from the next reset (always on the island) */
static PyObject* py_set_terrain_los(PyObject* self, PyObject* args) {
    PyObject* cap; int on; if (!PyArg_ParseTuple(args, "Op", &cap, &on)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].terrain_los = (uint8_t)on;
    Py_RETURN_NONE;
}

/* set_separation(handle, min_m, max_m): BVR / WVR start separation from the next reset (max 0 = the scenario's own) */
static PyObject* py_set_separation(PyObject* self, PyObject* args) {
    PyObject* cap; double lo, hi; if (!PyArg_ParseTuple(args, "Odd", &cap, &lo, &hi)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) { v->envs[i].sep_min = (float)lo; v->envs[i].sep_max = (float)hi; }
    Py_RETURN_NONE;
}

/* set_sam_doctrine(handle, bits, coast_s=0): VIPER_SAM_* bits (0 the original batteries) and the longest coast, s (0 = 8);
 * applies at once */
static PyObject* py_set_sam_doctrine(PyObject* self, PyObject* args) {
    PyObject* cap; int d; float coast = 0.0f; if (!PyArg_ParseTuple(args, "Oi|f", &cap, &d, &coast)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) { v->envs[i].sam_doctrine = (uint8_t)d; v->envs[i].sam_coast_s = coast; }
    Py_RETURN_NONE;
}

/* set_rf(handle, flags, notch_ms, clutter_db, jam_blue_w, jam_red_w, sidelobe_db, cloud_base, cloud_top, cloud_beta,
 * eccm_db): the optional sensor physics (viper_rf.h); a zero value is the default; applies at once */
static PyObject* py_set_rf(PyObject* self, PyObject* args) {
    PyObject* cap; unsigned flags; ViperRF r; memset(&r, 0, sizeof r);
    if (!PyArg_ParseTuple(args, "OI|fffffffff", &cap, &flags, &r.notch_ms, &r.clutter_db, &r.jam_erp_w[0], &r.jam_erp_w[1],
                          &r.sidelobe_db, &r.cloud_base_m, &r.cloud_top_m, &r.cloud_beta, &r.eccm_db)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    r.flags = flags;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].rf = r;
    Py_RETURN_NONE;
}

/* set_cas_start(handle, offaxis_deg, inside_frac, eye_lo): ground-attack training starts (ViperCasStart), from the next reset */
static PyObject* py_set_cas_start(PyObject* self, PyObject* args) {
    PyObject* cap; ViperCasStart c; if (!PyArg_ParseTuple(args, "Offf", &cap, &c.offaxis_deg, &c.inside_frac, &c.eye_lo)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].cas = c;
    Py_RETURN_NONE;
}

/* privileged_ext(handle, out float32[n_envs * n_agents, VIPER_PRIVX_DIM]) */
static PyObject* py_privileged_ext(PyObject* self, PyObject* args) {
    PyObject *cap, *out; if (!PyArg_ParseTuple(args, "OO", &cap, &out)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer b;
    if (PyObject_GetBuffer(out, &b, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return 0;
    if ((size_t)b.len != (size_t)v->n_envs * v->n_agents * VIPER_PRIVX_DIM * sizeof(float)) {
        PyBuffer_Release(&b); PyErr_SetString(PyExc_ValueError, "bad privileged extension buffer size"); return 0;
    }
    for (int i = 0; i < v->n_envs; i++)
        for (int a = 0; a < v->n_agents; a++)
            viper_env_privx(&v->envs[i], a, (float*)b.buf + ((size_t)i * v->n_agents + a) * VIPER_PRIVX_DIM);
    PyBuffer_Release(&b);
    Py_RETURN_NONE;
}

static PyObject* py_scenario_of(PyObject* self, PyObject* args) {
    PyObject* cap; if (!PyArg_ParseTuple(args, "O", &cap)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    PyObject* l = PyList_New(v->n_envs);
    for (int i = 0; i < v->n_envs; i++) PyList_SET_ITEM(l, i, PyLong_FromLong(v->envs[i].scenario_cur));
    return l;
}

static PyMethodDef methods[] = {
    { "create", py_create, METH_VARARGS, "create(n_envs,n_agents,scenario,curriculum,seed,obs,act,rew,term,trunc,n_threads)" },
    { "reset", py_reset, METH_VARARGS, "reset(handle)" },
    { "step", py_step, METH_VARARGS, "step(handle,start=0,count=-1)" },
    { "log", py_log, METH_VARARGS, "log(handle)" },
    { "ticks", py_ticks, METH_VARARGS, "ticks(handle)" },
    { "privileged", py_privileged, METH_VARARGS, "privileged(handle,out)" },
    { "autopilot_actions", py_autopilot, METH_VARARGS, "autopilot_actions(handle,out)" },
    { "set_curriculum", py_set_curriculum, METH_VARARGS, "set_curriculum(handle,level)" },
    { "acmi_start", py_acmi_start, METH_VARARGS, "acmi_start(handle,env,path,title)" },
    { "acmi_record", py_acmi_record, METH_VARARGS, "acmi_record(handle)" },
    { "acmi_stop", py_acmi_stop, METH_VARARGS, "acmi_stop(handle)" },
    { "set_red", py_set_red, METH_VARARGS, "set_red(handle,external,profile)" },
    { "set_red_envs", py_set_red_envs, METH_VARARGS, "set_red_envs(handle,mask,profiles)" },
    { "red_obs", py_red_obs, METH_VARARGS, "red_obs(handle,out,valid)" },
    { "set_red_actions", py_set_red_actions, METH_VARARGS, "set_red_actions(handle,act)" },
    { "last_crash", py_last_crash, METH_VARARGS, "last_crash(handle)" },
    { "build_id", py_build_id, METH_NOARGS, "compile timestamp of this binary" },
    { "load_dlz", py_load_dlz, METH_VARARGS, "load_dlz(path) -> bool" },
    { "set_config", py_set_config, METH_VARARGS, "set_config(handle, frame, obs_mode, commit, radar, crank, smooth_tau, reward_tau)" },
    { "set_noise", py_set_noise, METH_VARARGS, "set_noise(handle, wind, mass, pos_per_km, vel, gimbal_drop, latency)" },
    { "metrics", py_metrics, METH_VARARGS, "metrics(handle, out)" },
    { "set_episodes", py_set_episodes, METH_VARARGS, "set_episodes(handle, seeds, level)" },
    { "set_substeps", py_set_substeps, METH_VARARGS, "set_substeps(handle, n): 10 = 10 Hz decisions, 20 = 5 Hz" },
    { "set_dr_scale", py_set_dr_scale, METH_VARARGS, "set_dr_scale(handle, x, reset=0)" },
    { "terrain_query", py_terrain_query, METH_VARARGS, "terrain_query(slot, x0, y0, scale, q, out)" },
    { "scenario_of", py_scenario_of, METH_VARARGS, "scenario_of(handle)" },
    { "set_uq", py_set_uq, METH_VARARGS, "set_uq(handle, params float32[n_envs, 15])" },
    { "kill_chain", py_kill_chain, METH_VARARGS, "kill_chain(handle, out float32[n_envs, KC_MAX, 7], counts int32[n_envs])" },
    { "load_brain", py_load_brain, METH_VARARGS, "load_brain(path) -> bool" },
    { "set_pilots", py_set_pilots, METH_VARARGS, "set_pilots(handle, blue, red, script_modes)" },
    { "brain_actions", py_brain_actions, METH_VARARGS, "brain_actions(handle): brain decisions into the action buffer" },
    { "load_vmap", py_load_vmap, METH_VARARGS, "load_vmap(path) -> (name, n, cell, top) or None" },
    { "set_vmap", py_set_vmap, METH_VARARGS, "set_vmap(handle, on)" },
    { "set_terrain_los", py_set_terrain_los, METH_VARARGS, "set_terrain_los(handle, on)" },
    { "set_separation", py_set_separation, METH_VARARGS, "set_separation(handle, min_m, max_m)" },
    { "set_cas_start", py_set_cas_start, METH_VARARGS, "set_cas_start(handle, offaxis_deg, inside_frac, eye_lo)" },
    { "privileged_ext", py_privileged_ext, METH_VARARGS, "privileged_ext(handle, out)" },
    { "set_sam_doctrine", py_set_sam_doctrine, METH_VARARGS, "set_sam_doctrine(handle, bits, coast_s=0)" },
    { "set_rf", py_set_rf, METH_VARARGS, "set_rf(handle, flags, notch, clutter, jam_blue, jam_red, sidelobe, base, top, beta, eccm)" },
    { "helo_create", py_helo_create, METH_VARARGS, "helo_create(n, level, island, seed, obs, masks, actions, rewards, terminals, truncations)" },
    { "helo_set_episodes", py_helo_set_episodes, METH_VARARGS, "helo_set_episodes(handle, seeds)" },
    { "helo_step", py_helo_step, METH_VARARGS, "helo_step(handle)" },
    { "helo_script", py_helo_script, METH_VARARGS, "helo_script(handle, kind): 0 idle, 1 high, 2 pop-up" },
    { "helo_results", py_helo_results, METH_VARARGS, "helo_results(handle, out, episodes)" },
    { "load_helo_brain", py_load_helo_brain, METH_VARARGS, "load_helo_brain(path) -> bool" },
    { "helo_brain_actions", py_helo_brain_actions, METH_VARARGS, "helo_brain_actions(handle)" },
    { "set_sam_external", py_set_sam_external, METH_VARARGS, "set_sam_external(handle, on)" },
    { "set_defended_strike", py_set_defended_strike, METH_VARARGS, "set_defended_strike(handle, sites, harms)" },
    { "set_sam_optics", py_set_sam_optics, METH_VARARGS, "set_sam_optics(handle, range_m)" },
    { "sam_obs", py_sam_obs, METH_VARARGS, "sam_obs(handle, obs, mask)" },
    { "sam_teacher", py_sam_teacher, METH_VARARGS, "sam_teacher(handle, out)" },
    { "set_sam_actions", py_set_sam_actions, METH_VARARGS, "set_sam_actions(handle, act)" },
    { "sam_rewards", py_sam_rewards, METH_VARARGS, "sam_rewards(handle, out): rewards since the last call" },
    { "load_sam_brain", py_load_sam_brain, METH_VARARGS, "load_sam_brain(path) -> bool" },
    { "sam_brain_actions", py_sam_brain_actions, METH_VARARGS, "sam_brain_actions(handle, out=None)" },
    { "close", py_close, METH_VARARGS, "close(handle) - stop worker threads" },
    { 0, 0, 0, 0 }
};

static struct PyModuleDef mod = { PyModuleDef_HEAD_INIT, "viper_binding", "libviper zero-copy binding", -1, methods };

PyMODINIT_FUNC PyInit_viper_binding(void) {
    PyObject* m = PyModule_Create(&mod);
    if (!m) return 0;
    PyModule_AddIntConstant(m, "OBS_DIM", VIPER_OBS_DIM);
    PyModule_AddIntConstant(m, "BASE_OBS_DIM", V2_OBS_DIM);       /* OBS_DIM = BASE_OBS_DIM + EXT_DIM */
    PyModule_AddIntConstant(m, "EXT_DIM", V2_EXT_DIM);
    PyModule_AddIntConstant(m, "EXT_VERSION", VIPER_EXT_VERSION);
    PyModule_AddIntConstant(m, "OWN_DIM", V2_OWN_DIM);
    PyModule_AddIntConstant(m, "O_PREV_REF", O_PREV_REF);       /* the previous-choice inputs (training dropout) */
    PyModule_AddIntConstant(m, "O_PREV_SPD", O_PREV_SPD);
    PyModule_AddIntConstant(m, "O_PREV_WPN", O_PREV_WPN);
    PyModule_AddIntConstant(m, "O_PREV_TGT", O_PREV_TGT);
    PyModule_AddIntConstant(m, "O_PMASK_SPD", O_PMASK_SPD);
    PyModule_AddIntConstant(m, "ENT_DIM", V2_ENT_DIM);
    PyModule_AddIntConstant(m, "LEGACY_BASE_DIM", VL_BASE_DIM);
    PyModule_AddIntConstant(m, "LEGACY_OBS_DIM", VL_OBS_DIM);
    PyModule_AddIntConstant(m, "MASK_DIM", VIPER_MASK_DIM);
    PyModule_AddIntConstant(m, "PRIV_DIM", VIPER_PRIV_DIM);
    PyModule_AddIntConstant(m, "AUX_DIM", VIPER_AUX_DIM);
    PyModule_AddIntConstant(m, "PRIVX_DIM", VIPER_PRIVX_DIM);
    PyModule_AddIntConstant(m, "METRICS", VIPER_METRICS);
    PyModule_AddIntConstant(m, "ACT_BRANCHES", VIPER_ACT_BRANCHES);
    PyModule_AddIntConstant(m, "E_TYPE", E_TYPE);
    PyModule_AddIntConstant(m, "KC_MAX", VIPER_KC_MAX);
    PyModule_AddIntConstant(m, "HELO_OBS_DIM", VIPER_HELO_OBS_DIM);   /* the helicopter interface */
    PyModule_AddIntConstant(m, "HELO_MASK_DIM", VIPER_HELO_MASK_DIM);
    PyModule_AddIntConstant(m, "HELO_BRANCHES", VIPER_HELO_BRANCHES);
    PyModule_AddIntConstant(m, "HELO_PRIV_DIM", VIPER_HELO_PRIV_DIM);
    PyModule_AddIntConstant(m, "HELO_RESULT_N", HELO_RESULT_N);
    PyModule_AddObject(m, "HELO_SCHEMA_HASH", PyLong_FromUnsignedLong(viper_helo_schema_hash()));
    PyModule_AddIntConstant(m, "SAM_AGENTS", VIPER_SAM_AGENTS);       /* the ground-defence interface (viper_iface.h) */
    PyModule_AddIntConstant(m, "SAM_OWN_DIM", VIPER_SAM_OWN_DIM);
    PyModule_AddIntConstant(m, "SAM_ENT_DIM", VIPER_SAM_ENT_DIM);
    PyModule_AddIntConstant(m, "SAM_SLOTS", VIPER_SAM_SLOTS);
    PyModule_AddIntConstant(m, "SAM_OBS_DIM", VIPER_SAM_OBS_DIM);
    PyModule_AddIntConstant(m, "SAM_MASK_DIM", VIPER_SAM_MASK_DIM);
    PyModule_AddIntConstant(m, "SAM_IFACE_VERSION", VIPER_SAM_IFACE_VERSION);
    PyModule_AddObject(m, "SAM_SCHEMA_HASH", PyLong_FromUnsignedLong(viper_sam_schema_hash()));
    PyModule_AddObject(m, "SAM_ACT_BINS", Py_BuildValue("(iiii)", VIPER_SAM_N_TGT, VIPER_SAM_N_RADAR, VIPER_SAM_N_LAUNCH, VIPER_SAM_N_SHUT));
    PyModule_AddObject(m, "SCHEMA_HASH", PyLong_FromUnsignedLong(viper_schema_hash()));
    {
        static const int BINS[VIPER_ACT_BRANCHES] = { VIPER_N_TGT, VIPER_N_WPN, VIPER_N_REF, VIPER_N_DAZ, VIPER_N_DEL, VIPER_N_GFRAC, VIPER_N_SPEED,
                                                      VIPER_N_FLOOR, VIPER_N_CM, VIPER_N_RADAR, VIPER_N_COMMIT };
        PyObject* bins = PyList_New(VIPER_ACT_BRANCHES);
        for (int i = 0; i < VIPER_ACT_BRANCHES; i++) PyList_SET_ITEM(bins, i, PyLong_FromLong(BINS[i]));
        PyModule_AddObject(m, "ACT_BINS", bins);
    }
    return m;
}
