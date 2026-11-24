/* binding.c - zero-copy CPython bridge from numpy/shared-memory buffers to libviper.
 *
 * The caller (PufferLib vecenv, or viper_puffer.py) allocates the shared contiguous buffers once:
 *   obs  float32 [n_envs*n_agents, OBS_DIM]     actions int32 [n_envs*n_agents, 7]
 *   rew  float32 [n_envs*n_agents]              term/trunc uint8 [n_envs*n_agents]
 * Each ViperEnv gets pointers into a slice of those buffers; nothing is copied. step() releases the GIL
 * and fans env slices out to a persistent worker pool. viper_env_step() itself does the buffer hygiene
 * (memset of rewards/terminals/truncations, full overwrite of the observation rows) and auto-reset.
 *
 * NOTE: written against the CPython C API directly; it mirrors the PufferLib vecenv contract
 * (init/reset/step/log/close) but was NOT compiled against pufferlib's own env_binding.h. */
#define PY_SSIZE_T_CLEAN
#include <Python.h>
#include <stdlib.h>
#include <string.h>
#include "viper_env.h"
#include "viper_math.h"
#include "viper_lookahead.h"
#include "viper_nn.h"
#include "viper_router.h"
#include "viper_acmi.h"
#include "viper_sim.h"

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
#else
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
    Py_buffer b_obs, b_act, b_rew, b_term, b_trunc, b_final_obs, b_final_priv;
    Pool* pool;
    ViperAcmi acmi; int acmi_env; uint32_t acmi_last;
} Vec;

struct Pool {
    Vec* v;
    mtx_t_ m; cnd_t_ work, done;
    int n_threads, generation, active, start, count, quit, next;
    thr_t_* th;
};

static void step_range_serial(Vec* v, int start, int count) {
    for (int i = start; i < start + count; i++) viper_env_step(&v->envs[i]);
}

#ifdef _WIN32
static DWORD WINAPI pool_main(LPVOID p)
#else
static void* pool_main(void* p)
#endif
{
    Pool* pl = (Pool*)p;
    int seen = 0;
    for (;;) {
        MTX_LOCK(&pl->m);
        while (pl->generation == seen && !pl->quit) CND_WAIT(&pl->work, &pl->m);
        if (pl->quit) { MTX_UNLOCK(&pl->m); break; }
        seen = pl->generation;
        MTX_UNLOCK(&pl->m);
        /* dynamic chunked work distribution over [start, start+count) */
        const int chunk = 4;
        for (;;) {
            MTX_LOCK(&pl->m);
            int lo = pl->next; pl->next += chunk;
            MTX_UNLOCK(&pl->m);
            if (lo >= pl->start + pl->count) break;
            int hi = lo + chunk; if (hi > pl->start + pl->count) hi = pl->start + pl->count;
            step_range_serial(pl->v, lo, hi - lo);
        }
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
    for (int i = 0; i < n; i++) {
#ifdef _WIN32
        pl->th[i] = CreateThread(0, 0, pool_main, pl, 0, 0);
#else
        pthread_create(&pl->th[i], 0, pool_main, pl);
#endif
    }
    return pl;
}

static void pool_run(Pool* pl, int start, int count) {
    MTX_LOCK(&pl->m);
    pl->start = start; pl->count = count; pl->next = start; pl->active = pl->n_threads;
    pl->generation++;
    CND_BCAST(&pl->work);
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
    free(pl->th); MTX_DESTROY(&pl->m); CND_DESTROY(&pl->work); CND_DESTROY(&pl->done); free(pl);
}

/* ---------------------------------------------------------------- Python API */
static void vec_free(Vec* v) {
    if (!v) return;
    viper_acmi_close(&v->acmi);
    pool_destroy(v->pool);
    free(v->envs);
    if (v->b_obs.obj) PyBuffer_Release(&v->b_obs);
    if (v->b_act.obj) PyBuffer_Release(&v->b_act);
    if (v->b_rew.obj) PyBuffer_Release(&v->b_rew);
    if (v->b_term.obj) PyBuffer_Release(&v->b_term);
    if (v->b_trunc.obj) PyBuffer_Release(&v->b_trunc);
    if (v->b_final_obs.obj) PyBuffer_Release(&v->b_final_obs);
    if (v->b_final_priv.obj) PyBuffer_Release(&v->b_final_priv);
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

/* create(n_envs, n_agents, scenario, curriculum, seed, obs, actions, rewards, terminals, truncations,
 *        final_obs, final_privileged, n_threads) */
static PyObject* py_create(PyObject* self, PyObject* args) {
    int n_envs, n_agents, scenario, curriculum, n_threads; unsigned int seed;
    PyObject *o_obs, *o_act, *o_rew, *o_term, *o_trunc, *o_final_obs, *o_final_priv;
    if (!PyArg_ParseTuple(args, "iiiiIOOOOOOOi", &n_envs, &n_agents, &scenario, &curriculum, &seed,
                          &o_obs, &o_act, &o_rew, &o_term, &o_trunc, &o_final_obs, &o_final_priv, &n_threads)) return 0;
    if (n_envs < 1 || n_agents < 1 || n_agents > 4) { PyErr_SetString(PyExc_ValueError, "bad n_envs/n_agents"); return 0; }
    Vec* v = (Vec*)calloc(1, sizeof(Vec));
    v->n_envs = n_envs; v->n_agents = n_agents; v->n_threads = n_threads;
    size_t na = (size_t)n_envs * (size_t)n_agents;
    if (PyObject_GetBuffer(o_obs, &v->b_obs, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_act, &v->b_act, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_rew, &v->b_rew, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_term, &v->b_term, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_trunc, &v->b_trunc, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_final_obs, &v->b_final_obs, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0 ||
        PyObject_GetBuffer(o_final_priv, &v->b_final_priv, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) { vec_free(v); return 0; }
    if (!check_buf(&v->b_obs, "observations", (Py_ssize_t)(na * VIPER_OBS_DIM * sizeof(float)), 1) ||
        !check_buf(&v->b_final_obs, "final observations", (Py_ssize_t)(na * VIPER_OBS_DIM * sizeof(float)), 1) ||
        !check_buf(&v->b_final_priv, "final privileged state", (Py_ssize_t)(na * VIPER_PRIV_DIM * sizeof(float)), 1) ||
        !check_buf(&v->b_act, "actions", (Py_ssize_t)(na * VIPER_ACT_BRANCHES * sizeof(int32_t)), 1) ||
        !check_buf(&v->b_rew, "rewards", (Py_ssize_t)(na * sizeof(float)), 1) ||
        !check_buf(&v->b_term, "terminals", (Py_ssize_t)na, 1) ||
        !check_buf(&v->b_trunc, "truncations", (Py_ssize_t)na, 1)) { vec_free(v); return 0; }
    v->envs = (ViperEnv*)calloc((size_t)n_envs, sizeof(ViperEnv));
    if (!v->envs) { vec_free(v); return PyErr_NoMemory(); }
    for (int i = 0; i < n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        e->observations = (float*)v->b_obs.buf + (size_t)i * n_agents * VIPER_OBS_DIM;
        e->final_observations = (float*)v->b_final_obs.buf + (size_t)i * n_agents * VIPER_OBS_DIM;
        e->final_privileged = (float*)v->b_final_priv.buf + (size_t)i * n_agents * VIPER_PRIV_DIM;
        e->actions = (int32_t*)v->b_act.buf + (size_t)i * n_agents * VIPER_ACT_BRANCHES;
        e->rewards = (float*)v->b_rew.buf + (size_t)i * n_agents;
        e->terminals = (unsigned char*)v->b_term.buf + (size_t)i * n_agents;
        e->truncations = (unsigned char*)v->b_trunc.buf + (size_t)i * n_agents;
        viper_env_init(e, seed * 2654435761u + (unsigned)i * 40503u + 1u, n_agents, scenario, curriculum);   /* staggers tick */
        viper_env_write_obs(e);
    }
    if (n_threads > 1) v->pool = pool_create(v, n_threads);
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

/* red_obs(handle, out float32[n_envs,4,OBS_DIM], valid uint8[n_envs,4]) */
static PyObject* py_red_obs(PyObject* self, PyObject* args) {
    PyObject *cap, *out, *valid; if (!PyArg_ParseTuple(args, "OOO", &cap, &out, &valid)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    Py_buffer bo, bv;
    if (PyObject_GetBuffer(out, &bo, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) return 0;
    if (PyObject_GetBuffer(valid, &bv, PyBUF_WRITABLE | PyBUF_C_CONTIGUOUS) < 0) { PyBuffer_Release(&bo); return 0; }
    if ((size_t)bo.len != (size_t)v->n_envs * 4 * VIPER_OBS_DIM * sizeof(float) || (size_t)bv.len != (size_t)v->n_envs * 4) {
        PyBuffer_Release(&bo); PyBuffer_Release(&bv); PyErr_SetString(PyExc_ValueError, "bad red buffer size"); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        ViperEnv* e = &v->envs[i];
        for (int k = 0; k < 4; k++) {
            int j = e->n_agents + k;
            float* o = (float*)bo.buf + ((size_t)i * 4 + k) * VIPER_OBS_DIM;
            unsigned char* vl = (unsigned char*)bv.buf + (size_t)i * 4 + k;
            if (j < e->n_jets && e->jets[j].team == 1) { viper_env_write_obs_agent(e, j, o); *vl = e->jets[j].alive; }
            else { memset(o, 0, VIPER_OBS_DIM * sizeof(float)); *vl = 0; }
        }
    }
    PyBuffer_Release(&bo); PyBuffer_Release(&bv);
    Py_RETURN_NONE;
}

/* set_red_actions(handle, act int32[n_envs,4,7]) */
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

static PyObject* py_agent_debug(PyObject* self, PyObject* args) {
    PyObject* cap; int idx; if (!PyArg_ParseTuple(args, "Oi", &cap, &idx)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    ViperEnv* e = &v->envs[idx];
    int rmax = 0, nm = 0;
    for (int c = 0; c < 64; c++) if (e->rwr[0][c] > rmax) rmax = e->rwr[0][c];
    for (int m = 0; m < VIPER_MAX_MISSILES; m++) if (e->missiles[m].active) nm++;
    return Py_BuildValue("(iiiiiif)", e->agent[0].intent.mode, e->agent[0].evade_dir, rmax, nm, e->n_jets, e->jets[0].target, e->jets[0].health);
}


static PyObject* py_lookahead(PyObject* self, PyObject* args) {
    PyObject* cap; int idx, agent, horizon, hold; PyObject* nncap = Py_None; Py_buffer hb; hb.buf = 0;
    if (!PyArg_ParseTuple(args, "Oiiii|Oy*", &cap, &idx, &agent, &horizon, &hold, &nncap, &hb)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    float sc[VIPER_LA_N]; int32_t a[VIPER_ACT_BRANCHES];
    const ViperNN* nn = (nncap && nncap != Py_None) ? (const ViperNN*)PyCapsule_GetPointer(nncap, "viper.nn") : 0;
    int best = viper_lookahead_nn(&v->envs[idx], agent, horizon, hold, nn, hb.buf ? (const float*)hb.buf : 0, sc, a);
    if (hb.buf) PyBuffer_Release(&hb);
    PyObject* l = PyList_New(VIPER_LA_N);
    for (int k = 0; k < VIPER_LA_N; k++) PyList_SET_ITEM(l, k, PyFloat_FromDouble(sc[k]));
    return Py_BuildValue("(iN)", best, l);
}
static PyObject* py_nn_load(PyObject* self, PyObject* args) {
    const char* path; if (!PyArg_ParseTuple(args, "s", &path)) return 0;
    ViperNN* nn = viper_nn_load(path); if (!nn) { PyErr_SetString(PyExc_IOError, "viper_nn_load failed"); return 0; }
    return PyCapsule_New(nn, "viper.nn", 0);
}
static PyObject* py_la_action(PyObject* self, PyObject* args) {
    int k, s, hold; if (!PyArg_ParseTuple(args, "iii", &k, &s, &hold)) return 0;
    int32_t a[VIPER_ACT_BRANCHES]; int r = viper_lookahead_cand_action(k, s, hold, a);
    if (r < 0) Py_RETURN_NONE;
    PyObject* l = PyList_New(VIPER_ACT_BRANCHES);
    for (int i = 0; i < VIPER_ACT_BRANCHES; i++) PyList_SET_ITEM(l, i, PyLong_FromLong(a[i]));
    return l;
}

static PyObject* py_set_substeps(PyObject* self, PyObject* args) {
    PyObject* cap; int n; if (!PyArg_ParseTuple(args, "Oi", &cap, &n)) return 0;
    Vec* v = get_vec(cap); if (!v) return 0;
    for (int i = 0; i < v->n_envs; i++) v->envs[i].substeps = (uint8_t)n;
    Py_RETURN_NONE;
}


static void router_destructor(PyObject* cap) { viper_router_free((ViperRouter*)PyCapsule_GetPointer(cap, "viper.router")); }
static PyObject* py_router_load(PyObject* self, PyObject* args) {
    const char* dir; int n; if (!PyArg_ParseTuple(args, "si", &dir, &n)) return 0;
    ViperRouter* r = viper_router_load(dir, n); if (!r) { PyErr_SetString(PyExc_IOError, "viper_router_load failed"); return 0; }
    return PyCapsule_New(r, "viper.router", router_destructor);
}
/* router_step(handle, router, act_out int32[n,7], used_out uint8[n]) : agent 0 of every env, slot = env index */
static PyObject* py_router_step(PyObject* self, PyObject* args) {
    PyObject *cap, *rc; Py_buffer ab, ub; if (!PyArg_ParseTuple(args, "OOw*w*", &cap, &rc, &ab, &ub)) return 0;
    Vec* v = get_vec(cap); ViperRouter* r = (ViperRouter*)PyCapsule_GetPointer(rc, "viper.router");
    if (!v || !r) { PyBuffer_Release(&ab); PyBuffer_Release(&ub); return 0; }
    for (int i = 0; i < v->n_envs; i++) {
        int used = viper_router_step(r, i, &v->envs[i], 0, v->envs[i].observations, (int32_t*)ab.buf + (size_t)i * VIPER_ACT_BRANCHES);
        ((unsigned char*)ub.buf)[i] = (unsigned char)used;
    }
    PyBuffer_Release(&ab); PyBuffer_Release(&ub); Py_RETURN_NONE;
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
    { "agent_debug", py_agent_debug, METH_VARARGS, "agent_debug(handle, env)" },
    { "lookahead", py_lookahead, METH_VARARGS, "lookahead(handle, env, agent, horizon, hold) -> (best, scores)" },
    { "nn_load", py_nn_load, METH_VARARGS, "nn_load(path) -> capsule" },
    { "la_action", py_la_action, METH_VARARGS, "la_action(k, step, hold) -> action list or None" },
    { "set_substeps", py_set_substeps, METH_VARARGS, "set_substeps(handle, n): 10 = 10 Hz decisions, 20 = 5 Hz" },
    { "router_load", py_router_load, METH_VARARGS, "router_load(dir, n_slots) -> capsule" },
    { "router_step", py_router_step, METH_VARARGS, "router_step(handle, router, act_out, used_out)" },
    { "set_dr_scale", py_set_dr_scale, METH_VARARGS, "set_dr_scale(handle, x, reset=0)" },
    { "terrain_query", py_terrain_query, METH_VARARGS, "terrain_query(slot, x0, y0, scale, q, out)" },
    { "scenario_of", py_scenario_of, METH_VARARGS, "scenario_of(handle)" },
    { "close", py_close, METH_VARARGS, "close(handle) - stop worker threads" },
    { 0, 0, 0, 0 }
};

static struct PyModuleDef mod = { PyModuleDef_HEAD_INIT, "viper_binding", "libviper zero-copy binding", -1, methods };

PyMODINIT_FUNC PyInit_viper_binding(void) {
    PyObject* m = PyModule_Create(&mod);
    if (!m) return 0;
    PyModule_AddIntConstant(m, "OBS_DIM", VIPER_OBS_DIM);
    PyModule_AddIntConstant(m, "PRIV_DIM", VIPER_PRIV_DIM);
    PyModule_AddIntConstant(m, "ACT_BRANCHES", VIPER_ACT_BRANCHES);
    PyObject* bins = PyList_New(VIPER_ACT_BRANCHES);
    for (int i = 0; i < VIPER_ACT_BRANCHES; i++) PyList_SET_ITEM(bins, i, PyLong_FromLong(VIPER_BRANCH_BINS[i]));
    PyModule_AddObject(m, "ACT_BINS", bins);
    return m;
}
