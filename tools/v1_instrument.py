"""v1_instrument.py - MEASUREMENT-ONLY patch of a v1 worktree (commit 1752d82) so train/eval_v1.py can read mission outcomes:
the counts are recorded at the end of every episode, just before the auto-reset, and exported by one extra GPU kernel.
Nothing in the dynamics, observations, rewards or termination logic changes.  Idempotent.
usage: python tools/v1_instrument.py <worktree>      (then rebuild the worktree's bindings/cuda/build_env.ps1)"""
import os
import sys

W = sys.argv[1]


def sub(p, marker, old, new):
    p = os.path.join(W, p)
    s = open(p, newline="").read()
    crlf = "\r\n" in s
    s = s.replace("\r\n", "\n")
    if marker in s:
        return
    assert old in s, (p, old[:70])
    s = s.replace(old, new, 1)
    open(p, "w", newline="").write(s.replace("\n", "\r\n") if crlf else s)


sub("core/include/viper_types.h", "last_counts", "    uint16_t sams_total, armor_total;",
    "    uint16_t sams_total, armor_total;\n    float last_counts[8];   /* eval only: scen, sam kills/total, armor kills/total, red shot, blue lost, success */")
sub("core/src/viper_env.c", "last_counts", "        e->log.n_episodes++;\n        e->log.last_crash = e->jets[0].crash_reason;", """        {
            int sa = 0, aa = 0, rs = 0, bl = 0;
            for (int s = 0; s < VIPER_MAX_SAMS; s++) sa += e->sams[s].alive;
            for (int g = 0; g < VIPER_MAX_GROUND; g++) if (e->ground[g].alive && e->ground[g].type == GU_HOSTILE_ARMOR) aa++;
            for (int k = 0; k < e->n_jets; k++) {
                if (e->jets[k].team == e->jets[0].team) bl += !e->jets[k].alive;
                else rs += !e->jets[k].alive && e->jets[k].crash_reason == CRASH_SHOT;
            }
            float* c = e->last_counts;
            c[0] = e->scenario_cur; c[1] = (float)(e->sams_total - sa); c[2] = e->sams_total;
            c[3] = (float)(e->armor_total - aa); c[4] = e->armor_total; c[5] = (float)rs; c[6] = (float)bl; c[7] = e->episode_success;
        }
        e->log.n_episodes++;
        e->log.last_crash = e->jets[0].crash_reason;""")
sub("bindings/cuda/viper_cuda_env.cu", "k_counts", "VEXPORT int viper_cuda_env_privileged(void* envs, int n, int na, void* out, void* stream) {",
    """__global__ void k_counts(ViperEnv* envs, int n, float* out) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) for (int k = 0; k < 8; k++) out[i * 8 + k] = envs[i].last_counts[k];
}
VEXPORT int viper_cuda_env_counts(void* envs, int n, void* out, void* stream) {
    k_counts<<<(n + 127) / 128, 128, 0, (cudaStream_t)stream>>>((ViperEnv*)envs, n, (float*)out); return (int)cudaGetLastError();
}
VEXPORT int viper_cuda_env_privileged(void* envs, int n, int na, void* out, void* stream) {""")
print("v1 worktree instrumented:", os.path.abspath(W))
