/* Frozen-policy cross matches. Run from repository root. */
#define main opponent_suite_main
#include "test_opponent.c"
#undef main
int main(int argc, char** argv) {
    if (argc != 3) return 2;
    if (!viper_dlz_load("core/data/dlz_lut.bin")) return 2;
    ViperNN* base = viper_nn_load(argv[1]);
    ViperNN* candidate = viper_nn_load(argv[2]);
    if (!base || !candidate) return 2;
    int workers = 1;
#ifdef _OPENMP
    workers = omp_get_max_threads();
#endif
    Host* hosts = viper_calloc64((size_t)workers, sizeof(*hosts));
    if (!hosts) return 2;
    viper_env_init(&hosts[0].env, 1, 1, SCEN_BVR, 2);
    int ok = 1;
    ok &= run(hosts, 200, "bvr", "sp blue / frozen red", base, candidate, SCEN_BVR, 2);
    ok &= run(hosts, 200, "bvr", "frozen blue / sp red", candidate, base, SCEN_BVR, 2);
    ok &= run(hosts, 200, "wvr", "sp blue / frozen red", base, candidate, SCEN_WVR, 2);
    ok &= run(hosts, 200, "wvr", "frozen blue / sp red", candidate, base, SCEN_WVR, 2);
    viper_free64(hosts); viper_nn_free(base); viper_nn_free(candidate);
    return ok ? 0 : 1;
}
