/* viper_alloc.h - zeroed heap arrays on 64-byte boundaries.  JetState is declared 64-byte aligned, so everything that holds
 * one (ViperEnv) must be too: a compiler may use aligned wide loads and stores for it, while plain malloc / calloc only
 * promise 16 bytes.  GCC builds with -march=native crash on such memory; MSVC builds happen not to.
 * Use for every heap ViperEnv, and release with viper_free64. */
#ifndef VIPER_ALLOC_H
#define VIPER_ALLOC_H

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#ifdef _WIN32
#include <malloc.h>
#endif

static inline void* viper_calloc64(size_t n, size_t size) {
    if (size && n > (SIZE_MAX - 63) / size) return 0;
    size_t bytes = (n * size + 63) & ~(size_t)63;                 /* aligned_alloc wants a multiple of the alignment */
    if (!bytes) bytes = 64;
#ifdef _WIN32
    void* p = _aligned_malloc(bytes, 64);
#else
    void* p = aligned_alloc(64, bytes);
#endif
    if (p) memset(p, 0, bytes);
    return p;
}

static inline void viper_free64(void* p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

#endif /* VIPER_ALLOC_H */
