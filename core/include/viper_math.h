/* viper_math.h - tiny inline vector / quaternion helpers (C99). */
#ifndef VIPER_MATH_H
#define VIPER_MATH_H

#include <math.h>
#include "viper_types.h"

static inline float vclampf(float x, float lo, float hi) { return x < lo ? lo : (x > hi ? hi : x); }
static inline float vlerpf(float a, float b, float t) { return a + (b - a) * t; }
static inline float vsmooth(float e0, float e1, float x) {
    float t = vclampf((x - e0) / (e1 - e0), 0.0f, 1.0f);
    return t * t * (3.0f - 2.0f * t);
}
static inline float vsatf(float x) { return vclampf(x, -1.0f, 1.0f); }

static inline Vec3 v3(float x, float y, float z) { Vec3 r; r.x = x; r.y = y; r.z = z; return r; }
static inline Vec3 v3add(Vec3 a, Vec3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
static inline Vec3 v3sub(Vec3 a, Vec3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
static inline Vec3 v3scale(Vec3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
static inline float v3dot(Vec3 a, Vec3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
static inline Vec3 v3cross(Vec3 a, Vec3 b) {
    return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}
static inline float v3len(Vec3 a) { return sqrtf(v3dot(a, a)); }

static inline Quat qmake(float w, float x, float y, float z) { Quat q; q.w = w; q.x = x; q.y = y; q.z = z; return q; }

/* rotate body vector into NED */
static inline Vec3 qrot(Quat q, Vec3 v) {
    Vec3 u = v3(q.x, q.y, q.z);
    Vec3 t = v3scale(v3cross(u, v), 2.0f);
    return v3add(v3add(v, v3scale(t, q.w)), v3cross(u, t));
}
/* rotate NED vector into body */
static inline Vec3 qrot_inv(Quat q, Vec3 v) { return qrot(qmake(q.w, -q.x, -q.y, -q.z), v); }

static inline Quat qnormalize(Quat q) {
    float n = sqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    if (!(n > 1e-12f)) return qmake(1.0f, 0.0f, 0.0f, 0.0f);
    n = 1.0f / n;
    return qmake(q.w * n, q.x * n, q.y * n, q.z * n);
}
/* ZYX Euler (yaw, pitch, roll) -> body->NED quaternion */
static inline Quat qfrom_euler(float roll, float pitch, float yaw) {
    float cr = cosf(roll * 0.5f), sr = sinf(roll * 0.5f);
    float cp = cosf(pitch * 0.5f), sp = sinf(pitch * 0.5f);
    float cy = cosf(yaw * 0.5f), sy = sinf(yaw * 0.5f);
    return qmake(cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy,
                 cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy);
}
static inline void qto_euler(Quat q, float* roll, float* pitch, float* yaw) {
    *roll = atan2f(2.0f * (q.y * q.z + q.w * q.x), 1.0f - 2.0f * (q.x * q.x + q.y * q.y));
    *pitch = asinf(vclampf(2.0f * (q.w * q.y - q.x * q.z), -1.0f, 1.0f));
    *yaw = atan2f(2.0f * (q.x * q.y + q.w * q.z), 1.0f - 2.0f * (q.y * q.y + q.z * q.z));
}

#endif
