/* viper_f16_tables.h - F-16 aerodynamic lookup tables (static const, L1/L2 resident).
 *
 * PROVENANCE WARNING: the original NASA TP-1538 / Stevens & Lewis tabulations were not
 * available offline when this file was written. Values below are Stevens-&-Lewis-STYLE
 * data reconstructed from memory and smoothed (lift/drag are a CL(alpha) + drag-polar
 * formulation rather than the raw Cx/Cz grids). They are physically plausible for an
 * F-16 but NOT verbatim wind-tunnel data. Swap the arrays for verified data before
 * relying on absolute performance numbers. Table layout/indexing is stable.
 *
 * Sign conventions (ours): da>0 = right roll, dr>0 = nose right, de>0 = trailing edge down.
 */
#ifndef VIPER_F16_TABLES_H
#define VIPER_F16_TABLES_H

/* CL(alpha): alpha = -20..90 deg, step 5 (23 pts) */
#define F16_CL_N   23
#define F16_CL_A0  (-20.0f)
#define F16_CL_DA  5.0f
static const float F16_CL[F16_CL_N] = {
    -0.80f, -0.70f, -0.50f, -0.22f, 0.10f, 0.42f, 0.75f, 1.07f, 1.35f, 1.55f, 1.60f, 1.55f,
     1.45f,  1.35f,  1.22f,  1.05f, 0.90f, 0.72f, 0.55f, 0.38f, 0.22f, 0.08f, 0.00f };

/* Derivative tables: alpha = -10..45 deg, step 5 (12 pts) */
#define F16_D_N   12
#define F16_D_A0  (-10.0f)
#define F16_D_DA  5.0f
/* roll / yaw / pitch damping (per rad of nondimensional rate) */
static const float F16_CLP[F16_D_N] = { -0.360f,-0.359f,-0.443f,-0.420f,-0.383f,-0.375f,-0.329f,-0.294f,-0.230f,-0.210f,-0.150f,-0.120f };
static const float F16_CLR[F16_D_N] = { -0.126f,-0.026f, 0.063f, 0.113f, 0.208f, 0.230f, 0.319f, 0.437f, 0.350f, 0.300f, 0.250f, 0.150f };
static const float F16_CNP[F16_D_N] = {  0.061f, 0.052f, 0.052f,-0.012f,-0.013f,-0.024f, 0.050f, 0.150f, 0.130f, 0.158f, 0.240f, 0.150f };
static const float F16_CNR[F16_D_N] = { -0.380f,-0.363f,-0.378f,-0.386f,-0.370f,-0.453f,-0.550f,-0.582f,-0.595f,-0.637f,-0.800f,-0.750f };
static const float F16_CMQ[F16_D_N] = { -5.20f, -5.40f, -5.23f, -5.26f, -6.11f, -6.64f, -5.69f, -6.00f, -6.20f, -6.40f, -6.60f, -6.00f };
static const float F16_CYP[F16_D_N] = { -0.108f,-0.108f,-0.188f, 0.110f, 0.258f, 0.226f, 0.344f, 0.362f, 0.400f, 0.400f, 0.298f, 0.100f };
static const float F16_CYR[F16_D_N] = {  0.880f, 0.850f, 0.880f, 0.960f, 0.960f, 0.970f, 0.820f, 0.600f, 0.500f, 0.400f, 0.200f, 0.000f };
/* static derivatives per degree of sideslip */
static const float F16_CLB[F16_D_N] = { -0.0010f,-0.0011f,-0.0012f,-0.0013f,-0.0013f,-0.0012f,-0.0010f,-0.0008f,-0.0006f,-0.0004f,-0.0003f,-0.0002f };
static const float F16_CNB[F16_D_N] = {  0.0020f, 0.0021f, 0.0022f, 0.0021f, 0.0019f, 0.0016f, 0.0012f, 0.0007f, 0.0002f,-0.0002f,-0.0004f,-0.0004f };
/* control derivatives: aileron per 20 deg, rudder per 30 deg */
static const float F16_CLDA[F16_D_N] = {  0.041f, 0.052f, 0.053f, 0.056f, 0.055f, 0.056f, 0.059f, 0.055f, 0.042f, 0.038f, 0.027f, 0.017f };
static const float F16_CNDA[F16_D_N] = { -0.001f, 0.004f, 0.008f, 0.005f, 0.005f, 0.005f, 0.002f, 0.011f, 0.017f, 0.014f, 0.016f, 0.003f };
static const float F16_CLDR[F16_D_N] = { -0.005f,-0.017f,-0.014f,-0.010f, 0.005f,-0.009f,-0.019f,-0.005f, 0.000f, 0.005f, 0.011f,-0.008f };
static const float F16_CNDR[F16_D_N] = {  0.018f, 0.052f, 0.052f, 0.052f, 0.054f, 0.049f, 0.059f, 0.051f, 0.030f, 0.037f, 0.026f, 0.013f };

/* Transonic wave-drag increment dCD(M): piecewise linear */
#define F16_WAVE_N 8
static const float F16_WAVE_M[F16_WAVE_N]  = { 0.80f, 0.90f, 1.00f, 1.10f, 1.20f, 1.40f, 1.80f, 2.20f };
static const float F16_WAVE_CD[F16_WAVE_N] = { 0.000f,0.004f,0.025f,0.045f,0.040f,0.033f,0.025f,0.022f };

/* Constants of the analytic layers */
#define F16_CD0        0.021f
#define F16_CM_A0     (-0.009f)
#define F16_CM_SLOPE  (-0.0135f)   /* per deg alpha (relaxed stability, cg 0.35 cbar) */
#define F16_CMDE      (-0.0165f)   /* per deg elevator */
#define F16_CYB       (-0.0170f)   /* per deg beta */
#define F16_CYDR      (-0.086f)    /* per 30 deg rudder (nose-right positive) */
#define F16_CZQ       28.0f        /* lift due to pitch rate */

#endif
