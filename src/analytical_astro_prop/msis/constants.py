"""The constants of NRLMSISE-00, the original's approximations included."""

# the model's own constants, approximations included
DEG_TO_RAD = 1.74533e-2
DAY_TO_RAD = 1.72142e-2
HOUR_TO_RAD = 0.2618
SEC_TO_RAD = 7.2722e-5
LAT_REF = 45.0
G_REF = 980.616
AMU = 1.66e-27
R_GAS = 831.4
H_MASS, HE_MASS, N_MASS, O_MASS, AR_MASS = 1.0, 4.0, 14.0, 16.0, 40.0
N2_MASS, O2_MASS = 2 * N_MASS, 2 * O_MASS
FLUX_REF = 150.0
ZN1 = (123.435, 110.0, 100.0, 90.0, 72.5)
ZN2 = (72.5, 55.0, 45.0, 32.5)
ZN3 = (32.5, 20.0, 15.0, 10.0, 0.0)
ZMIX = 62.5
EXP_MAX = 50.0          # the cap on the exponentials (Orekit's MIN_TEMP)

SPECIES = ("He", "O", "N2", "O2", "Ar", "H", "N", "anomalous O")

ALPHA = (-0.38, 0.0, 0.0, 0.0, 0.17, 0.0, -0.38, 0.0, 0.0)
ALTL = (200.0, 300.0, 160.0, 250.0, 240.0, 450.0, 320.0, 450.0)

# the heights (km) at which the model switches branch, so that its density jumps (at
# ZN1[0], where the exospheric temperature's variations start, and where the mixing
# corrections of a species stop) or kinks
BRANCH_HEIGHTS = (ZN3[0], ZMIX, ZN2[0], ZN1[0], ALTL[2], ALTL[0], ALTL[4], ALTL[3], ALTL[1],
                  ALTL[6], ALTL[5])
