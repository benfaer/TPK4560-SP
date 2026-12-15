"""Every parameter of MMCN, with the values used for all runs in the report (Appendix, Parameters of MMCN)."""

import numpy as np

# ---------------------------------------------------------------- graph and solver
GRAPH = dict(
    kf_dt=0.5,                  # s, time between states
    lag=20.0,                   # s, fixed-lag window
    relin_threshold=0.01,       # iSAM2 inside the fixed-lag smoother
    relin_skip=1,
    factorization="QR",
    huber=1.345,                # Huber threshold of the manager factors, in standard deviations
)

# ---------------------------------------------------------------- inertial backbone
BACKBONE = dict(
    accel_nd=1.4e-3,            # m/s^2/sqrt(Hz), accelerometer noise density (VN-100 class)
    att_sigma_deg=0.2,          # deg, AHRS roll and pitch noise
    att_hz=20.0,                # Hz, AHRS rate
    accel_rw=3e-5,              # m/s^3/sqrt(Hz), accelerometer bias random walk
    bias_prior=0.05,            # m/s^2
    v0_sigma=0.05,              # m/s, initial velocity prior
    x0_sigma_xy=0.01,           # m, initial position prior (horizontal)
    psi_fixed_deg=0.01,         # deg, initial heading offset prior
    psi_rw_deg=0.005,           # deg/sqrt(s), heading offset random walk
    drift_prior_dps=10.0 / 3600,        # deg/s, drift rate prior (10 deg/h, VN-100 datasheet)
    drift_rw_dps=10.0 / 3600 / 60,      # deg/s/sqrt(s), drift rate random walk
    depth_sigma=0.05,           # m, depth noise
    depth_max_age=1.0,          # s, a depth older than this gets a larger sigma
    depth_stale_growth=0.05,    # m per s of age beyond depth_max_age
    nav_every=10,               # the navigation track keeps every 10th IMU sample
)
GRAVITY = np.array([0.0, 0.0, 9.807])   # m/s^2, down positive

# ---------------------------------------------------------------- simulated AHRS (VN-100, gyro only)
AHRS = dict(
    rate_hz=20.0,
    sigma_deg=(0.2, 0.2, 0.5),          # white noise on roll, pitch and heading
    b0_dps=5.0 / 3600,                  # constant gyro bias, the same in every seed
    inst_dps=5.0 / 3600,                # bias instability, as a slow random walk over an hour
    arw=0.0035,                         # deg/s/sqrt(Hz), angle random walk
)
LEVER_GT = np.array([-0.21, 0.0, 0.0])  # m, ground truth node (pressure sensor) in the body frame

# ---------------------------------------------------------------- camera manager
CAMERA = dict(
    kf_dt=1.0,                  # s, keyframe interval
    max_dt=0.06,                # s, an image must be this close to the state
    min_tracked=30,             # tracked map points, fewer is a bad keyframe
    sigma_t=0.03,               # m, translation noise ...
    sigma_rel=0.03,             # ... plus 3 % of the distance
    sigma_th_deg=0.5,           # deg, heading noise
    health_window=2.0,          # s
    health_bad_frac=0.5,        # unhealthy when more than this share of keyframes is bad
    health_recover=2.0,         # s without a bad keyframe to be healthy again
    gate_window=10.0,           # s, window T_g of the gyro check
    gyro_nd=6.1e-5,             # rad/s/sqrt(Hz), gyro noise density (0.0035 deg/s/sqrt(Hz))
    gyro_b0=np.radians(0.05),   # rad/s, unknown turn-on bias of the gyro
    gate_p=0.99,                # threshold 2.58 sigma
)
# camera (left) in the body frame FRD, camera axes x right, y down, z forward
R_BC = np.array([[0, 0, 1], [1, 0, 0], [0, 1, 0]], float)
P_BC = np.array([0.159, 0.0447, 0.0])

# ---------------------------------------------------------------- FLS and its manager
FLS = dict(
    fov_deg=120.0,              # horizontal field of view
    pitch_deg=10.0,             # the beam points this far down
    lever=np.array([0.09, 0.04, -0.11]),    # m, sonar in the body frame FRD
    bearing_sign=1.0,           # bearing grows with the image column
)
CFAR = dict(
    guard=4,                    # guard cells on each side
    train=16,                   # training cells on each side
    pfa=1e-3,                   # false alarm probability, alpha = N (pfa^(-1/N) - 1) = 8.6
    abs_thr=30,                 # floor, of 255
    min_range=0.3,              # m
    voxel=0.05,                 # m, thinning grid
)
FLS_MANAGER = dict(
    kf_dt=2.0,                  # s, keyframe interval
    max_dt=0.06,                # s, a frame must be this close to the state
    min_points=40,              # points needed for a keyframe
    submap=5,                   # keyframes in the local map
    submap_radius=8.0,          # m
    max_dz=1.0,                 # m, depth difference allowed in the local map and between keyframes
    submap_max_points=900,
    sigma=0.05,                 # m, point noise in ICP (Cauchy scale)
    corr=8.0,                   # neighbouring points are correlated: information divided by this
    deg_thr=0.08,               # degenerate if the normalised eigenvalue is below this
    min_overlap=0.3,            # share of the scan within 20 cm of the map
    min_matches=40,
    max_median=0.03,            # m, median residual
    t_floor=0.05,               # m, translation noise floor
    th_floor_deg=0.5,           # deg, heading noise floor
)
ICP = dict(
    iters=40,
    trim=0.7,                   # share of the matches kept in each iteration
    dmax=0.4,                   # m, matching distance at the start ...
    dmin=0.10,                  # ... shrinking to this
    shrink=0.85,
    min_map_points=30,          # map points with a normal
    min_matches=20,
)
