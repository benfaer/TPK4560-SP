"""MMCN, Multi-Modal Cave Navigation.

An estimator for a small ROV in an underwater cave with the structure of MIMOSA. An inertial backbone
(IMU, AHRS and pressure sensor) links the states of one factor graph. A camera manager (ORB-SLAM3) and an
FLS manager (SOCA-CFAR and ICP) each check their own data and add relative factors to the graph. The graph
is solved with a fixed-lag smoother.

Modules
    config          every parameter, with the values used in the report
    geometry        small rotation helpers
    factors         noise models and the custom factors of the graph
    smoother        the fixed-lag smoother
    health          health state of a manager
    data            reading a simulator run and making the AHRS
    backbone        IMU preintegration, AHRS attitude and the navigation track
    camera_manager  ORB-SLAM3 relative motion, its checks and the gyro check
    fls_detector    SOCA-CFAR on the sonar images and the points in the body frame
    registration    point-to-line ICP and the information of a registration
    fls_manager     FLS keyframes, local map, checks, degenerate directions and factors
    estimator       the main loop
"""
