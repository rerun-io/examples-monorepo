"""GSI's releases, shared by the gsi-six-view (partner edition) and gsi-robocap (public RoboCap-10k) datasets.

``source`` reads GSI's rrds (cameras, SLAM, hands, calibration) and turns them into exoego:v2 base chunks;
``layers`` writes the base, pose and projections layers from one episode. Each dataset adds its own download.
"""
