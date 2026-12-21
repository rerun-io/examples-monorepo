"""GSI's RoboCap-10k release, read by the gsi-robocap dataset.

``source`` reads GSI's rrds (cameras, SLAM, hands, calibration) and turns them into exoego:v2 base chunks;
``layers`` writes the base, pose and projections layers from one episode.
"""
