# PGDT-for-Inverse-Kinematics
Instead of using a traditional inverse kinematics (IK) solver to compute the joint angles for a desired (x, y, z) pose, you can use the UR5's Denavit–Hartenberg (DH) parameters to generate a dataset that captures the robot's kinematic constraints and reachable workspace. This dataset is then used to train an AI model.
