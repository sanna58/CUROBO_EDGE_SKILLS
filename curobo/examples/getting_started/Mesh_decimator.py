# import trimesh

# mesh = trimesh.load("/home/sanna58/curobo/ros2_ws/src/Universal_Robots_ROS2_Description/meshes/ur15/visual/hande.dae", force="mesh")
# print("Original faces:", len(mesh.faces))

# simplified = mesh.simplify_quadric_decimation(face_count=1000)
# simplified.export("/home/sanna58/curobo/ros2_ws/src/Universal_Robots_ROS2_Description/meshes/ur15/visual/hande_simplified.dae")
# print("Simplified faces:", len(simplified.faces))

import trimesh
mesh = trimesh.load("/home/sanna58/curobo/ros2_ws/src/Universal_Robots_ROS2_Description/meshes/ur15/visual/io_coupler.dae", force="mesh")
print("Watertight:", mesh.is_watertight)
print("Winding consistent:", mesh.is_winding_consistent)
print("Volume:", mesh.volume)
mesh.fill_holes()
mesh.fix_normals()
print("Watertight after repair:", mesh.is_watertight)
# mesh.export("/home/sanna58/curobo/ros2_ws/src/Universal_Robots_ROS2_Description/meshes/ur15/visual/io_coupler_visual_simplified_repaired.obj")