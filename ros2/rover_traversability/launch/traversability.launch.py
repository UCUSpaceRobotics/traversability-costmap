"""Live traversability map: traversability_node with config/traversability.yaml. See README.md.

Needs the ZED 2i in record mode (cameras.launch.py zed2i_mode:=record, the mode the training data was
recorded in) and rover.launch.py (odometry, TF).

Namespace: pushes rover_namespace (default $ROVER_NAMESPACE or 'rover'), so it works when run on its own;
a launch that already pushed it includes this with rover_namespace:=''.

    ros2 launch rover_traversability traversability.launch.py
    ros2 launch rover_traversability traversability.launch.py checkpoint:=checkpoints/other.ckpt
    ros2 launch rover_traversability traversability.launch.py precision:=fp16   # mixed precision on the GPU: faster
    ros2 launch rover_traversability traversability.launch.py max_frame_gap:=1.0 pixel_step:=2   # fewer restarts, lighter
    ros2 launch rover_traversability traversability.launch.py compare_checkpoint:=checkpoints/compare.ckpt   # two models
    ros2 launch rover_traversability traversability.launch.py params_file:=/path/to/my.yaml
    ros2 launch rover_traversability traversability.launch.py replay:=true   # recorded bag, see README.md
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, GroupAction, OpaqueFunction
from launch.substitutions import EnvironmentVariable, LaunchConfiguration
from launch_ros.actions import Node, PushRosNamespace

# Launch arguments that override the parameter of the same name when not empty.
OVERRIDES = ('repo_root', 'checkpoint', 'compare_checkpoint', 'device', 'precision',
             'max_frame_gap', 'pixel_step', 'max_rate_hz')
NUMBERS = ('max_frame_gap', 'pixel_step', 'max_rate_hz')   # given as text, passed to the node as numbers


def _nodes(context):
    parameters = [LaunchConfiguration('params_file').perform(context)]
    overrides = {name: LaunchConfiguration(name).perform(context) for name in OVERRIDES}
    parameters.append({k: (float(v) if k in NUMBERS and k != 'pixel_step' else int(v) if k == 'pixel_step' else v)
                       for k, v in overrides.items() if v})
    if LaunchConfiguration('replay').perform(context) == 'true':
        # A recorded bag has only the compressed images, and its time comes from `ros2 bag play --clock`.
        parameters.append({'input_compressed': True, 'use_sim_time': True})
    node = Node(
        package='rover_traversability',
        executable='traversability_node',
        name='traversability',
        parameters=parameters,
        output='screen',
        emulate_tty=True,
    )
    namespace = LaunchConfiguration('rover_namespace').perform(context)
    return [GroupAction(([PushRosNamespace(namespace)] if namespace else []) + [node])]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'rover_namespace',
            default_value=EnvironmentVariable('ROVER_NAMESPACE', default_value='rover'),
            description="Namespace to push; '' when the including launch already did"),
        DeclareLaunchArgument(
            'params_file',
            default_value=os.path.join(get_package_share_directory('rover_traversability'),
                                       'config', 'traversability.yaml'),
            description='Node parameters (see the file for each one)'),
        DeclareLaunchArgument(
            'replay', default_value='false',
            description='true = play back a recorded bag: compressed image topics and simulated time'),
        *[DeclareLaunchArgument(name, default_value='', description=f"Override parameter {name}; '' = from params_file")
          for name in OVERRIDES],
        OpaqueFunction(function=_nodes),
    ])
