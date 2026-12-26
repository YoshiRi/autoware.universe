cmake_minimum_required(VERSION 3.8)
project(autoware_tracking_object_merger VERSION 1.0.0)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic -Werror -Wconversion)
endif()

find_package(autoware_cmake REQUIRED)
autoware_package()


# find dependencies
find_package(eigen3_cmake_module REQUIRED)
find_package(Eigen3 REQUIRED)
# uncomment the following section in order to fill in
# further dependencies manually.
# find_package(<dependency> REQUIRED)

include_directories(
  SYSTEM
    ${EIGEN3_INCLUDE_DIR}
)

ament_auto_add_library(${PROJECT_NAME} SHARED
  src/association/data_association.cpp
  src/association/solver/mu_successive_shortest_path_wrapper.cpp
  src/decorative_tracker_merger_node.cpp
  src/utils/utils.cpp
  src/utils/tracker_state.cpp
)

target_link_libraries(${PROJECT_NAME}
  Eigen3::Eigen
)

autoware_agnocast_wrapper_register_node(${PROJECT_NAME}
  PLUGIN "autoware::tracking_object_merger::DecorativeTrackerMergerNode"
  EXECUTABLE decorative_tracker_merger_node
  ROS2_EXECUTOR SingleThreadedExecutor
  AGNOCAST_EXECUTOR AgnocastOnlyCallbackIsolatedExecutor
)

# Experimental merger. Keep the existing component and launch defaults unchanged.
add_library(track_merger_core INTERFACE)
target_include_directories(track_merger_core INTERFACE
  "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>"
)
target_compile_features(track_merger_core INTERFACE cxx_std_17)

add_executable(track_merger_node src/track_merger_node.cpp)
ament_target_dependencies(track_merger_node rclcpp autoware_perception_msgs mussp)
target_link_libraries(track_merger_node track_merger_core)
install(TARGETS track_merger_node DESTINATION lib/${PROJECT_NAME})

if(BUILD_TESTING)
  add_executable(merger_scenarios test/merger_scenarios.cpp)
  target_link_libraries(merger_scenarios track_merger_core)
  add_test(NAME merger_scenarios COMMAND merger_scenarios)

  add_executable(merger_components test/merger_components.cpp)
  target_link_libraries(merger_components track_merger_core)
  add_test(NAME merger_components COMMAND merger_components)

  add_executable(lidar_radar_core_test test/lidar_radar.cpp)
  target_link_libraries(lidar_radar_core_test track_merger_core)
  add_test(NAME lidar_radar_core_test COMMAND lidar_radar_core_test)

  add_executable(lidar_radar_pipeline_test test/lidar_radar_pipeline.cpp)
  target_link_libraries(lidar_radar_pipeline_test ${PROJECT_NAME} track_merger_core)
  add_test(NAME lidar_radar_pipeline_test COMMAND lidar_radar_pipeline_test)
endif()

autoware_ament_auto_package(INSTALL_TO_SHARE
  launch
  config
)
