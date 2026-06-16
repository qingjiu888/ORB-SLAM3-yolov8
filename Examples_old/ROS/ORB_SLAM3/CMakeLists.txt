cmake_minimum_required(VERSION 2.4.6)
project(ORB_SLAM3)   # 顶层项目名称

include($ENV{ROS_ROOT}/core/rosbuild/rosbuild.cmake)

rosbuild_init()

# 临时绕过 rosbuild 路径检查，解决 check_same_directories.py 报错
set(ROSBUID_CHECK_PACKAGE_LOCATION OFF CACHE BOOL "Disable rosbuild package location check")

# 添加本地 json.hpp 路径
include_directories(${PROJECT_SOURCE_DIR}/../../../Thirdparty/json)

IF(NOT ROS_BUILD_TYPE)
  SET(ROS_BUILD_TYPE Release)
ENDIF()

MESSAGE("Build type: " ${ROS_BUILD_TYPE})

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}  -Wall  -O3 -march=native ")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall  -O3 -march=native")

# Check C++11 or C++0x support
include(CheckCXXCompilerFlag)
CHECK_CXX_COMPILER_FLAG("-std=c++11" COMPILER_SUPPORTS_CXX11)
CHECK_CXX_COMPILER_FLAG("-std=c++0x" COMPILER_SUPPORTS_CXX0X)
if(COMPILER_SUPPORTS_CXX11)
   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++11")
   add_definitions(-DCOMPILEDWITHC11)
   message(STATUS "Using flag -std=c++11.")
elseif(COMPILER_SUPPORTS_CXX0X)
   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++0x")
   add_definitions(-DCOMPILEDWITHC0X)
   message(STATUS "Using flag -std=c++0x.")
else()
   message(FATAL_ERROR "The compiler ${CMAKE_CXX_COMPILER} has no C++11 support. Please use a different C++ compiler.")
endif()

LIST(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/../../../cmake_modules)

# OpenCV
find_package(OpenCV 3.2.0 QUIET)
if(NOT OpenCV_FOUND)
   find_package(OpenCV 2.4.3 QUIET)
   if(NOT OpenCV_FOUND)
      message(FATAL_ERROR "OpenCV > 2.4.3 not found.")
   endif()
endif()

# 其他依赖
find_package(Eigen3 3.1.0 REQUIRED)
find_package(Pangolin REQUIRED)
find_package(PCL 1.8 REQUIRED)
find_package(octomap REQUIRED)

# ROS依赖
find_package(catkin REQUIRED COMPONENTS 
  roscpp
  rospy
  sensor_msgs
  message_generation
  tf
)

# Include directories
include_directories(
  ${PROJECT_SOURCE_DIR}
  ${PROJECT_SOURCE_DIR}/../../../
  ${PROJECT_SOURCE_DIR}/../../../include
  ${PROJECT_SOURCE_DIR}/../../../include/CameraModels
  ${Pangolin_INCLUDE_DIRS}
  ${PCL_INCLUDE_DIRS} 
  ${OCTOMAP_INCLUDE_DIRS}
)

# Library list
set(LIBS 
  ${OpenCV_LIBS} 
  ${EIGEN3_LIBS}
  ${Pangolin_LIBRARIES}
  ${PCL_LIBRARIES}
  ${PROJECT_SOURCE_DIR}/../../../Thirdparty/DBoW2/lib/libDBoW2.so
  ${PROJECT_SOURCE_DIR}/../../../Thirdparty/g2o/lib/libg2o.so
  ${PROJECT_SOURCE_DIR}/../../../lib/libORB_SLAM3.so
  -lboost_system
  ${OCTOMAP_LIBRARIES}
)

# ----------------- ROS Nodes -----------------

rosbuild_add_executable(Mono
  src/ros_mono.cc
)
target_link_libraries(Mono ${LIBS})

rosbuild_add_executable(MonoAR
  src/AR/ros_mono_ar.cc
  src/AR/ViewerAR.h
  src/AR/ViewerAR.cc
)
target_link_libraries(MonoAR ${LIBS})

rosbuild_add_executable(Stereo
  src/ros_stereo.cc
)
target_link_libraries(Stereo ${LIBS})

rosbuild_add_executable(RGBD
  src/ros_rgbd.cc
)
target_link_libraries(RGBD ${LIBS})

rosbuild_add_executable(Mono_Inertial
  src/ros_mono_inertial.cc
)
target_link_libraries(Mono_Inertial ${LIBS})

rosbuild_add_executable(Stereo_Inertial
  src/ros_stereo_inertial.cc
)
target_link_libraries(Stereo_Inertial ${LIBS})

rosbuild_add_executable(RGBD_Octree
  src/ros_rgbd_octree.cc
)
target_link_libraries(RGBD_Octree ${LIBS})

rosbuild_add_executable(RGBD_dataset
  src/ros_rgbd_dataset.cc
)
target_link_libraries(RGBD_dataset ${LIBS})

