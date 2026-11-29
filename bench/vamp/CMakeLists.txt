cmake_minimum_required(VERSION 3.18)
project(tenkai_vamp LANGUAGES CXX)

include(FetchContent)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
FetchContent_Declare(nigh
  GIT_REPOSITORY https://github.com/KavrakiLab/nigh.git
  GIT_TAG 97130999440647c204e0265d05a997dbd8da4e70
  SOURCE_SUBDIR src
)
FetchContent_Declare(pdqsort
  GIT_REPOSITORY https://github.com/orlp/pdqsort.git
  GIT_TAG b1ef26a55cdb60d236a5cb199c4234c704f46726
)
FetchContent_MakeAvailable(nigh pdqsort)

add_library(tenkai_vamp SHARED bindings.cpp)
set(VAMP_ROBOT Fetch CACHE STRING "VAMP robot class")
string(TOLOWER "${VAMP_ROBOT}" VAMP_ROBOT_HEADER_NAME)
target_compile_features(tenkai_vamp PRIVATE cxx_std_17)
target_include_directories(tenkai_vamp PRIVATE
  "${VAMP_OVERLAY}" "${CMAKE_CURRENT_SOURCE_DIR}" "${VAMP_INCLUDE}"
  "${nigh_SOURCE_DIR}/src" "${pdqsort_SOURCE_DIR}"
)
target_link_libraries(tenkai_vamp PRIVATE Eigen3::Eigen)
target_compile_definitions(tenkai_vamp PRIVATE
  VAMP_MOTION_DENSITY=${VAMP_MOTION_DENSITY}
  VAMP_ROBOT_TYPE=vamp::robots::${VAMP_ROBOT}
  VAMP_ROBOT_HEADER="vamp/robots/${VAMP_ROBOT_HEADER_NAME}.hh"
)
target_compile_options(tenkai_vamp PRIVATE
  -O3 -Wno-ignored-attributes
  -fno-math-errno -fno-signed-zeros -fno-trapping-math -fno-rounding-math -ffp-contract=fast
)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64")
  target_compile_options(tenkai_vamp PRIVATE -march=native -mavx2 -fassociative-math)
else()
  target_compile_options(tenkai_vamp PRIVATE -mcpu=native)
endif()
