# ---------------------------------------------------------------------------
# cnpy
# ---------------------------------------------------------------------------

include(ExternalProject)
find_package(Git REQUIRED)

ExternalProject_Add(
    cnpy_src
    PREFIX "vendor/rogersce/cnpy"
    GIT_REPOSITORY "https://github.com/rogersce/cnpy.git"
    GIT_TAG master
    TIMEOUT 10
    UPDATE_COMMAND "" # 방지: 매번 리빌드
    INSTALL_COMMAND ""
    CMAKE_ARGS
        -DCMAKE_INSTALL_PREFIX=${CMAKE_BINARY_DIR}/vendor/cnpy
        -DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}
        -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
        -DCMAKE_BUILD_TYPE:STRING=${CMAKE_BUILD_TYPE}
)

ExternalProject_Get_Property(cnpy_src source_dir)
ExternalProject_Get_Property(cnpy_src binary_dir)

set(CNPY_INCLUDE_DIR ${source_dir})
set(CNPY_LIBRARY_PATH ${binary_dir}/libcnpy.a)

file(MAKE_DIRECTORY ${CNPY_INCLUDE_DIR})

add_library(cnpy STATIC IMPORTED)
add_dependencies(cnpy cnpy_src)

set_property(TARGET cnpy PROPERTY IMPORTED_LOCATION ${CNPY_LIBRARY_PATH})
set_property(TARGET cnpy APPEND PROPERTY INTERFACE_INCLUDE_DIRECTORIES ${CNPY_INCLUDE_DIR})


find_package(ZLIB REQUIRED)
target_link_libraries(cnpy INTERFACE ZLIB::ZLIB)
