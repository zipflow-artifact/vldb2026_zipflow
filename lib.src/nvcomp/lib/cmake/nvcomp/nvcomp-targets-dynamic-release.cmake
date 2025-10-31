#----------------------------------------------------------------
# Generated CMake target import file for configuration "Release".
#----------------------------------------------------------------

# Commands may need to know the format version.
set(CMAKE_IMPORT_FILE_VERSION 1)

# Import target "nvcomp::nvcomp" for configuration "Release"
set_property(TARGET nvcomp::nvcomp APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libnvcomp.so.4.0.1.0"
  IMPORTED_SONAME_RELEASE "libnvcomp.so.4"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp "${_IMPORT_PREFIX}/lib/libnvcomp.so.4.0.1.0" )

# Import target "nvcomp::nvcomp_cpu" for configuration "Release"
set_property(TARGET nvcomp::nvcomp_cpu APPEND PROPERTY IMPORTED_CONFIGURATIONS RELEASE)
set_target_properties(nvcomp::nvcomp_cpu PROPERTIES
  IMPORTED_LOCATION_RELEASE "${_IMPORT_PREFIX}/lib/libnvcomp_cpu.so.4.0.1.0"
  IMPORTED_SONAME_RELEASE "libnvcomp_cpu.so.4"
  )

list(APPEND _cmake_import_check_targets nvcomp::nvcomp_cpu )
list(APPEND _cmake_import_check_files_for_nvcomp::nvcomp_cpu "${_IMPORT_PREFIX}/lib/libnvcomp_cpu.so.4.0.1.0" )

# Commands beyond this point should not need to know the version.
set(CMAKE_IMPORT_FILE_VERSION)
