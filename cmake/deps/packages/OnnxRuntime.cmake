# Version comes from versions.env via cmake/versions.cmake.
#
# Source: the NuGet package `Microsoft.ML.OnnxRuntime`, which still ships the CPU
# headers and native libraries. The GitHub release assets this used to download
# have been unavailable since 2026-11-17 (the repository returns 404), while the
# NuGet flat container serves the same pinned binaries. The package is a flat
# zip, so the resolver aliases build/native/include to include/ and the platform
# runtime directory to lib/, giving the same layout the old tarball had and the
# layout a user-supplied ONNXRUNTIME_ROOTDIR is expected to provide.
set(_onnxruntime_version "${ONNX_RUNTIME_VERSION}")
string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _onnxruntime_processor)

if(_onnxruntime_processor MATCHES "^(x86_64|amd64)$")
    set(_onnxruntime_arch "x64")
elseif(_onnxruntime_processor MATCHES "^(aarch64|arm64)$")
    set(_onnxruntime_arch "arm64")
else()
    set(_onnxruntime_arch "")
endif()

set(_onnxruntime_platform "")
set(_onnxruntime_library "")
set(_onnxruntime_runtime_libs "")
set(_onnxruntime_aliases "")
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    set(_onnxruntime_platform "linux")
    # libonnxruntime.so carries SONAME libonnxruntime.so.1, so the loader needs
    # that name next to it; the alias below creates it inside the real directory.
    set(_onnxruntime_library "lib/libonnxruntime.so")
    set(_onnxruntime_runtime_libs "lib/libonnxruntime.so;lib/libonnxruntime.so.1")
    set(_onnxruntime_aliases
        "include=build/native/include"
        "lib=runtimes/linux-${_onnxruntime_arch}/native"
        "lib/libonnxruntime.so.1=lib/libonnxruntime.so")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Windows")
    set(_onnxruntime_platform "win")
    set(_onnxruntime_library "lib/onnxruntime.lib")
    set(_onnxruntime_runtime_libs "lib/onnxruntime.dll")
    set(_onnxruntime_aliases
        "include=build/native/include"
        "lib=runtimes/win-${_onnxruntime_arch}/native")
elseif(CMAKE_SYSTEM_NAME STREQUAL "Darwin")
    # No downloadable package for Darwin; a supplied prefix uses these names.
    set(_onnxruntime_library "lib/libonnxruntime.dylib")
    set(_onnxruntime_runtime_libs "lib/libonnxruntime.dylib")
else()
    # No downloadable package for this platform; a supplied prefix uses this name.
    set(_onnxruntime_library "lib/libonnxruntime${CMAKE_SHARED_LIBRARY_SUFFIX}")
    set(_onnxruntime_runtime_libs "${_onnxruntime_library}")
endif()

# Catalog loading must not require support for a bundled download. ROOT and
# package-manager providers remain available; the resolver reports failure
# only when the dependency is requested and no provider can resolve it.
set(_onnxruntime_acquire ROOT)
set(_onnxruntime_archive "")
set(_onnxruntime_url "")
if(_onnxruntime_platform AND _onnxruntime_arch)
    set(_onnxruntime_acquire DOWNLOAD)
    set(_onnxruntime_archive "microsoft.ml.onnxruntime.${_onnxruntime_version}")
    set(_onnxruntime_url
        "https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${_onnxruntime_version}/${_onnxruntime_archive}.nupkg")
endif()

deps_declare(OnnxRuntime
    REQUIRED              TRUE
    DEFINITIONS           USE_ONNX_RUNTIME
    APT                   OFF
    CONAN                 "onnxruntime/${_onnxruntime_version}"
    VCPKG                 "onnxruntime"
    PROVIDED_ACQUIRE      "${_onnxruntime_acquire}"
    PROVIDED_URL          "${_onnxruntime_url}"
    PROVIDED_VERSION      "${_onnxruntime_version}"
    PROVIDED_SUBDIR       "onnxruntime-${_onnxruntime_version}-nuget"
    PROVIDED_ARCHIVE_HAS_ROOT FALSE
    PROVIDED_INCLUDE      "include"
    PROVIDED_LIBRARY      "${_onnxruntime_library}"
    PROVIDED_HEADER_GUARD "include/onnxruntime_cxx_api.h"
    PROVIDED_RUNTIME_LIBS "${_onnxruntime_runtime_libs}"
    PROVIDED_FILE_ALIASES "${_onnxruntime_aliases}"
    PROVIDED_ROOT_CACHE   "ONNXRUNTIME_ROOTDIR"
    PROVIDED_ROOT_VARS    "ONNXRUNTIME_ROOTDIR;OnnxRuntime_ROOT"
)
