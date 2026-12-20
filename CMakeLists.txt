cmake_minimum_required(VERSION 3.20)
project(JAW LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

enable_testing()

# ----------------------------------------------------------------------------
# jaw_core: platform-independent C++17 tracking math, decoding, and protocol
# ----------------------------------------------------------------------------
set(JAW_CORE_SOURCES
    src/core/logger.cpp
    src/core/one_euro_filter.cpp
    src/core/image_ops.cpp
    src/core/mediapipe_decode.cpp
    src/core/bone_solver.cpp
    src/core/gait_detector.cpp
    src/core/tracking_stabilizer.cpp
    src/core/udp_protocol.cpp
    src/core/signal_sender.cpp
)

add_library(jaw_core STATIC ${JAW_CORE_SOURCES})
target_include_directories(jaw_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/src)
if(WIN32)
    target_link_libraries(jaw_core PUBLIC ws2_32)
endif()

if(MSVC)
    target_compile_options(jaw_core PRIVATE /W4 /permissive- /EHsc)
    target_compile_definitions(jaw_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN _CRT_SECURE_NO_WARNINGS)
else()
    target_compile_options(jaw_core PRIVATE -Wall -Wextra -Wpedantic)
    target_compile_definitions(jaw_core PUBLIC NOMINMAX WIN32_LEAN_AND_MEAN)
endif()

# ----------------------------------------------------------------------------
# jaw_tests: unit tests for jaw_core and Winsock2 UDP loopback
# ----------------------------------------------------------------------------
add_executable(jaw_tests tests/test_core.cpp)
target_link_libraries(jaw_tests PRIVATE jaw_core)
if(MSVC)
    target_compile_options(jaw_tests PRIVATE /W4 /permissive- /EHsc)
else()
    target_compile_options(jaw_tests PRIVATE -Wall -Wextra -Wpedantic)
    target_link_options(jaw_tests PRIVATE -static-libstdc++ -static-libgcc -Wl,-Bstatic -lunwind -Wl,-Bdynamic)
endif()
add_test(NAME jaw_tests COMMAND jaw_tests)

# ----------------------------------------------------------------------------
# Optional targets enabled once engine/app sources exist
# ----------------------------------------------------------------------------
option(JAW_BUILD_APP "Build jaw_engine, jaw.exe, and jaw_monitor.exe" ON)
set(JAW_ORT_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/onnxruntime")

if(JAW_BUILD_APP AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/engine/onnx_pose_engine.cpp")
    if(NOT EXISTS "${JAW_ORT_DIR}/include/onnxruntime_c_api.h")
        message(FATAL_ERROR "ONNX Runtime not found in ${JAW_ORT_DIR}. Run scripts/setup.ps1 first.")
    endif()

    add_library(jaw_engine STATIC
        src/engine/onnx_pose_engine.cpp
        src/engine/camera_mf.cpp
        src/engine/tracking_pipeline.cpp
    )
    target_include_directories(jaw_engine PUBLIC
        ${CMAKE_CURRENT_SOURCE_DIR}/src
        ${JAW_ORT_DIR}/include
    )
    target_link_libraries(jaw_engine PUBLIC
        jaw_core
        "${JAW_ORT_DIR}/lib/onnxruntime.lib"
        mf
        mfplat
        mfreadwrite
        mfuuid
        ole32
        oleaut32
        uuid
        shlwapi
    )
    if(MSVC)
        target_compile_options(jaw_engine PRIVATE /W4 /permissive- /EHsc)
    else()
        target_compile_options(jaw_engine PRIVATE -Wall -Wextra)
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/app/monitor_main.cpp")
        add_executable(jaw_monitor src/app/monitor_main.cpp)
        target_link_libraries(jaw_monitor PRIVATE jaw_core)
        if(MSVC)
            target_compile_options(jaw_monitor PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(jaw_monitor PRIVATE -Wall -Wextra)
            target_link_options(jaw_monitor PRIVATE -static-libstdc++ -static-libgcc -Wl,-Bstatic -lunwind -Wl,-Bdynamic)
        endif()
    endif()

    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/app/main_win32.cpp")
        set_source_files_properties(assets/jaw.rc PROPERTIES OBJECT_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/assets/jaw.ico")
        add_executable(jaw WIN32
            src/app/renderer_gdi.cpp
            src/app/viewport3d.cpp
            src/app/main_win32.cpp
            assets/jaw.rc
        )
        target_link_libraries(jaw PRIVATE
            jaw_engine
            jaw_core
            gdi32
            user32
            comctl32
            shell32
            dwmapi
            msimg32
        )
        if(MSVC)
            target_compile_options(jaw PRIVATE /W4 /permissive- /EHsc)
        else()
            target_compile_options(jaw PRIVATE -Wall -Wextra)
            target_link_options(jaw PRIVATE -municode -static-libstdc++ -static-libgcc -Wl,-Bstatic -lunwind -Wl,-Bdynamic)
        endif()

        # Copy runtime DLLs beside jaw.exe
        foreach(dll_name onnxruntime.dll onnxruntime_providers_shared.dll DirectML.dll)
            if(EXISTS "${JAW_ORT_DIR}/bin/${dll_name}")
                add_custom_command(TARGET jaw POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        "${JAW_ORT_DIR}/bin/${dll_name}"
                        "$<TARGET_FILE_DIR:jaw>/${dll_name}"
                )
            endif()
        endforeach()
    endif()
endif()
