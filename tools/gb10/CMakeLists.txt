cmake_minimum_required(VERSION 3.24)
project(gufo_gb10 LANGUAGES CXX CUDA)
if(NOT CMAKE_SYSTEM_NAME STREQUAL "Linux" OR NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$")
  message(FATAL_ERROR "Gufo GB10 requires Linux ARM64")
endif()
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
find_package(OpenMP REQUIRED)
find_package(ICU REQUIRED COMPONENTS uc)
find_program(CARGO cargo REQUIRED)
get_filename_component(root "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
set(rust "${CMAKE_CURRENT_BINARY_DIR}/rust/release/libgufo_gguf.a")
add_custom_target(gguf_parser
  COMMAND "${CARGO}" rustc --locked --release --target-dir "${CMAKE_CURRENT_BINARY_DIR}/rust"
          -p gufo-gguf --crate-type staticlib
  BYPRODUCTS "${rust}" WORKING_DIRECTORY "${root}" VERBATIM)

set(q "${root}/src/families/qwen")
add_executable(gufo main.cpp matvec.cu
  ${q}/qwen4exp_model/config.cpp ${q}/qwen4exp_model/reference.cpp
  ${q}/qwen4exp_model/ngram.cpp ${q}/qwen4exp_model/rope_scaling.cpp
  ${q}/qwen4exp_model/weights.cpp ${q}/qwen4exp_model/cpu_ops.cpp
  ${q}/text/tokenizer.cpp ${q}/vision/prompt.cpp
  ${root}/src/formats/gguf/cpp/gguf_reader.cpp
  ${root}/src/platform/os/mapped_file.cpp ${root}/src/platform/os/fs_posix.cpp
  ${root}/src/runtime/quant/ggml_dequant.cpp)
add_dependencies(gufo gguf_parser)
set_target_properties(gufo PROPERTIES CUDA_ARCHITECTURES 121-real CUDA_RUNTIME_LIBRARY Static)
target_include_directories(gufo PRIVATE ${root} ${root}/include
  ${root}/src/formats/gguf/include ${root}/src/platform/ffi/include)
target_compile_options(gufo PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-ffunction-sections;-fdata-sections>)
target_compile_definitions(gufo PRIVATE GUFO_GB10 GUFO_VERSION="${GUFO_VERSION}")
target_link_options(gufo PRIVATE -Wl,--gc-sections)
target_link_libraries(gufo PRIVATE OpenMP::OpenMP_CXX ICU::uc "${rust}" dl)
enable_testing()
add_test(NAME gb10_matvec COMMAND gufo diagnose)
install(TARGETS gufo RUNTIME DESTINATION bin)
install(FILES ${root}/LICENSE DESTINATION .)
