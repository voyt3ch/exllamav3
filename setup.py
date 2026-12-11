import importlib.util
import os

from setuptools import setup

if torch := importlib.util.find_spec("torch") is not None:
    from torch.utils import cpp_extension
    from torch import version as torch_version

extension_name = "exllamav3_ext"
precompile = "EXLLAMA_NOCOMPILE" not in os.environ
verbose = "EXLLAMA_VERBOSE" in os.environ
ext_debug = "EXLLAMA_EXT_DEBUG" in os.environ

if precompile and not torch:
    print("Cannot precompile unless torch is installed.")
    print("To explicitly JIT install run EXLLAMA_NOCOMPILE= pip install <xyz>")

windows = os.name == "nt"

# Shared with the JIT build; loaded by path because the package is not importable yet
_spec = importlib.util.spec_from_file_location(
    "cuda_flags", os.path.join(os.path.dirname(os.path.abspath(__file__)), "exllamav3", "util", "cuda_flags.py")
)
cuda_flags = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cuda_flags)

extra_cflags = []
extra_cuda_cflags = cuda_flags.cuda_cflags(
    cuda_home = cpp_extension.CUDA_HOME,
    debug = ext_debug,
    hip = bool(torch_version.hip),
) if precompile and torch else []

hip = bool(precompile and torch and torch_version.hip)

if windows and hip:
    # Windows ROCm (TheRock torch wheels): torch compiles the host C++ with $CXX (clang-cl) and the
    # HIP units with hipcc, a clang driver that takes no nvcc options (-Xcompiler) and drops
    # MSVC-style /flags itself. clang-cl has the conforming preprocessor already.
    extra_cflags += ["/O2", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
    extra_cuda_cflags += ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX"]
    if ext_debug:
        extra_cflags += ["/Zi"]
elif windows:
    # NOMINMAX: windows.h otherwise defines min/max function-like macros that break every
    # std::min/std::max call site parsed after it (WIN32_LEAN_AND_MEAN does not suppress them).
    # Defined globally so it holds regardless of include order in any TU.
    # No -std flags here: torch's cpp_extension appends its own (unconditionally on the Windows
    # nvcc path), and a second -std argument is a fatal nvcc error, not an override.
    extra_cflags += ["/Ox", "/Zc:preprocessor", "/DWIN32_LEAN_AND_MEAN", "/DNOMINMAX"]
    extra_cuda_cflags += ["-DWIN32_LEAN_AND_MEAN", "-DNOMINMAX", "-Xcompiler=/Zc:preprocessor"]
    if ext_debug:
        extra_cflags += ["/Zi"]
        extra_cuda_cflags += []
elif torch and torch_version.hip:
    # torch hands the C++ flags to hipcc as well, and -Ofast implies fast-math (see hip_cflags)
    extra_cflags += ["-O3"]
else:
    extra_cflags += ["-Ofast"]
    extra_cuda_cflags += []
    if ext_debug:
        extra_cflags += ["-ftime-report", "-DTORCH_USE_CUDA_DSA"]
        extra_cuda_cflags += []

# nvcc's host compiler; hipcc takes no -ccbin
if not hip and (cuda_host_cxx := os.environ.get("CUDAHOSTCXX")):
    extra_cuda_cflags += ["-ccbin", cuda_host_cxx]

extra_compile_args = {
    "cxx": extra_cflags,
    "nvcc": extra_cuda_cflags,
}

library_dir = "exllamav3"
sources_dir = os.path.join(library_dir, extension_name)
sources = [
    os.path.relpath(path, start=os.path.dirname(os.path.abspath(__file__)))
    for path in cuda_flags.extension_sources(sources_dir, hip = hip)
]

if hip:
    cuda_flags.use_rocm_sdk_devel(cpp_extension)
    extra_cflags += cuda_flags.hip_include_flags(sources_dir, msvc = windows)
    extra_cuda_cflags += cuda_flags.hip_include_flags(sources_dir)

# The ROCm extension calls hipBLAS directly (hgemm.cu, graph.cu). On Windows the linker needs the import library
# of every DLL the extension calls into: cuBLAS and cuBLASLt (igemm_had.cu)
libraries = ["hipblas"] if hip else ["cublas", "cublasLt"] if windows else []
extra_link_args = []

# Windows ROCm: hipcc lowers float <-> _Float16 conversions in host code to compiler-rt calls
# (__truncsfhf2, __extendhfsf2), which MSVC's link.exe does not supply; link clang's builtins library
if hip and windows:
    import glob
    rocm_root = cpp_extension.ROCM_HOME or os.environ.get("ROCM_HOME") or os.environ.get("ROCM_PATH") or ""
    builtins = sorted(glob.glob(os.path.join(rocm_root, "lib", "llvm", "lib", "clang", "*", "lib", "windows", "clang_rt.builtins-x86_64.lib")))
    builtins += sorted(glob.glob(os.path.join(rocm_root, "lib", "llvm", "lib", "clang", "*", "lib", "x86_64-pc-windows-msvc", "clang_rt.builtins.lib")))
    if builtins:
        print(f" -- Linking compiler-rt builtins: {builtins[-1]}")
        extra_link_args.append(builtins[-1])
    else:
        print(" !! clang_rt.builtins not found under the ROCm SDK; float16 conversions may not link")

# Windows, opt-in: CPU MoE kernel units through clang-cl (EXL3_MOE_CLANG_CL, see cuda_flags.clang_cl_for_cpu_units)
if precompile and torch and windows and not hip and (clang_cl := cuda_flags.clang_cl_for_cpu_units()):
    cuda_flags.patch_clang_cl_ninja_file_writer(cpp_extension, clang_cl)
    print(f" -- CPU MoE kernel units compiled with clang-cl: {clang_cl}")

setup_kwargs = (
    {
        "ext_modules": [
            cpp_extension.CUDAExtension(
                extension_name,
                sources,
                extra_compile_args=extra_compile_args,
                libraries=libraries,
                extra_link_args=extra_link_args,
            )
        ],
        "cmdclass": {"build_ext": cpp_extension.BuildExtension},
    }
    if precompile and torch
    else {}
)

setup(
    verbose=verbose,
    **setup_kwargs,
)
