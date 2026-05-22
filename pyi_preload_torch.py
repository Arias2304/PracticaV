import os
import sys
import ctypes


def _add_dll_dir(path):
    if not os.path.isdir(path):
        return
    try:
        os.add_dll_directory(path)
    except (AttributeError, OSError):
        pass
    os.environ["PATH"] = path + os.pathsep + os.environ.get("PATH", "")


base_dir = getattr(sys, "_MEIPASS", os.path.dirname(sys.executable))
torch_lib_dir = os.path.join(base_dir, "torch", "lib")

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
_add_dll_dir(torch_lib_dir)

for dll_name in (
    "libiomp5md.dll",
    "uv.dll",
    "c10.dll",
    "torch_cpu.dll",
    "torch.dll",
):
    dll_path = os.path.join(torch_lib_dir, dll_name)
    if os.path.exists(dll_path):
        try:
            ctypes.WinDLL(dll_path)
        except Exception:
            pass

try:
    import torch  # noqa: F401
except Exception as exc:
    try:
        with open(os.path.join(os.path.dirname(sys.executable), "torch_preload_error.log"), "a", encoding="utf-8") as log:
            log.write(f"base_dir={base_dir}\n")
            log.write(f"torch_lib_dir={torch_lib_dir}\n")
            log.write(f"PATH={os.environ.get('PATH', '')}\n")
            log.write(f"error={exc!r}\n")
    except Exception:
        pass
