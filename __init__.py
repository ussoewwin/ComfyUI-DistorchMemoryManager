import sys
import os
import torch
import gc
import logging

try:
    from .nodes import device_backend
except Exception as _backend_err:
    device_backend = None
    print(f"[ComfyUI-VRAM-Manager] WARNING: backend capability module unavailable: {_backend_err}")

__version__ = "2.5.8"

# Ensure ComfyUI root is on sys.path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', '..'))

_SAGE160_LOGGED = set()
_GQA_NOTED = set()


def _install_sage_attention_noise_guard():
    """
    External runtime patch:
    suppress repeated unsupported head_dim=160 sage-attention errors
    without editing ComfyUI core files.
    """
    global _SAGE160_LOGGED

    try:
        from comfy.ldm.modules import attention as comfy_attention
    except Exception as e:
        print(f"[ComfyUI-VRAM-Manager] WARNING: failed to import attention module for patch: {e}")
        return

    original_wrapped = getattr(comfy_attention, "attention_sage", None)
    if original_wrapped is None:
        print("[ComfyUI-VRAM-Manager] WARNING: attention_sage not found; skip patch")
        return

    if getattr(original_wrapped, "_dm_sage160_guard", False):
        return

    try:
        import comfy.ops as _comfy_ops
    except Exception as e_ops:
        _comfy_ops = None
        print(
            "[ComfyUI-VRAM-Manager] WARNING: comfy.ops unavailable for GQA "
            f"expansion: {e_ops}"
        )

    @comfy_attention.wrap_attn
    def attention_sage_guarded(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        if kwargs.get("low_precision_attention", True) is False:
            return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)
        # ComfyUI 0.38.x: native sage path refuses mask when the installed
        # sageattention package cannot consume attn_mask (SAGE_ATTENTION_SUPPORTS_MASK).
        # The old guard ignored this and silently dropped masking -> quality bug.
        sage_supports_mask = getattr(comfy_attention, "SAGE_ATTENTION_SUPPORTS_MASK", True)
        if mask is not None and not sage_supports_mask:
            return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=skip_reshape, skip_output_reshape=skip_output_reshape, **kwargs)

        exception_fallback = False
        enable_gqa = kwargs.get("enable_gqa", False)
        if skip_reshape:
            b, _, _, dim_head = q.shape
            tensor_layout = "HND"
            if enable_gqa:
                # Native attention.py uses comfy.ops.repeat_kv_for_gqa for the same
                # expansion; the local repeat covers builds without that helper.
                if _comfy_ops is not None and callable(
                    getattr(_comfy_ops, "repeat_kv_for_gqa", None)
                ):
                    k, v = _comfy_ops.repeat_kv_for_gqa(k, v, q.shape[-3], -3)
                else:
                    if "fallback" not in _GQA_NOTED:
                        _GQA_NOTED.add("fallback")
                        print(
                            "[ComfyUI-VRAM-Manager] comfy.ops.repeat_kv_for_gqa "
                            "unavailable; using local GQA expansion"
                        )
                    # Mirror comfy.ops.gqa_repeat_factor: mismatched or
                    # non-divisible head counts must fail, not silently floor.
                    _qh = int(q.shape[-3])
                    _kh = int(k.shape[-3])
                    _vh = int(v.shape[-3])
                    if _kh != _vh:
                        raise ValueError(
                            "Key/value head count mismatch for GQA: "
                            f"{_kh} != {_vh}"
                        )
                    if _qh != _kh and _qh % _kh != 0:
                        raise ValueError(
                            "Query heads must be divisible by key/value "
                            f"heads for GQA: {_qh} vs {_kh}"
                        )
                    _n_rep = _qh // _kh
                    if _n_rep > 1:
                        k = k.repeat_interleave(_n_rep, dim=-3)
                        v = v.repeat_interleave(_n_rep, dim=-3)
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            q, k, v = comfy_attention._reshape_qkv_to_heads(q, k, v, b, heads, dim_head, enable_gqa)
            tensor_layout = "NHD"

        if mask is not None:
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)

        try:
            # sm_scale / smooth_k mirror ComfyUI 0.38.x native attention_sage contract
            out = comfy_attention.sageattn(q, k, v, attn_mask=mask, is_causal=False, tensor_layout=tensor_layout,
                                           sm_scale=kwargs.get("scale", None), smooth_k=False)
        except Exception as e:
            err = str(e)
            if "Unsupported head_dim: 160" in err:
                if "unsupported_head_dim_160" not in _SAGE160_LOGGED:
                    logging.info("Sage attention unsupported for head_dim=160; using pytorch attention fallback.")
                    _SAGE160_LOGGED.add("unsupported_head_dim_160")
            else:
                logging.error("Error running sage attention: {}, using pytorch attention instead.".format(e))
            exception_fallback = True

        if exception_fallback:
            if tensor_layout == "NHD":
                q, k, v = map(
                    lambda t: t.transpose(1, 2),
                    (q, k, v),
                )
            return comfy_attention.attention_pytorch(q, k, v, heads, mask=mask, skip_reshape=True, skip_output_reshape=skip_output_reshape, **kwargs)

        if tensor_layout == "HND":
            if not skip_output_reshape:
                out = (
                    out.transpose(1, 2).reshape(b, -1, heads * dim_head)
                )
        else:
            if skip_output_reshape:
                out = out.transpose(1, 2)
            else:
                out = out.reshape(b, -1, heads * dim_head)
        return out

    attention_sage_guarded._dm_sage160_guard = True
    comfy_attention.attention_sage = attention_sage_guarded

    if getattr(comfy_attention, "optimized_attention", None) is original_wrapped:
        comfy_attention.optimized_attention = attention_sage_guarded
    if getattr(comfy_attention, "optimized_attention_masked", None) is original_wrapped:
        comfy_attention.optimized_attention_masked = attention_sage_guarded
    if hasattr(comfy_attention, "REGISTERED_ATTENTION_FUNCTIONS"):
        if comfy_attention.REGISTERED_ATTENTION_FUNCTIONS.get("sage") is original_wrapped:
            comfy_attention.REGISTERED_ATTENTION_FUNCTIONS["sage"] = attention_sage_guarded

    print("[ComfyUI-VRAM-Manager] Installed external sage-attention head_dim=160 noise guard")


_install_sage_attention_noise_guard()


def _ensure_nvidia_ml_py_latest():
    """
    Auto-upgrade nvidia-ml-py (import name: pynvml) to the latest PyPI release.
    Required for General Manage VRAM (v2.4.0); replaces manual `pip install -U nvidia-ml-py`.
    Also invoked from install.py when ComfyUI-Manager installs/updates this node.
    """
    import subprocess

    try:
        print("[ComfyUI-VRAM-Manager] Ensuring nvidia-ml-py is latest...")
        result = subprocess.run(
            [sys.executable, "-m", "pip", "install", "-U", "nvidia-ml-py"],
            capture_output=True,
            text=True,
            timeout=180,
        )
        if result.returncode != 0:
            err = (result.stderr or result.stdout or "").strip()
            print(f"[ComfyUI-VRAM-Manager] WARNING: nvidia-ml-py upgrade failed: {err}")
            return False
        print("[ComfyUI-VRAM-Manager] nvidia-ml-py is up to date (or was upgraded).")
        return True
    except Exception as e:
        print(f"[ComfyUI-VRAM-Manager] WARNING: nvidia-ml-py ensure error: {e}")
        return False


def _install_general_vram_management():
    """
    Startup patch: auto-detect non-PyTorch VRAM usage (browsers, other apps)
    via NVML and apply general manage VRAM patch to ComfyUI memory management at load time.
    """
    if device_backend is None:
        print("[ComfyUI-VRAM-Manager] INFO: backend capability module unavailable; startup VRAM patch skipped.")
        return
    if not device_backend.is_nvidia_build():
        _backend_label = "AMD" if device_backend.is_amd() else ("XPU" if device_backend.is_xpu() else "non-NVIDIA")
        print(f"[ComfyUI-VRAM-Manager] INFO: {_backend_label} backend detected; startup VRAM patch skipped (NVML is NVIDIA-only).")
        return
    _ensure_nvidia_ml_py_latest()

    try:
        import pynvml
        try:
            pynvml.nvmlInit()
        except Exception as e:
            print(f"[ComfyUI-VRAM-Manager] WARNING: pynvml NVML init failed: {e}")
            return
    except ImportError:
        print("[ComfyUI-VRAM-Manager] INFO: pynvml (nvidia-ml-py) not installed. Startup VRAM patch skipped.")
        return

    if not torch.cuda.is_available():
        return

    try:
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        gpu_name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(gpu_name, bytes):
            gpu_name = gpu_name.decode("utf-8")
        nvml_info = pynvml.nvmlDeviceGetMemoryInfo(handle)
        system_used = nvml_info.used
        vram_total = nvml_info.total

        torch_free, torch_total = torch.cuda.mem_get_info()
        torch_used = torch_total - torch_free

        non_torch = max(0, system_used - torch_used)

        import comfy.model_management as mm
        original_general_manage_vram = getattr(mm, "EXTRA_RESERVED_VRAM", 0)
        mm.EXTRA_RESERVED_VRAM = non_torch

        # Detailed startup log (ASCII-only: stdout may use a legacy codepage on
        # Windows; non-ASCII box-drawing chars raised UnicodeEncodeError and
        # aborted the patch before it was applied on ComfyUI 0.38.x)
        to_gb = lambda b: b / (1024 * 1024 * 1024)
        print(f"[ComfyUI-VRAM-Manager] -- Startup VRAM Patch --")
        print(f"[ComfyUI-VRAM-Manager]   GPU: {gpu_name}")
        print(f"[ComfyUI-VRAM-Manager]   VRAM Total:          {to_gb(vram_total):.2f} GB")
        print(f"[ComfyUI-VRAM-Manager]   System-wide used:    {to_gb(system_used):.2f} GB  (NVML)")
        print(f"[ComfyUI-VRAM-Manager]   PyTorch used:        {to_gb(torch_used):.2f} GB")
        print(f"[ComfyUI-VRAM-Manager]   Non-PyTorch used:    {to_gb(non_torch):.2f} GB  (browsers, other apps)")
        print(f"[ComfyUI-VRAM-Manager]   General Manage VRAM: {to_gb(original_general_manage_vram):.2f} GB -> {to_gb(non_torch):.2f} GB")
        print(f"[ComfyUI-VRAM-Manager] -- Patch applied --")
    except Exception as e:
        print(f"[ComfyUI-VRAM-Manager] Startup patch error: {e}")


_install_general_vram_management()

# Import Memory Manager nodes
try:
    from .nodes.memory_manager import MemoryManager, any
    print("[ComfyUI-VRAM-Manager] Successfully imported MemoryManager from .nodes.memory_manager")
except ImportError as e:
    try:
        from nodes.memory_manager import MemoryManager, any
        print("[ComfyUI-VRAM-Manager] Successfully imported MemoryManager from nodes.memory_manager")
    except ImportError as e2:
        print(f"[ComfyUI-VRAM-Manager] WARNING: Failed to import MemoryManager: {e2}")
        MemoryManager = None
        # Fallback: define any locally if import fails
class AnyType(str):
    """A special class that is always equal in not equal comparisons. Credit to pythongosssss"""
    def __eq__(self, __value: object) -> bool:
        return True
    def __ne__(self, __value: object) -> bool:
        return False
    def __repr__(self):
        return str(self)
any = AnyType("*")


# Import Purge VRAM V2 node.
# Prefer nodes.purge_vram (Method 2c clears HSWQ NVFP4 runtime pools + ZI
# ConvRot parity Hadamard after Distorch nuclear kill). Root purge_vram.py is
# legacy fallback only.
try:
    from .nodes.purge_vram import DisTorchPurgeVRAMV2
    print("[ComfyUI-VRAM-Manager] Successfully imported DisTorchPurgeVRAMV2 from .nodes.purge_vram")
except ImportError as e:
    try:
        from .purge_vram import DisTorchPurgeVRAMV2
        print("[ComfyUI-VRAM-Manager] Successfully imported DisTorchPurgeVRAMV2 from .purge_vram")
    except ImportError as e2:
        print(f"[ComfyUI-VRAM-Manager] WARNING: Failed to import DisTorchPurgeVRAMV2: {e2}")
        DisTorchPurgeVRAMV2 = None


# Import SageAttention patch node
try:
    from .nodes.sa import PatchSageAttentionDM
    print("[ComfyUI-VRAM-Manager] Successfully imported PatchSageAttentionDM from .nodes.sa")
except ImportError as e:
    try:
        from nodes.sa import PatchSageAttentionDM
        print("[ComfyUI-VRAM-Manager] Successfully imported PatchSageAttentionDM from nodes.sa")
    except ImportError as e2:
        print(f"[ComfyUI-VRAM-Manager] WARNING: Failed to import PatchSageAttentionDM: {e2}")
        PatchSageAttentionDM = None


# Register nodes with ComfyUI
NODE_CLASS_MAPPINGS = {}

# Register Memory Manager nodes if available
if MemoryManager is not None:
    # "MemoryManager" is also claimed by comfyui-rtx4090-nodes in the registry
    # node map, so the key carries the pack's DisTorch prefix (display unchanged).
    NODE_CLASS_MAPPINGS["DisTorchMemoryManager"] = MemoryManager
    print("[ComfyUI-VRAM-Manager] Registered DisTorchMemoryManager node")
else:
    print("[ComfyUI-VRAM-Manager] ERROR: MemoryManager is None, not registered")

# Register Purge VRAM V2 node if available
if DisTorchPurgeVRAMV2 is not None:
    NODE_CLASS_MAPPINGS["DisTorchPurgeVRAMV2"] = DisTorchPurgeVRAMV2
    print("[ComfyUI-VRAM-Manager] Registered DisTorchPurgeVRAMV2 node")
else:
    print("[ComfyUI-VRAM-Manager] ERROR: DisTorchPurgeVRAMV2 is None, not registered")

# Register SageAttention node if available
if PatchSageAttentionDM is not None:
    NODE_CLASS_MAPPINGS["PatchSageAttentionDM"] = PatchSageAttentionDM
    print("[ComfyUI-VRAM-Manager] Registered PatchSageAttentionDM node")
else:
    print("[ComfyUI-VRAM-Manager] ERROR: PatchSageAttentionDM is None, not registered")

print(f"[ComfyUI-VRAM-Manager] Total registered nodes: {list(NODE_CLASS_MAPPINGS.keys())}")

NODE_DISPLAY_NAME_MAPPINGS = {}

# Register Memory Manager node display names if available
if MemoryManager is not None:
    NODE_DISPLAY_NAME_MAPPINGS["DisTorchMemoryManager"] = "Memory Manager"

# Register Purge VRAM V2 node display name if available
if DisTorchPurgeVRAMV2 is not None:
    NODE_DISPLAY_NAME_MAPPINGS["DisTorchPurgeVRAMV2"] = "General Purge VRAM V2"

# Register SageAttention node display name if available
if PatchSageAttentionDM is not None:
    NODE_DISPLAY_NAME_MAPPINGS["PatchSageAttentionDM"] = "Patch Accel Attention DM"

__all__ = ['NODE_CLASS_MAPPINGS', 'NODE_DISPLAY_NAME_MAPPINGS'] 
