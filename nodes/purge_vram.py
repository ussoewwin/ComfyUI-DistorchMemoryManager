"""
Purge VRAM V2 node for DistorchMemoryManager
"""
import torch
import gc
import sys
import os
import logging
import importlib

from . import device_backend as _db

# AnyType mirrors the behavior of the original Purge VRAM node
class AnyType(str):
    """A special class that is always equal in not equal comparisons. Credit to pythongosssss"""
    def __eq__(self, __value: object) -> bool:
        return True
    def __ne__(self, __value: object) -> bool:
        return False
    def __repr__(self):
        return str(self)

any = AnyType("*")

# ---------------------------------------------------------------------------
# ComfyUI 0.38+ fast-disk (comfy-aimdo) and 0.46 per-module pinned memory.
#
# Measured on ComfyUI 0.46.0:
#
#  * Per-module pins live on the module (comfy/pinned_memory.py: module._pins /
#    module._pin_state) and hold comfy-aimdo host buffers. Those CUDA
#    registrations are NOT in comfy.model_management.PINNED_MEMORY, so the
#    legacy sweep in this node cannot reach them.
#    ModelPatcher.partially_unload_ram() is ComfyUI's own drain: it flushes a
#    dirty pin back to its file slice, truncates the host buffer with
#    do_unregister and keeps TOTAL_PINNED_MEMORY consistent.
#
# Every step is independent and prints what it did or why it skipped.
# ---------------------------------------------------------------------------

_PURGE_UNBOUNDED = 1 << 60


_PURGE_SKIP_NOTES = set()


def _purge_note_skip(scope: str, name: str, reason: str) -> None:
    """Print one line the first time a step cannot run, and why.

    The node's contract is that every step reports what it did or why it
    skipped; these are the lines for the optional ComfyUI / aimdo APIs. One
    print per (scope, name) per process keeps repeated purges readable.
    """
    key = (str(scope), str(name))
    if key in _PURGE_SKIP_NOTES:
        return
    _PURGE_SKIP_NOTES.add(key)
    print(f"VRAM purge[{scope}]: skip {name}: {reason}")


def _purge_sync_offload_streams() -> bool:
    """Wait for every async offload stream before any destructive CUDA step."""
    try:
        import comfy.model_management as mm
    except Exception:
        return False
    fn = getattr(mm, "sync_all_offload_streams", None)
    if not callable(fn):
        _purge_note_skip(
            "quiesce",
            "sync_all_offload_streams",
            "not present in comfy.model_management (no async offload streams)",
        )
        return False
    try:
        fn()
        return True
    except Exception as e:
        print(f"VRAM purge: offload stream sync failed: {e}")
        return False


def _purge_release_ram_cache(free_active: bool = True) -> int:
    """Release the 0.46 host RAM cache (comfy.memory_management). Returns bytes."""
    try:
        import comfy.memory_management as cmm
    except Exception:
        return 0
    fn = getattr(cmm, "extra_ram_release", None)
    if not callable(fn):
        _purge_note_skip(
            "quiesce",
            "extra_ram_release",
            "not present in comfy.memory_management (ComfyUI < 0.46)",
        )
        return 0
    try:
        freed = fn(_PURGE_UNBOUNDED, free_active=free_active)
    except Exception as e:
        print(f"VRAM purge: RAM cache release failed: {e}")
        return 0
    try:
        return int(freed or 0)
    except Exception:
        return 0


def _purge_vbar_release_pending(tag: str) -> int:
    """Release pending dynamic-VRAM (VBAR) cast pins when ComfyUI 0.47+ has them.

    ``PENDING_VBAR_CASTS`` holds casts that pinned VBAR pages; ComfyUI drains it
    when a model use context exits, which does not happen inside a purge node.
    ``cleanup_vbar_casts()`` is that same drain, so a cast left behind by an
    interrupted or failed load cannot keep its pages pinned through the purge.
    The VBAR allocations themselves belong to the model that created them and are
    closed by ComfyUI on context exit; this node does not close them, because
    closing a live model's vbar would invalidate its weights.
    """
    try:
        import comfy.model_management as mm
    except Exception:
        return 0
    pending = getattr(mm, "PENDING_VBAR_CASTS", None)
    if not isinstance(pending, dict):
        _purge_note_skip(
            "vbar",
            "PENDING_VBAR_CASTS",
            "not present in comfy.model_management (dynamic VRAM before ComfyUI 0.47)",
        )
        return 0
    if not pending:
        return 0
    fn = getattr(mm, "cleanup_vbar_casts", None)
    if not callable(fn):
        _purge_note_skip(
            "vbar",
            "cleanup_vbar_casts",
            "PENDING_VBAR_CASTS exists but the drain function does not",
        )
        return 0
    count = len(pending)
    try:
        fn()
    except Exception as e:
        print(f"VRAM purge[{tag}]: vbar cast cleanup failed: {e}")
        return 0
    print(f"VRAM purge[{tag}]: released {count} pending vbar cast(s)")
    return count


def _purge_vbar_report(tag: str) -> int:
    """Log dynamic-VRAM (VBAR) residency in MB so the freed figure is readable."""
    try:
        import comfy_aimdo.model_vbar as mv
    except Exception:
        _purge_note_skip(
            "vbar",
            "comfy_aimdo.model_vbar",
            "module not importable (aimdo not installed or disabled)",
        )
        return 0
    fn = getattr(mv, "vbars_analyze", None)
    if not callable(fn):
        _purge_note_skip(
            "vbar",
            "vbars_analyze",
            "comfy_aimdo.model_vbar present without vbars_analyze",
        )
        return 0
    try:
        resident = int(fn() or 0)
    except Exception as e:
        print(f"VRAM purge[{tag}]: vbars_analyze failed: {e}")
        return 0
    if resident:
        print(f"VRAM purge[{tag}]: vbar_resident={resident / (1024 * 1024):.1f} MB")
    return resident


def _purge_reset_cast_buffers(tag: str) -> None:
    """Release ComfyUI's cast-buffer caches after the models are gone.

    ``LARGEST_CASTED_WEIGHT`` keeps a reference to the largest cast weight and
    ``DIRTY_MMAPS`` keeps fast-disk mmaps that still need their bounce; ComfyUI
    0.48 adds ``CROSS_STEP_STATE`` to the same reset. ComfyUI runs this on
    prompt exit, which is after a purge node, so the references would otherwise
    outlive the purge. Called under the same condition ComfyUI uses for its own
    call: only when dynamic VRAM (comfy-aimdo) is enabled.
    """
    try:
        import comfy.memory_management as mem
        import comfy.model_management as mm
    except Exception as e:
        print(f"VRAM purge[{tag}]: reset_cast_buffers skipped: {e}")
        return
    if not getattr(mem, "aimdo_enabled", False):
        _purge_note_skip(
            tag, "reset_cast_buffers", "dynamic VRAM (comfy-aimdo) is not enabled"
        )
        return
    fn = getattr(mm, "reset_cast_buffers", None)
    if not callable(fn):
        _purge_note_skip(
            tag, "reset_cast_buffers", "not present in comfy.model_management"
        )
        return
    try:
        fn()
    except Exception as e:
        print(f"VRAM purge[{tag}]: reset_cast_buffers failed: {e}")
        return
    print(f"VRAM purge[{tag}]: cast buffers reset")


def _purge_release_ephemeral_models(tag: str) -> None:
    """Release ComfyUI 0.48 ephemeral model states before the hard free.

    ``EPHEMERAL_MODELS`` holds the ``ModelState`` objects that writable-model
    sampling and CLIP ``generate`` register; ComfyUI releases them when the node
    returns, after a purge node has finished. Releasing them here lets the
    ``free_memory`` that follows reclaim what they held.
    """
    try:
        import comfy.model_management as mm
    except Exception as e:
        print(f"VRAM purge[{tag}]: cleanup_ephemeral_models skipped: {e}")
        return
    fn = getattr(mm, "cleanup_ephemeral_models", None)
    if not callable(fn):
        _purge_note_skip(
            tag,
            "cleanup_ephemeral_models",
            "not present in comfy.model_management (before ComfyUI 0.48)",
        )
        return
    pending = getattr(mm, "EPHEMERAL_MODELS", None)
    count = len(pending) if isinstance(pending, list) else 0
    if count == 0:
        return
    try:
        fn()
    except Exception as e:
        print(f"VRAM purge[{tag}]: cleanup_ephemeral_models failed: {e}")
        return
    print(f"VRAM purge[{tag}]: released {count} ephemeral model state(s)")


def _purge_quiesce(tag: str) -> None:
    """Quiesce async copies and release the host RAM cache (no model teardown)."""
    synced = _purge_sync_offload_streams()
    vbar_casts = _purge_vbar_release_pending(tag)
    freed = _purge_release_ram_cache()
    print(
        f"VRAM purge[{tag}]: offload_streams_synced={synced} "
        f"ram_cache_released={freed / (1024 * 1024):.1f} MB"
    )
    if vbar_casts:
        print(f"VRAM purge[{tag}]: vbar_casts_released={vbar_casts}")
    _purge_vbar_report(tag)


class DisTorchPurgeVRAMV2:
    """
    Compatibility clone of the original LayerUtility Purge VRAM V2 node
    maintained within the Distortch Memory Manager package.
    """

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "anything": (any, {}),
                "purge_cache": ("BOOLEAN", {"default": True}),
                "purge_models": ("BOOLEAN", {"default": True}),
                "clear_model_patches": ("BOOLEAN", {"default": True, "tooltip": "Clear model patches loaded via ModelPatchLoader"}),
                "purge_seedvr2_models": ("BOOLEAN", {"default": False, "tooltip": "Clear SeedVR2 DiT (base) and VAE models from cache"}),
                "purge_qwen3vl_models": ("BOOLEAN", {"default": False, "tooltip": "Clear Qwen3-VL models from GPU memory"}),
                "purge_nunchaku_models": ("BOOLEAN", {"default": False, "tooltip": "Clear Nunchaku models (FLUX/Z-Image/Qwen-Image) from GPU memory"}),
                "Ollama": ("BOOLEAN", {"default": False, "tooltip": "Full purge of Ollama VRAM used by comfyui-ollama and comfyui-ollama-describer: unload every loaded model until /api/ps is empty (generate+chat keep_alive=0, ollama stop), clear CHAT_SESSIONS/saved_context, wipe saved_context files"}),
            }
        }

    RETURN_TYPES = (any,)
    RETURN_NAMES = ("any",)
    FUNCTION = "purge_vram"
    CATEGORY = "Distorch/Memory"

    def purge_vram(self, anything, purge_cache, purge_models, clear_model_patches, purge_seedvr2_models, purge_qwen3vl_models, purge_nunchaku_models, **kwargs):
        purge_ollama = bool(kwargs.get("Ollama", False))

        # 0.46: quiesce async offload copies and release the host RAM cache
        # before anything in this node unpins, unloads or kills a storage.
        _purge_quiesce("start")
        global torch
        if purge_cache:
            gc.collect()

            if _db.is_xpu():
                _xpu_cleared = _db.xpu_clear_cache_all_devices()
                print(f"VRAM purge: cleared the XPU cache on {_xpu_cleared} device(s)")
            if torch.cuda.is_available():
                current_device = torch.cuda.current_device()
                try:
                    for idx in range(torch.cuda.device_count()):
                        torch.cuda.set_device(idx)
                        torch.cuda.empty_cache()
                        try:
                            torch.cuda.ipc_collect()
                        except Exception:
                            pass
                finally:
                    torch.cuda.set_device(current_device)

        try:
            if clear_model_patches:
                import comfy.model_management
                import comfy.model_patcher
                
                # Get current loaded models
                if hasattr(comfy.model_management, "current_loaded_models"):
                    current_loaded_models = comfy.model_management.current_loaded_models
                    
                    # Find and unload model patches
                    unloaded_count = 0
                    for i in range(len(current_loaded_models) - 1, -1, -1):
                        loaded_model = current_loaded_models[i]
                        if loaded_model is not None and hasattr(loaded_model, "model"):
                            model = loaded_model.model
                            # Check if this is a ModelPatcher with additional_models (model patches)
                            if isinstance(model, comfy.model_patcher.ModelPatcher):
                                # Check for additional_models (model patches stored here)
                                if hasattr(model, "additional_models") and model.additional_models:
                                    # Mark as not currently used
                                    loaded_model.currently_used = False
                                    # Unload the model
                                    if hasattr(loaded_model, "model_unload"):
                                        loaded_model.model_unload()
                                    # Remove from current_loaded_models
                                    current_loaded_models.pop(i)
                                    unloaded_count += 1
                                    print(f"Unloaded model patch: {type(model.model).__name__ if hasattr(model, 'model') else 'ModelPatcher'}")
                                # Also check attachments for model patches
                                elif hasattr(model, "attachments") and model.attachments:
                                    # Mark as not currently used
                                    loaded_model.currently_used = False
                                    # Unload the model
                                    if hasattr(loaded_model, "model_unload"):
                                        loaded_model.model_unload()
                                    # Remove from current_loaded_models
                                    current_loaded_models.pop(i)
                                    unloaded_count += 1
                                    print(f"Unloaded model patch from attachments: {type(model.model).__name__ if hasattr(model, 'model') else 'ModelPatcher'}")
                    
                    if unloaded_count > 0:
                        print(f"Cleared {unloaded_count} model patch(es)")
                    
                    # Cleanup models GC
                    if hasattr(comfy.model_management, "cleanup_models_gc"):
                        comfy.model_management.cleanup_models_gc()

                if _db.is_xpu():
                    _db.xpu_synchronize()
                    _db.xpu_empty_cache()
                    print("GPU memory cleared (XPU)")
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                    print("GPU memory cleared")

                gc.collect()
                print("Garbage collection completed")

                print("Model patch memory cleanup completed")
        except Exception as e:
            print(f"Model patch memory cleanup error: {e}")

        if purge_models:
            try:
                import comfy.model_management

                # Pre-cleanup: Remove models with None or non-callable real_model before calling cleanup_models()
                # This prevents 'NoneType' object is not callable errors
                if hasattr(comfy.model_management, "current_loaded_models"):
                    current_loaded_models = comfy.model_management.current_loaded_models
                    pre_cleaned = 0
                    for i in range(len(current_loaded_models) - 1, -1, -1):
                        loaded_model = current_loaded_models[i]
                        if loaded_model is not None:
                            try:
                                # Check if real_model is None or not callable
                                if hasattr(loaded_model, "real_model"):
                                    real_model = loaded_model.real_model
                                    if real_model is None:
                                        # Remove model with None real_model
                                        current_loaded_models.pop(i)
                                        pre_cleaned += 1
                                    elif not callable(real_model):
                                        # Remove model with non-callable real_model
                                        current_loaded_models.pop(i)
                                        pre_cleaned += 1
                                    else:
                                        # Check if calling real_model() would fail
                                        try:
                                            if real_model() is None:
                                                current_loaded_models.pop(i)
                                                pre_cleaned += 1
                                        except (TypeError, AttributeError):
                                            # real_model is not callable or has issues
                                            current_loaded_models.pop(i)
                                            pre_cleaned += 1
                            except Exception:
                                # Skip problematic models
                                pass
                    
                    if pre_cleaned > 0:
                        print(f"Pre-cleaned {pre_cleaned} problematic model(s) before cleanup_models()")

                # Cleanup dead models
                if hasattr(comfy.model_management, "cleanup_models") and callable(comfy.model_management.cleanup_models):
                    try:
                        comfy.model_management.cleanup_models()
                    except Exception as e:
                        print(f"Error in cleanup_models: {e}")
                
                # Cleanup models GC
                if hasattr(comfy.model_management, "cleanup_models_gc") and callable(comfy.model_management.cleanup_models_gc):
                    try:
                        comfy.model_management.cleanup_models_gc()
                    except Exception as e:
                        print(f"Error in cleanup_models_gc: {e}")
                
                # Aggressive unload: MultiGPU Dynamic (Krea2) often leave
                # ~9GB CUDA after model_unload()==True. Soft path alone is not enough.
                if hasattr(comfy.model_management, "current_loaded_models"):
                    current_loaded_models = comfy.model_management.current_loaded_models
                    unloaded_count = 0
                    bytes_force_killed = 0

                    def _force_empty_cuda_storage(t) -> int:
                        # NVFP4 / MultiGPU Dynamic: free leftover CUDA only.
                        # Never wipe CPU tensors — after model_unload() they are
                        # ComfyUI's reload source. Wiping to empty(0) made CLIP
                        # Embedding.weight non-2D (Ollama purge → CLIPTextEncode
                        # RuntimeError: 'weight' must be 2-D; reload logged 0.00 MB).
                        if t is None:
                            return 0
                        freed = 0
                        try:
                            data = getattr(t, "data", t)
                            if data is None:
                                return 0
                            nbytes = int(getattr(data, "nbytes", 0) or 0)
                            is_cuda = False
                            try:
                                is_cuda = bool(getattr(data, "is_cuda", False))
                                if not is_cuda:
                                    dev = getattr(data, "device", None)
                                    is_cuda = getattr(dev, "type", None) == "cuda"
                            except Exception:
                                pass
                            if not is_cuda:
                                return 0
                            dtype = getattr(data, "dtype", torch.float32)
                            empty = torch.empty(0, dtype=dtype, device="cpu")
                            if hasattr(t, "data"):
                                t.data = empty
                            freed = nbytes
                        except Exception:
                            pass
                        return freed

                    def _force_kill_nn_cuda(module) -> int:
                        if module is None:
                            return 0
                        freed = 0
                        try:
                            if hasattr(module, "to") and callable(module.to):
                                try:
                                    module.to("cpu")
                                except Exception:
                                    pass
                        except Exception:
                            pass
                        try:
                            for _n, p in list(module.named_parameters()):
                                freed += _force_empty_cuda_storage(p)
                        except Exception:
                            pass
                        try:
                            for _n, b in list(module.named_buffers()):
                                freed += _force_empty_cuda_storage(b)
                        except Exception:
                            pass
                        return freed

                    def _unwrap_nn_soft(obj):
                        cur = obj
                        for _ in range(8):
                            if cur is None:
                                return None
                            try:
                                if isinstance(cur, torch.nn.Module):
                                    return cur
                            except Exception:
                                pass
                            nxt = getattr(cur, "model", None)
                            if nxt is None or nxt is cur:
                                nxt = getattr(cur, "diffusion_model", None)
                            if nxt is None or nxt is cur:
                                try:
                                    return cur if isinstance(cur, torch.nn.Module) else None
                                except Exception:
                                    return None
                            cur = nxt
                        try:
                            return cur if isinstance(cur, torch.nn.Module) else None
                        except Exception:
                            return None

                    # Mark unused, unload, kill CUDA storage, then remove from registry
                    for i in range(len(current_loaded_models) - 1, -1, -1):
                        loaded_model = current_loaded_models[i]
                        if loaded_model is None:
                            try:
                                current_loaded_models.pop(i)
                            except Exception:
                                pass
                            continue
                        try:
                            try:
                                loaded_model.currently_used = False
                            except Exception:
                                pass
                            try:
                                if hasattr(loaded_model, "partially_unload") and callable(loaded_model.partially_unload):
                                    try:
                                        loaded_model.partially_unload(None, 1e30)
                                    except Exception:
                                        loaded_model.partially_unload(torch.device("cpu"), 1e30)
                            except Exception:
                                pass
                            try:
                                if hasattr(loaded_model, "model_unload") and callable(loaded_model.model_unload):
                                    loaded_model.model_unload()
                                    unloaded_count += 1
                            except Exception as e:
                                print(f"Error unloading model: {e}")
                            try:
                                inner = getattr(loaded_model, "model", None)
                                nn = _unwrap_nn_soft(inner)
                                if nn is not None:
                                    bytes_force_killed += _force_kill_nn_cuda(nn)
                                elif inner is not None:
                                    bytes_force_killed += _force_kill_nn_cuda(_unwrap_nn_soft(inner))
                            except Exception:
                                pass
                            try:
                                current_loaded_models.pop(i)
                            except Exception:
                                pass
                        except Exception as e:
                            print(f"Error force-unloading model[{i}]: {e}")
                            try:
                                current_loaded_models.pop(i)
                            except Exception:
                                pass

                    if unloaded_count > 0:
                        print(f"Unloaded {unloaded_count} model(s)")
                    if bytes_force_killed > 0:
                        print(
                            f"Force-killed ~{bytes_force_killed / (1024 ** 3):.2f} GB CUDA storage "
                            f"from loaded models (MultiGPU/NVFP4 soft-unload residue)"
                        )

                    # Pre-cleanup again before second cleanup_models() call
                    if hasattr(comfy.model_management, "current_loaded_models"):
                        current_loaded_models = comfy.model_management.current_loaded_models
                        pre_cleaned_2 = 0
                        for i in range(len(current_loaded_models) - 1, -1, -1):
                            loaded_model = current_loaded_models[i]
                            if loaded_model is not None:
                                try:
                                    if hasattr(loaded_model, "real_model"):
                                        real_model = loaded_model.real_model
                                        if real_model is None or not callable(real_model):
                                            current_loaded_models.pop(i)
                                            pre_cleaned_2 += 1
                                        else:
                                            try:
                                                if real_model() is None:
                                                    current_loaded_models.pop(i)
                                                    pre_cleaned_2 += 1
                                            except (TypeError, AttributeError):
                                                current_loaded_models.pop(i)
                                                pre_cleaned_2 += 1
                                except Exception:
                                    pass
                        
                        if pre_cleaned_2 > 0:
                            print(f"Pre-cleaned {pre_cleaned_2} problematic model(s) before second cleanup_models()")
                    
                    # Cleanup again after unloading
                    if hasattr(comfy.model_management, "cleanup_models"):
                        try:
                            comfy.model_management.cleanup_models()
                        except Exception as e:
                            print(f"Error in cleanup_models: {e}")

                # Hard free: unload_all + free_memory(1e30). free_memory(0) does nothing.
                try:
                    mm = comfy.model_management
                    if hasattr(mm, "unload_all_models") and callable(mm.unload_all_models):
                        mm.unload_all_models()
                        print("unload_all_models() issued")
                        _purge_release_ephemeral_models("hard-free")
                    if _db.is_xpu() and hasattr(mm, "free_memory") and callable(mm.free_memory):
                        for di in range(_db.xpu_device_count()):
                            try:
                                mm.free_memory(1e30, torch.device(_db.xpu_device_string(di)))
                            except Exception as e:
                                print(f"free_memory({_db.xpu_device_string(di)}) warning: {e}")
                        print("free_memory(1e30) issued for all XPU devices")
                    if torch.cuda.is_available() and hasattr(mm, "free_memory") and callable(mm.free_memory):
                        for di in range(torch.cuda.device_count()):
                            try:
                                mm.free_memory(1e30, torch.device(f"cuda:{di}"))
                            except Exception as e:
                                print(f"free_memory(cuda:{di}) warning: {e}")
                        print("free_memory(1e30) issued for all CUDA devices")
                except Exception as e:
                    print(f"Hard free after purge_models warning: {e}")
                
                # Soft empty cache (if available)
                if hasattr(comfy.model_management, "soft_empty_cache") and callable(comfy.model_management.soft_empty_cache):
                    try:
                        comfy.model_management.soft_empty_cache()
                    except Exception as e:
                        print(f"Error in soft_empty_cache: {e}")

                # Cast-buffer caches (largest cast weight, dirty fast-disk mmaps,
                # 0.48+ cross-step state) are reset by ComfyUI on prompt exit, which
                # is after this node; release them now that the models are gone.
                _purge_reset_cast_buffers("hard-free")
                    
            except Exception as e:
                print(f"Error purging models: {e}")

        # Purge SeedVR2 models if requested
        if purge_seedvr2_models:
            try:
                # Try to import SeedVR2's GlobalModelCache
                # Note: sys and os are already imported at module level
                
                # Try multiple possible paths for SeedVR2 custom node
                # Note: Paths are relative to avoid hardcoding user-specific directories
                seedvr2_path = None
                
                # Method 1: Try to import from already loaded modules (most reliable)
                try:
                    import seedvr2_videoupscaler
                    if hasattr(seedvr2_videoupscaler, '__file__'):
                        seedvr2_path = os.path.dirname(os.path.abspath(seedvr2_videoupscaler.__file__))
                except (ImportError, AttributeError):
                    pass
                
                # Method 2: Relative to current file (same custom_nodes directory)
                # Current file is in: ComfyUI/custom_nodes/ComfyUI-DistorchMemoryManager/__init__.py
                # Target is: ComfyUI/custom_nodes/seedvr2_videoupscaler
                if not seedvr2_path:
                    current_dir = os.path.dirname(os.path.abspath(__file__))
                    # Go up one level to custom_nodes directory
                    custom_nodes_dir = os.path.dirname(current_dir)
                    seedvr2_candidate = os.path.join(custom_nodes_dir, 'seedvr2_videoupscaler')
                    if os.path.exists(seedvr2_candidate) and os.path.isdir(seedvr2_candidate):
                        seedvr2_path = seedvr2_candidate
                
                # Method 3: Search in sys.path for seedvr2_videoupscaler
                if not seedvr2_path:
                    for path in sys.path:
                        # Check if path contains seedvr2_videoupscaler
                        if 'seedvr2_videoupscaler' in path:
                            # Extract the directory containing seedvr2_videoupscaler
                            parts = path.split(os.sep)
                            if 'seedvr2_videoupscaler' in parts:
                                idx = parts.index('seedvr2_videoupscaler')
                                candidate = os.sep.join(parts[:idx+1])
                                if os.path.exists(candidate) and os.path.isdir(candidate):
                                    seedvr2_path = candidate
                                    break
                        else:
                            # Check if seedvr2_videoupscaler exists as subdirectory
                            seedvr2_candidate = os.path.join(path, 'seedvr2_videoupscaler')
                            if os.path.exists(seedvr2_candidate) and os.path.isdir(seedvr2_candidate):
                                seedvr2_path = seedvr2_candidate
                                break
                
                # Method 4: Find custom_nodes directory from current file path structure
                if not seedvr2_path:
                    current_file = os.path.abspath(__file__)
                    parts = current_file.split(os.sep)
                    # Look for 'custom_nodes' in the path
                    if 'custom_nodes' in parts:
                        idx = parts.index('custom_nodes')
                        # Reconstruct path up to custom_nodes
                        custom_nodes_base = os.sep.join(parts[:idx+1])
                        seedvr2_candidate = os.path.join(custom_nodes_base, 'seedvr2_videoupscaler')
                        if os.path.exists(seedvr2_candidate) and os.path.isdir(seedvr2_candidate):
                            seedvr2_path = seedvr2_candidate
                
                if seedvr2_path:
                    # Add seedvr2_path to sys.path temporarily
                    original_path = sys.path[:]
                    try:
                        if seedvr2_path not in sys.path:
                            sys.path.insert(0, seedvr2_path)
                        
                        # Try importing with different methods
                        cache = None
                        import_method = None
                        try:
                            # Method 1: Direct import
                            from src.core.model_cache import get_global_cache
                            cache = get_global_cache()
                            import_method = "Method 1 (direct import)"
                        except (ImportError, ModuleNotFoundError) as e1:
                            try:
                                # Method 2: Import seedvr2_videoupscaler first
                                import seedvr2_videoupscaler
                                from seedvr2_videoupscaler.src.core.model_cache import get_global_cache
                                cache = get_global_cache()
                                import_method = "Method 2 (via seedvr2_videoupscaler)"
                            except (ImportError, ModuleNotFoundError, AttributeError) as e2:
                                # Method 3: Try to access via already loaded module
                                if 'seedvr2_videoupscaler' in sys.modules:
                                    seedvr2_module = sys.modules['seedvr2_videoupscaler']
                                    if hasattr(seedvr2_module, 'src'):
                                        from seedvr2_videoupscaler.src.core.model_cache import get_global_cache
                                        cache = get_global_cache()
                                        import_method = "Method 3 (via sys.modules)"
                        
                        if cache is not None:
                            if import_method:
                                print(f"SeedVR2: Cache accessed via {import_method}")
                            dit_cleared = 0
                            vae_cleared = 0
                            
                            # Debug: Check cache state before clearing
                            dit_count_before = len(cache._dit_models) if hasattr(cache, '_dit_models') else 0
                            vae_count_before = len(cache._vae_models) if hasattr(cache, '_vae_models') else 0
                            runner_count_before = len(cache._runner_templates) if hasattr(cache, '_runner_templates') else 0
                            
                            # Log SeedVR2 cache access with detailed info
                            print(f"SeedVR2: Checking cache (DiT: {dit_count_before}, VAE: {vae_count_before}, Runners: {runner_count_before})")
                            
                            # Debug: Check if cache attributes exist and show details
                            if hasattr(cache, '_dit_models'):
                                dit_keys = list(cache._dit_models.keys()) if cache._dit_models else []
                                if dit_keys:
                                    print(f"SeedVR2: DiT model node IDs: {dit_keys}")
                                else:
                                    print("SeedVR2: DiT models dictionary exists but is empty")
                            else:
                                print("SeedVR2: _dit_models attribute not found in cache")
                            
                            if hasattr(cache, '_vae_models'):
                                vae_keys = list(cache._vae_models.keys()) if cache._vae_models else []
                                if vae_keys:
                                    print(f"SeedVR2: VAE model node IDs: {vae_keys}")
                                else:
                                    print("SeedVR2: VAE models dictionary exists but is empty")
                            else:
                                print("SeedVR2: _vae_models attribute not found in cache")
                            
                            # Clear all DiT models
                            if hasattr(cache, '_dit_models') and cache._dit_models:
                                dit_models_copy = dict(cache._dit_models)
                                for node_id, (model, config) in dit_models_copy.items():
                                    try:
                                        # Ensure config has node_id for remove_dit
                                        if not isinstance(config, dict):
                                            config = {}
                                        if 'node_id' not in config:
                                            config['node_id'] = node_id
                                        # Use remove_dit to properly clean up
                                        if cache.remove_dit(config, debug=None):
                                            dit_cleared += 1
                                    except Exception as e:
                                        print(f"Error removing SeedVR2 DiT model {node_id}: {e}")
                            
                            # Clear all VAE models
                            if hasattr(cache, '_vae_models') and cache._vae_models:
                                vae_models_copy = dict(cache._vae_models)
                                for node_id, (model, config) in vae_models_copy.items():
                                    try:
                                        # Ensure config has node_id for remove_vae
                                        if not isinstance(config, dict):
                                            config = {}
                                        if 'node_id' not in config:
                                            config['node_id'] = node_id
                                        # Use remove_vae to properly clean up
                                        if cache.remove_vae(config, debug=None):
                                            vae_cleared += 1
                                    except Exception as e:
                                        print(f"Error removing SeedVR2 VAE model {node_id}: {e}")
                            
                            # Clear runner templates
                            if hasattr(cache, '_runner_templates') and cache._runner_templates:
                                runner_count = len(cache._runner_templates)
                                cache._runner_templates.clear()
                                if runner_count > 0:
                                    print(f"Cleared {runner_count} SeedVR2 runner template(s)")
                            
                            # Report results
                            if dit_cleared > 0 or vae_cleared > 0:
                                print(f"Cleared {dit_cleared} SeedVR2 DiT model(s) and {vae_cleared} VAE model(s)")
                            elif dit_count_before == 0 and vae_count_before == 0 and runner_count_before == 0:
                                # Cache is completely empty - SeedVR2 may not have cached models yet
                                # This is normal if SeedVR2 is used but models aren't cached (cache_model=False)
                                # Or models were already cleared by SeedVR2 after processing completed
                                try:
                                    import comfy.model_management
                                    if hasattr(comfy.model_management, "current_loaded_models"):
                                        # Check if any loaded models might be SeedVR2 models
                                        seedvr2_model_count = 0
                                        for loaded_model in comfy.model_management.current_loaded_models:
                                            if loaded_model is not None and hasattr(loaded_model, "model"):
                                                model = loaded_model.model
                                                # Check if model name or type suggests SeedVR2
                                                model_str = str(type(model)).lower()
                                                if __builtins__['any'](keyword in model_str for keyword in ['seedvr', 'dit', 'video_vae']):
                                                    seedvr2_model_count += 1
                                        
                                        if seedvr2_model_count > 0:
                                            print(f"SeedVR2: Cache is empty, but found {seedvr2_model_count} potential SeedVR2 model(s) in ComfyUI's model management (not cached in GlobalModelCache)")
                                        else:
                                            # cache_model=False (default): Models are never cached in GlobalModelCache and are automatically deleted from memory after processing
                                            # cache_model=True: Models are cached in GlobalModelCache and remain in memory after processing
                                            print("SeedVR2: Cache is empty - cache_model option is disabled (False by default). Enable cache_model=True in SeedVR2 nodes to cache models in GlobalModelCache.")
                                except Exception:
                                    print("SeedVR2: Cache is empty - cache_model option is disabled (False by default). Enable cache_model=True in SeedVR2 nodes to cache models in GlobalModelCache.")
                            else:
                                # Models exist in cache but weren't cleared (shouldn't happen normally)
                                print(f"SeedVR2 cache state: {dit_count_before} DiT, {vae_count_before} VAE, {runner_count_before} runner template(s) (models may not be cached)")
                        else:
                            print("SeedVR2: Could not access GlobalModelCache")
                            
                    except ImportError as e:
                        print(f"SeedVR2 not available or incompatible version: {e}")
                    except Exception as e:
                        print(f"Error purging SeedVR2 models: {e}")
                    finally:
                        # Restore original sys.path
                        sys.path[:] = original_path
                else:
                    # SeedVR2 path not found - this is normal if SeedVR2 is not installed
                    pass
            except Exception as e:
                print(f"Error accessing SeedVR2 models: {e}")

        # Purge Qwen3-VL models if requested
        if purge_qwen3vl_models:
            try:
                print("Qwen3-VL: Starting purge process...")
                # Try to import Qwen3VLForConditionalGeneration to check model type
                qwen3vl_model_type = None
                try:
                    from transformers import Qwen3VLForConditionalGeneration
                    qwen3vl_model_type = Qwen3VLForConditionalGeneration
                    print("Qwen3-VL: Successfully imported Qwen3VLForConditionalGeneration")
                except ImportError as e:
                    print(f"Qwen3-VL: Failed to import Qwen3VLForConditionalGeneration: {e}")
                
                if qwen3vl_model_type is not None:
                    qwen3vl_cleared = 0
                    
                    # Method 1: Search for Qwen3VL models in sys.modules and other places
                    # Check if models are stored in any module attributes
                    print("Qwen3-VL: Method 1 - Searching sys.modules for models...")
                    modules_checked = 0
                    # Create a copy of sys.modules.items() to avoid RuntimeError if dictionary changes during iteration
                    modules_items = list(sys.modules.items())
                    for module_name, module in modules_items:
                        if module is None:
                            continue
                        modules_checked += 1
                        try:
                            # Check module attributes for Qwen3VL models
                            for attr_name in dir(module):
                                try:
                                    attr = getattr(module, attr_name, None)
                                    if attr is None:
                                        continue
                                    
                                    # Check if it's a Qwen3VL model instance
                                    if isinstance(attr, qwen3vl_model_type):
                                        try:
                                            print(f"Qwen3-VL: Found model instance at {module_name}.{attr_name}")
                                            # Handle device_map="auto" case - move all modules from GPU to CPU
                                            try:
                                                if hasattr(attr, 'hf_device_map'):
                                                    hf_device_map = attr.hf_device_map
                                                    print(f"Qwen3-VL: Model has hf_device_map with {len(hf_device_map)} entries")
                                                    modules_moved = 0
                                                    for param_name, device in hf_device_map.items():
                                                        # Handle different device formats: str ('cuda:0'), int (device index), or torch.device
                                                        device_str = str(device) if device is not None else ''
                                                        if device_str.startswith('cuda') or (isinstance(device, int) and device >= 0):
                                                            print(f"Qwen3-VL: Moving module {param_name} from {device} to CPU")
                                                            submodule = attr
                                                            # Skip empty param_name (root module)
                                                            if param_name:
                                                                try:
                                                                    for part in param_name.split('.'):
                                                                        submodule = getattr(submodule, part)
                                                                except AttributeError:
                                                                    print(f"Qwen3-VL: Warning: Could not find module path {param_name}, skipping")
                                                                    continue
                                                            if hasattr(submodule, 'to'):
                                                                submodule.to('cpu')
                                                                modules_moved += 1
                                                    print(f"Qwen3-VL: Moved {modules_moved} modules from GPU to CPU")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Error handling hf_device_map: {e}")
                                            
                                            # Move model to CPU and clear GPU memory
                                            try:
                                                print(f"Qwen3-VL: Attempting to move model to CPU...")
                                                if hasattr(attr, 'to'):
                                                    attr.to('cpu')
                                                    print(f"Qwen3-VL: Model moved to CPU using .to('cpu')")
                                                elif hasattr(attr, 'cpu'):
                                                    attr.cpu()
                                                    print(f"Qwen3-VL: Model moved to CPU using .cpu()")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Direct move to CPU failed: {e}, trying parameter-by-parameter move...")
                                                # If direct move fails, try moving parameters individually
                                                try:
                                                    params_moved = 0
                                                    for param in attr.parameters():
                                                        if param.is_cuda:
                                                            param.data = param.data.cpu()
                                                            params_moved += 1
                                                    buffers_moved = 0
                                                    for buffer in attr.buffers():
                                                        if buffer.is_cuda:
                                                            buffer.data = buffer.data.cpu()
                                                            buffers_moved += 1
                                                    print(f"Qwen3-VL: Moved {params_moved} parameters and {buffers_moved} buffers to CPU")
                                                except Exception as e2:
                                                    print(f"Qwen3-VL: Parameter-by-parameter move also failed: {e2}")
                                            
                                            # Delete the model reference and force memory release
                                            try:
                                                # First, try to delete the attribute
                                                if hasattr(module, attr_name):
                                                    delattr(module, attr_name)
                                                    print(f"Qwen3-VL: Deleted model reference from {module_name}.{attr_name}")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Failed to delete model reference: {e}")
                                            
                                            # Force delete the model object itself
                                            # Clear all parameters and buffers to release memory
                                            try:
                                                # Try to clear model's internal state more aggressively (delete, not move to CPU)
                                                if hasattr(attr, 'named_parameters'):
                                                    for name, param in list(attr.named_parameters(recurse=False)):
                                                        if param is not None and hasattr(param, 'data'):
                                                            try:
                                                                if param.data is not None:
                                                                    # Delete data instead of moving to CPU
                                                                    del param.data
                                                            except Exception:
                                                                pass
                                                if hasattr(attr, 'named_buffers'):
                                                    for name, buffer in list(attr.named_buffers(recurse=False)):
                                                        if buffer is not None and hasattr(buffer, 'data'):
                                                            try:
                                                                if buffer.data is not None:
                                                                    # Delete data instead of moving to CPU
                                                                    del buffer.data
                                                            except Exception:
                                                                pass
                                                # Clear model's modules dict if available
                                                if hasattr(attr, '_modules'):
                                                    attr._modules.clear()
                                                print(f"Qwen3-VL: Cleared model internal state")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Warning: Failed to clear model internal state: {e}")
                                            
                                            try:
                                                del attr
                                                print(f"Qwen3-VL: Deleted model object")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Failed to delete model object: {e}")
                                            
                                            qwen3vl_cleared += 1
                                            print(f"Qwen3-VL: Successfully cleared model from {module_name}.{attr_name}")
                                        except Exception as e:
                                            print(f"Qwen3-VL: Error clearing model from {module_name}.{attr_name}: {e}")
                                            import traceback
                                            print(f"Qwen3-VL: Traceback: {traceback.format_exc()}")
                                    
                                    # Check if it's a dict containing a model (like {"model": model_object, "model_path": path})
                                    elif isinstance(attr, dict) and 'model' in attr:
                                        model_obj = attr.get('model')
                                        if isinstance(model_obj, qwen3vl_model_type):
                                            try:
                                                print(f"Qwen3-VL: Found model in dict at {module_name}.{attr_name}")
                                                # Handle device_map="auto" case - move all modules from GPU to CPU
                                                try:
                                                    if hasattr(model_obj, 'hf_device_map'):
                                                        hf_device_map = model_obj.hf_device_map
                                                        print(f"Qwen3-VL: Model in dict has hf_device_map with {len(hf_device_map)} entries")
                                                        modules_moved = 0
                                                        for param_name, device in hf_device_map.items():
                                                            # Handle different device formats: str ('cuda:0'), int (device index), or torch.device
                                                            device_str = str(device) if device is not None else ''
                                                            if device_str.startswith('cuda') or (isinstance(device, int) and device >= 0):
                                                                print(f"Qwen3-VL: Moving module {param_name} from {device} to CPU")
                                                                submodule = model_obj
                                                                # Skip empty param_name (root module)
                                                                if param_name:
                                                                    try:
                                                                        for part in param_name.split('.'):
                                                                            submodule = getattr(submodule, part)
                                                                    except AttributeError:
                                                                        print(f"Qwen3-VL: Warning: Could not find module path {param_name}, skipping")
                                                                        continue
                                                                if hasattr(submodule, 'to'):
                                                                    submodule.to('cpu')
                                                                    modules_moved += 1
                                                        print(f"Qwen3-VL: Moved {modules_moved} modules from GPU to CPU")
                                                except Exception as e:
                                                    print(f"Qwen3-VL: Error handling hf_device_map in dict: {e}")
                                                
                                                # Move model to CPU
                                                try:
                                                    print(f"Qwen3-VL: Attempting to move model in dict to CPU...")
                                                    if hasattr(model_obj, 'to'):
                                                        model_obj.to('cpu')
                                                        print(f"Qwen3-VL: Model in dict moved to CPU using .to('cpu')")
                                                    elif hasattr(model_obj, 'cpu'):
                                                        model_obj.cpu()
                                                        print(f"Qwen3-VL: Model in dict moved to CPU using .cpu()")
                                                except Exception as e:
                                                    print(f"Qwen3-VL: Direct move to CPU failed: {e}, trying parameter-by-parameter move...")
                                                    # If direct move fails, try moving parameters individually
                                                    try:
                                                        params_moved = 0
                                                        for param in model_obj.parameters():
                                                            if param.is_cuda:
                                                                param.data = param.data.cpu()
                                                                params_moved += 1
                                                        buffers_moved = 0
                                                        for buffer in model_obj.buffers():
                                                            if buffer.is_cuda:
                                                                buffer.data = buffer.data.cpu()
                                                                buffers_moved += 1
                                                        print(f"Qwen3-VL: Moved {params_moved} parameters and {buffers_moved} buffers to CPU")
                                                    except Exception as e2:
                                                        print(f"Qwen3-VL: Parameter-by-parameter move also failed: {e2}")
                                                
                                                # Clear the model from dict and force memory release
                                                try:
                                                    # Clear model's internal state before deletion (delete, not move to CPU)
                                                    if hasattr(model_obj, 'named_parameters'):
                                                        for name, param in list(model_obj.named_parameters(recurse=False)):
                                                            if param is not None and hasattr(param, 'data'):
                                                                try:
                                                                    if param.data is not None:
                                                                        # Delete data instead of moving to CPU
                                                                        del param.data
                                                                except Exception:
                                                                    pass
                                                    if hasattr(model_obj, 'named_buffers'):
                                                        for name, buffer in list(model_obj.named_buffers(recurse=False)):
                                                            if buffer is not None and hasattr(buffer, 'data'):
                                                                try:
                                                                    if buffer.data is not None:
                                                                        # Delete data instead of moving to CPU
                                                                        del buffer.data
                                                                except Exception:
                                                                    pass
                                                    if hasattr(model_obj, '_modules'):
                                                        model_obj._modules.clear()
                                                    print(f"Qwen3-VL: Cleared model internal state from dict")
                                                except Exception as e:
                                                    print(f"Qwen3-VL: Warning: Failed to clear model internal state from dict: {e}")
                                                
                                                try:
                                                    # Delete the model object first
                                                    del model_obj
                                                    print(f"Qwen3-VL: Deleted model object from dict")
                                                except Exception as e:
                                                    print(f"Qwen3-VL: Failed to delete model object from dict: {e}")
                                                
                                                # Clear the dict entry
                                                attr['model'] = None
                                                qwen3vl_cleared += 1
                                                print(f"Qwen3-VL: Successfully cleared model from dict in {module_name}.{attr_name}")
                                            except Exception as e:
                                                print(f"Qwen3-VL: Error clearing model from dict in {module_name}.{attr_name}: {e}")
                                                import traceback
                                                print(f"Qwen3-VL: Traceback: {traceback.format_exc()}")
                                except Exception:
                                    pass
                        except Exception as e:
                            print(f"Qwen3-VL: Error checking module {module_name}: {e}")
                    print(f"Qwen3-VL: Method 1 complete - checked {modules_checked} modules")
                    
                    # Method 2: Force clear GPU memory for any remaining transformers models
                    print("Qwen3-VL: Method 2 - Searching gc.get_objects() for models...")
                    if torch.cuda.is_available():
                        try:
                            objects_checked = 0
                            models_found_in_gc = 0
                            # Get all objects in memory that might be transformers models
                            for obj in gc.get_objects():
                                objects_checked += 1
                                try:
                                    if isinstance(obj, qwen3vl_model_type):
                                        print(
                                            f"Qwen3-VL: Found model instance in gc.get_objects() (type: {type(obj).__name__}, id: {id(obj)})"
                                        )
                                        models_found_in_gc += 1
                                        # For transformers models with device_map="auto", need to handle multiple devices
                                        try:
                                            # Try to get device info from model
                                            if hasattr(obj, 'hf_device_map'):
                                                hf_device_map = obj.hf_device_map
                                                print(f"Qwen3-VL: Model has hf_device_map with {len(hf_device_map)} entries")
                                                modules_moved = 0
                                                # Model is distributed across multiple devices
                                                # Move all modules to CPU
                                                for param_name, device in hf_device_map.items():
                                                    # Handle different device formats: str ('cuda:0'), int (device index), or torch.device
                                                    device_str = str(device) if device is not None else ''
                                                    if device_str.startswith('cuda') or (isinstance(device, int) and device >= 0):
                                                        print(f"Qwen3-VL: Moving module {param_name} from {device} to CPU")
                                                        submodule = obj
                                                        # Skip empty param_name (root module)
                                                        if param_name:
                                                            try:
                                                                for part in param_name.split('.'):
                                                                    submodule = getattr(submodule, part)
                                                            except AttributeError:
                                                                print(f"Qwen3-VL: Warning: Could not find module path {param_name}, skipping")
                                                                continue
                                                        if hasattr(submodule, 'to'):
                                                            submodule.to('cpu')
                                                            modules_moved += 1
                                                print(f"Qwen3-VL: Moved {modules_moved} modules from GPU to CPU")
                                        except Exception as e:
                                            print(f"Qwen3-VL: Error handling hf_device_map in gc objects: {e}")
                                        
                                        # Move entire model to CPU
                                        try:
                                            print(f"Qwen3-VL: Attempting to move model to CPU...")
                                            if hasattr(obj, 'to'):
                                                obj.to('cpu')
                                                print(f"Qwen3-VL: Model moved to CPU using .to('cpu')")
                                            elif hasattr(obj, 'cpu'):
                                                obj.cpu()
                                                print(f"Qwen3-VL: Model moved to CPU using .cpu()")
                                        except Exception as e:
                                            print(f"Qwen3-VL: Direct move to CPU failed: {e}, trying parameter-by-parameter move...")
                                            # If model is quantized or has special structure, try moving parameters
                                            try:
                                                params_moved = 0
                                                for param in obj.parameters():
                                                    if param.is_cuda:
                                                        param.data = param.data.cpu()
                                                        params_moved += 1
                                                buffers_moved = 0
                                                for buffer in obj.buffers():
                                                    if buffer.is_cuda:
                                                        buffer.data = buffer.data.cpu()
                                                        buffers_moved += 1
                                                print(f"Qwen3-VL: Moved {params_moved} parameters and {buffers_moved} buffers to CPU")
                                            except Exception as e2:
                                                print(f"Qwen3-VL: Parameter-by-parameter move also failed: {e2}")
                                        
                                        # Force delete the model object and clear all references
                                        try:
                                            # Clear model's internal state more aggressively (delete, not move to CPU)
                                            if hasattr(obj, 'named_parameters'):
                                                for name, param in list(obj.named_parameters(recurse=False)):
                                                    if param is not None and hasattr(param, 'data'):
                                                        try:
                                                            if param.data is not None:
                                                                # Delete data instead of moving to CPU
                                                                del param.data
                                                        except Exception:
                                                            pass
                                            if hasattr(obj, 'named_buffers'):
                                                for name, buffer in list(obj.named_buffers(recurse=False)):
                                                    if buffer is not None and hasattr(buffer, 'data'):
                                                        try:
                                                            if buffer.data is not None:
                                                                # Delete data instead of moving to CPU
                                                                del buffer.data
                                                        except Exception:
                                                            pass
                                            # Clear model's modules dict if available
                                            if hasattr(obj, '_modules'):
                                                obj._modules.clear()
                                            print(f"Qwen3-VL: Cleared model internal state from gc.get_objects()")
                                        except Exception as e:
                                            print(f"Qwen3-VL: Warning: Failed to clear model internal state from gc.get_objects(): {e}")
                                        
                                        try:
                                            del obj
                                            print(f"Qwen3-VL: Deleted model object from gc.get_objects()")
                                        except Exception as e:
                                            print(f"Qwen3-VL: Failed to delete model object: {e}")
                                        
                                        qwen3vl_cleared += 1
                                        print(f"Qwen3-VL: Successfully cleared model from gc.get_objects()")
                                except Exception as e:
                                    pass
                            print(
                                f"Qwen3-VL: Method 2 complete - checked {objects_checked} objects, found {models_found_in_gc} models"
                            )
                        except Exception as e:
                            print(f"Qwen3-VL: Error in GPU memory cleanup: {e}")
                            import traceback
                            print(f"Qwen3-VL: Traceback: {traceback.format_exc()}")
                    
                    # Force garbage collection and clear GPU cache
                    print("Qwen3-VL: Running garbage collection...")
                    gc.collect()
                    gc.collect()  # Run twice to ensure cleanup
                    if _db.is_xpu():
                        _xpu_cleared = _db.xpu_clear_cache_all_devices()
                        print(f"Qwen3-VL: Clearing XPU cache... ({_xpu_cleared} device(s))")
                    if torch.cuda.is_available():
                        print("Qwen3-VL: Clearing CUDA cache...")
                        # Clear cache for all devices
                        for device_idx in range(torch.cuda.device_count()):
                            with torch.cuda.device(device_idx):
                                torch.cuda.empty_cache()
                                torch.cuda.ipc_collect()
                        torch.cuda.synchronize()
                        print("Qwen3-VL: CUDA cache cleared for all devices")
                    
                    if qwen3vl_cleared > 0:
                        print(f"Qwen3-VL: Successfully cleared {qwen3vl_cleared} model(s)")
                    else:
                        print("Qwen3-VL: No models found in memory (models may not be cached or already cleared)")
                else:
                    print("Qwen3-VL: transformers library with Qwen3VLForConditionalGeneration not available")
                    
            except Exception as e:
                print(f"Qwen3-VL: Error purging models: {e}")
                import traceback
                print(f"Qwen3-VL: Traceback: {traceback.format_exc()}")

        # Purge Nunchaku models if requested
        if purge_nunchaku_models:
            try:
                print("Nunchaku: Starting purge process...")
                # Try to import Nunchaku transformer model types
                nunchaku_model_types = []
                
                # Try to import NunchakuFluxTransformer2dModel
                try:
                    from nunchaku import NunchakuFluxTransformer2dModel
                    nunchaku_model_types.append(NunchakuFluxTransformer2dModel)
                    print("Nunchaku: Successfully imported NunchakuFluxTransformer2dModel")
                except ImportError as e:
                    print(f"Nunchaku: Failed to import NunchakuFluxTransformer2dModel: {e}")
                
                # Try to import NunchakuZImageTransformer2DModel
                try:
                    from nunchaku.models.transformers.transformer_zimage import NunchakuZImageTransformer2DModel
                    nunchaku_model_types.append(NunchakuZImageTransformer2DModel)
                    print("Nunchaku: Successfully imported NunchakuZImageTransformer2DModel")
                except ImportError as e:
                    print(f"Nunchaku: Failed to import NunchakuZImageTransformer2DModel: {e}")
                
                # Try to import NunchakuT5EncoderModel (text encoder)
                try:
                    from nunchaku.models.transformers.transformer_t5 import NunchakuT5EncoderModel
                    nunchaku_model_types.append(NunchakuT5EncoderModel)
                    print("Nunchaku: Successfully imported NunchakuT5EncoderModel")
                except ImportError as e:
                    print(f"Nunchaku: Failed to import NunchakuT5EncoderModel: {e}")
                
                # Try to import NunchakuQwenImageTransformer2DModel (Qwen-Image)
                try:
                    from comfyui_nunchaku.models.qwenimage import NunchakuQwenImageTransformer2DModel
                    nunchaku_model_types.append(NunchakuQwenImageTransformer2DModel)
                    print("Nunchaku: Successfully imported NunchakuQwenImageTransformer2DModel")
                except ImportError as e:
                    print(f"Nunchaku: Failed to import NunchakuQwenImageTransformer2DModel from comfyui_nunchaku: {e}")
                
                # Try to import NunchakuSDXLUNet2DConditionModel (SDXL)
                try:
                    from nunchaku.models.unets.unet_sdxl import NunchakuSDXLUNet2DConditionModel
                    nunchaku_model_types.append(NunchakuSDXLUNet2DConditionModel)
                    print("Nunchaku: Successfully imported NunchakuSDXLUNet2DConditionModel")
                except ImportError as e:
                    print(f"Nunchaku: Failed to import NunchakuSDXLUNet2DConditionModel: {e}")
                
                # Try to import NunchakuSDXL class (SDXL model wrapper)
                nunchaku_sdxl_class = None
                try:
                    # Try to import from model_base
                    try:
                        from model_base.sdxl import NunchakuSDXL
                        nunchaku_sdxl_class = NunchakuSDXL
                        print("Nunchaku: Successfully imported NunchakuSDXL from model_base.sdxl")
                    except ImportError:
                        # Try alternative import paths
                        try:
                            for module_name in list(sys.modules.keys()):
                                if 'nunchaku' in module_name.lower() and 'sdxl' in module_name.lower():
                                    module = sys.modules[module_name]
                                    if hasattr(module, 'NunchakuSDXL'):
                                        nunchaku_sdxl_class = getattr(module, 'NunchakuSDXL')
                                        print(f"Nunchaku: Found NunchakuSDXL in {module_name}")
                                        break
                        except Exception:
                            pass
                except Exception as e:
                    print(f"Nunchaku: Failed to import NunchakuSDXL: {e}")
                
                # Alternative import path for NunchakuQwenImageTransformer2DModel
                if not __builtins__['any'](cls.__name__ == 'NunchakuQwenImageTransformer2DModel' for cls in nunchaku_model_types):
                    try:
                        # Try to find it in sys.modules
                        # Create a copy to avoid RuntimeError if dictionary changes during iteration
                        module_names = list(sys.modules.keys())
                        for module_name in module_names:
                            if 'qwenimage' in module_name.lower() or 'nunchaku' in module_name.lower():
                                try:
                                    module = sys.modules[module_name]
                                    if hasattr(module, 'NunchakuQwenImageTransformer2DModel'):
                                        cls = getattr(module, 'NunchakuQwenImageTransformer2DModel')
                                        if cls not in nunchaku_model_types:
                                            nunchaku_model_types.append(cls)
                                            print(f"Nunchaku: Found NunchakuQwenImageTransformer2DModel in {module_name}")
                                            break
                                except Exception:
                                    pass
                    except Exception:
                        pass
                
                if nunchaku_model_types:
                    print(f"Nunchaku: Found {len(nunchaku_model_types)} model type(s): {[cls.__name__ for cls in nunchaku_model_types]}")
                    nunchaku_cleared = 0
                    
                    # Method 1: Search for Nunchaku models in sys.modules
                    print("Nunchaku: Method 1 - Searching sys.modules for models...")
                    # Create a copy to avoid RuntimeError if dictionary changes during iteration
                    modules_items = list(sys.modules.items())
                    modules_checked = 0
                    for module_name, module in modules_items:
                        if module is None:
                            continue
                        modules_checked += 1
                        try:
                            for attr_name in dir(module):
                                try:
                                    attr = getattr(module, attr_name, None)
                                    if attr is None:
                                        continue
                                    
                                    # Check if it's a Nunchaku model instance
                                    model_found = False
                                    for model_type in nunchaku_model_types:
                                        if isinstance(attr, model_type):
                                            try:
                                                print(f"Nunchaku: Found model instance ({model_type.__name__}) at {module_name}.{attr_name} (id: {id(attr)})")
                                                # Disable CPU offload first if it's enabled (this releases memory)
                                                if hasattr(attr, 'set_offload'):
                                                    try:
                                                        if hasattr(attr, 'offload') and attr.offload:
                                                            print(f"Nunchaku: Disabling CPU offload for {module_name}.{attr_name}")
                                                            attr.set_offload(False)
                                                            print(f"Nunchaku: CPU offload disabled for {module_name}.{attr_name}")
                                                    except Exception as e:
                                                        print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                
                                                # Clear offload_manager if it exists
                                                if hasattr(attr, 'offload_manager') and attr.offload_manager is not None:
                                                    try:
                                                        print(f"Nunchaku: Clearing offload_manager for {module_name}.{attr_name}")
                                                        attr.offload_manager = None
                                                        print(f"Nunchaku: offload_manager cleared for {module_name}.{attr_name}")
                                                    except Exception as e:
                                                        print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                
                                                # Delete model data directly (not moving to CPU)
                                                print(f"Nunchaku: Attempting to delete model data...")
                                                
                                                # Clear model's internal state by deleting data
                                                try:
                                                    params_deleted = 0
                                                    buffers_deleted = 0
                                                    
                                                    # Delete parameters (only top-level, not submodules)
                                                    if hasattr(attr, 'named_parameters'):
                                                        for name, param in list(attr.named_parameters(recurse=False)):
                                                            if param is not None:
                                                                try:
                                                                    if hasattr(param, 'data') and param.data is not None:
                                                                        del param.data
                                                                        params_deleted += 1
                                                                except Exception:
                                                                    pass
                                                    
                                                    # Delete buffers (only top-level, not submodules)
                                                    if hasattr(attr, 'named_buffers'):
                                                        for name, buffer in list(attr.named_buffers(recurse=False)):
                                                            if buffer is not None:
                                                                try:
                                                                    if hasattr(buffer, 'data') and buffer.data is not None:
                                                                        del buffer.data
                                                                        buffers_deleted += 1
                                                                except Exception:
                                                                    pass
                                                    
                                                    # Clear _parameters and _buffers dicts
                                                    if hasattr(attr, '_parameters'):
                                                        try:
                                                            for param_name in list(attr._parameters.keys()):
                                                                param = attr._parameters[param_name]
                                                                if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                    try:
                                                                        del param.data
                                                                    except Exception:
                                                                        pass
                                                            attr._parameters.clear()
                                                        except Exception:
                                                            pass
                                                    
                                                    if hasattr(attr, '_buffers'):
                                                        try:
                                                            for buffer_name in list(attr._buffers.keys()):
                                                                buffer = attr._buffers[buffer_name]
                                                                if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                    try:
                                                                        del buffer.data
                                                                    except Exception:
                                                                        pass
                                                            attr._buffers.clear()
                                                        except Exception:
                                                            pass
                                                    
                                                    # DO NOT recursively delete submodule parameters - it breaks model structure
                                                    # Submodules contain essential parameters like Linear.weight that must be preserved
                                                    # Only top-level parameters are deleted above (with recurse=False)
                                                    
                                                    if params_deleted > 0:
                                                        print(f"Nunchaku: Deleted {params_deleted} total parameters from {module_name}.{attr_name}")
                                                    if buffers_deleted > 0:
                                                        print(f"Nunchaku: Deleted {buffers_deleted} total buffers from {module_name}.{attr_name}")
                                                    # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                except Exception as e:
                                                    print(f"Nunchaku: Warning: Failed to delete model internal state: {e}")
                                                
                                                # Delete the model reference
                                                try:
                                                    delattr(module, attr_name)
                                                    print(f"Nunchaku: Deleted model reference from {module_name}.{attr_name}")
                                                except Exception as e:
                                                    print(f"Nunchaku: Warning: Failed to delete model reference: {e}")
                                                
                                                nunchaku_cleared += 1
                                                print(f"Nunchaku: Successfully cleared model ({model_type.__name__}) from {module_name}.{attr_name}")
                                                model_found = True
                                                break
                                            except Exception as e:
                                                print(f"Nunchaku: Error clearing model from {module_name}.{attr_name}: {e}")
                                                import traceback
                                                print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                    
                                    # Check if it's a NunchakuSDXL instance (SDXL model wrapper)
                                    if not model_found and nunchaku_sdxl_class is not None:
                                        try:
                                            if isinstance(attr, nunchaku_sdxl_class):
                                                if hasattr(attr, 'diffusion_model'):
                                                    diffusion_model = attr.diffusion_model
                                                    for model_type in nunchaku_model_types:
                                                        if isinstance(diffusion_model, model_type):
                                                            try:
                                                                print(f"Nunchaku: Found NunchakuSDXL instance with {model_type.__name__} at {module_name}.{attr_name} (id: {id(attr)})")
                                                                # Disable CPU offload first if enabled
                                                                if hasattr(diffusion_model, 'set_offload'):
                                                                    try:
                                                                        if hasattr(diffusion_model, 'offload') and diffusion_model.offload:
                                                                            print(f"Nunchaku: Disabling CPU offload for SDXL diffusion_model")
                                                                            diffusion_model.set_offload(False)
                                                                            print(f"Nunchaku: CPU offload disabled for SDXL diffusion_model")
                                                                    except Exception as e:
                                                                        print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                                
                                                                # Clear offload_manager
                                                                if hasattr(diffusion_model, 'offload_manager') and diffusion_model.offload_manager is not None:
                                                                    try:
                                                                        print(f"Nunchaku: Clearing offload_manager for SDXL diffusion_model")
                                                                        diffusion_model.offload_manager = None
                                                                        print(f"Nunchaku: offload_manager cleared for SDXL diffusion_model")
                                                                    except Exception as e:
                                                                        print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                                
                                                                # Delete SDXL diffusion_model data directly (not moving to CPU)
                                                                print(f"Nunchaku: Attempting to delete SDXL diffusion_model data...")
                                                                
                                                                # Delete model's internal state
                                                                try:
                                                                    params_deleted = 0
                                                                    buffers_deleted = 0
                                                                    
                                                                    # Delete parameters (only top-level, not submodules)
                                                                    if hasattr(diffusion_model, 'named_parameters'):
                                                                        for name, param in list(diffusion_model.named_parameters(recurse=False)):
                                                                            if param is not None:
                                                                                try:
                                                                                    if hasattr(param, 'data') and param.data is not None:
                                                                                        del param.data
                                                                                        params_deleted += 1
                                                                                except Exception:
                                                                                    pass
                                                                    
                                                                    # Delete buffers (only top-level, not submodules)
                                                                    if hasattr(diffusion_model, 'named_buffers'):
                                                                        for name, buffer in list(diffusion_model.named_buffers(recurse=False)):
                                                                            if buffer is not None:
                                                                                try:
                                                                                    if hasattr(buffer, 'data') and buffer.data is not None:
                                                                                        del buffer.data
                                                                                        buffers_deleted += 1
                                                                                except Exception:
                                                                                    pass
                                                                    
                                                                    # Clear _parameters and _buffers dicts
                                                                    if hasattr(diffusion_model, '_parameters'):
                                                                        try:
                                                                            for param_name in list(diffusion_model._parameters.keys()):
                                                                                param = diffusion_model._parameters[param_name]
                                                                                if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                                    try:
                                                                                        del param.data
                                                                                    except Exception:
                                                                                        pass
                                                                            diffusion_model._parameters.clear()
                                                                        except Exception:
                                                                            pass
                                                                    
                                                                    if hasattr(diffusion_model, '_buffers'):
                                                                        try:
                                                                            for buffer_name in list(diffusion_model._buffers.keys()):
                                                                                buffer = diffusion_model._buffers[buffer_name]
                                                                                if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                                    try:
                                                                                        del buffer.data
                                                                                    except Exception:
                                                                                        pass
                                                                            diffusion_model._buffers.clear()
                                                                        except Exception:
                                                                            pass
                                                                    
                                                                    # DO NOT recursively delete submodule parameters - it breaks model structure
                                                                    # Submodules contain essential parameters like Linear.weight that must be preserved
                                                                    # Only top-level parameters are deleted above (with recurse=False)
                                                                    
                                                                    # Try to clear any cached data or temporary attributes that might hold VRAM
                                                                    try:
                                                                        # Clear any cache-related attributes
                                                                        cache_attrs = ['_cache', 'cache', '_state_dict_cache', 'state_dict_cache', '_non_persistent_buffers_set']
                                                                        for cache_attr in cache_attrs:
                                                                            if hasattr(diffusion_model, cache_attr):
                                                                                try:
                                                                                    cache_val = getattr(diffusion_model, cache_attr)
                                                                                    if cache_val is not None:
                                                                                        if isinstance(cache_val, (dict, set)):
                                                                                            cache_val.clear()
                                                                                        elif hasattr(cache_val, 'clear'):
                                                                                            cache_val.clear()
                                                                                        setattr(diffusion_model, cache_attr, None)
                                                                                        print(f"Nunchaku: Cleared {cache_attr} from SDXL diffusion_model")
                                                                                except Exception:
                                                                                    pass
                                                                    except Exception:
                                                                        pass
                                                                    
                                                                    if params_deleted > 0:
                                                                        print(f"Nunchaku: Deleted {params_deleted} total parameters from SDXL diffusion_model")
                                                                    if buffers_deleted > 0:
                                                                        print(f"Nunchaku: Deleted {buffers_deleted} total buffers from SDXL diffusion_model")
                                                                    # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to delete SDXL diffusion_model internal state: {e}")
                                                                
                                                                # Clear the diffusion_model reference
                                                                try:
                                                                    attr.diffusion_model = None
                                                                    print(f"Nunchaku: Cleared diffusion_model reference from NunchakuSDXL instance")
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to clear diffusion_model reference: {e}")
                                                                
                                                                nunchaku_cleared += 1
                                                                print(f"Nunchaku: Successfully cleared SDXL model ({model_type.__name__}) from {module_name}.{attr_name}")
                                                                model_found = True
                                                                break
                                                            except Exception as e:
                                                                print(f"Nunchaku: Error clearing SDXL model from {module_name}.{attr_name}: {e}")
                                                                import traceback
                                                                print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                        except Exception as e:
                                            print(f"Nunchaku: Warning: Error checking NunchakuSDXL instance: {e}")
                                    
                                    # Check if it's a dict containing a model
                                    if not model_found and isinstance(attr, dict):
                                        if 'transformer' in attr:
                                            transformer_obj = attr.get('transformer')
                                            for model_type in nunchaku_model_types:
                                                if isinstance(transformer_obj, model_type):
                                                    try:
                                                        # Disable CPU offload first if enabled
                                                        if hasattr(transformer_obj, 'set_offload'):
                                                            try:
                                                                if hasattr(transformer_obj, 'offload') and transformer_obj.offload:
                                                                    transformer_obj.set_offload(False)
                                                            except Exception:
                                                                pass
                                                        
                                                        # Clear offload_manager
                                                        if hasattr(transformer_obj, 'offload_manager') and transformer_obj.offload_manager is not None:
                                                            try:
                                                                transformer_obj.offload_manager = None
                                                            except Exception:
                                                                pass
                                                        
                                                        # Delete transformer_obj data
                                                        try:
                                                            if hasattr(transformer_obj, 'named_parameters'):
                                                                for _, p in list(transformer_obj.named_parameters()):
                                                                    if p is not None and hasattr(p, 'data') and p.data is not None:
                                                                        try:
                                                                            del p.data
                                                                        except Exception:
                                                                            pass
                                                            if hasattr(transformer_obj, 'named_buffers'):
                                                                for _, b in list(transformer_obj.named_buffers()):
                                                                    if b is not None and hasattr(b, 'data') and b.data is not None:
                                                                        try:
                                                                            del b.data
                                                                        except Exception:
                                                                            pass
                                                            if hasattr(transformer_obj, '_modules'):
                                                                # DO NOT clear _modules - it contains module structure
                                                                # transformer_obj._modules.clear()  # Removed: clearing _modules breaks model structure
                                                                pass
                                                        except Exception:
                                                            pass
                                                        attr['transformer'] = None
                                                        nunchaku_cleared += 1
                                                        print(f"Deleted Nunchaku model ({model_type.__name__}) from dict.transformer in {module_name}.{attr_name}")
                                                        break
                                                    except Exception as e:
                                                        print(f"Error clearing Nunchaku model from dict in {module_name}.{attr_name}: {e}")
                                        
                                        # Check for model in dict (like ModelPatcher structure)
                                        if 'model' in attr:
                                            model_obj = attr.get('model')
                                            # Check if model_obj has diffusion_model with transformer
                                            if hasattr(model_obj, 'diffusion_model'):
                                                diffusion_model = model_obj.diffusion_model
                                                # Check if diffusion_model has model attribute (ComfyFluxWrapper structure)
                                                if hasattr(diffusion_model, 'model'):
                                                    transformer_obj = diffusion_model.model
                                                    for model_type in nunchaku_model_types:
                                                        if isinstance(transformer_obj, model_type):
                                                            try:
                                                                # Disable CPU offload first if enabled
                                                                if hasattr(transformer_obj, 'set_offload'):
                                                                    try:
                                                                        if hasattr(transformer_obj, 'offload') and transformer_obj.offload:
                                                                            transformer_obj.set_offload(False)
                                                                    except Exception:
                                                                        pass
                                                                
                                                                # Clear offload_manager
                                                                if hasattr(transformer_obj, 'offload_manager') and transformer_obj.offload_manager is not None:
                                                                    try:
                                                                        transformer_obj.offload_manager = None
                                                                    except Exception:
                                                                        pass
                                                                
                                                                # Delete transformer_obj data
                                                                try:
                                                                    if hasattr(transformer_obj, 'named_parameters'):
                                                                        for _, p in list(transformer_obj.named_parameters()):
                                                                            if p is not None and hasattr(p, 'data') and p.data is not None:
                                                                                try:
                                                                                    del p.data
                                                                                except Exception:
                                                                                    pass
                                                                    if hasattr(transformer_obj, 'named_buffers'):
                                                                        for _, b in list(transformer_obj.named_buffers()):
                                                                            if b is not None and hasattr(b, 'data') and b.data is not None:
                                                                                try:
                                                                                    del b.data
                                                                                except Exception:
                                                                                    pass
                                                                    if hasattr(transformer_obj, '_modules'):
                                                                        # DO NOT clear _modules - it contains module structure
                                                                        # transformer_obj._modules.clear()  # Removed: clearing _modules breaks model structure
                                                                        pass
                                                                except Exception:
                                                                    pass
                                                                nunchaku_cleared += 1
                                                                print(f"Deleted Nunchaku model ({model_type.__name__}) from dict.model.diffusion_model.model in {module_name}.{attr_name}")
                                                                break
                                                            except Exception as e:
                                                                print(f"Error clearing Nunchaku model from nested structure in {module_name}.{attr_name}: {e}")
                                                # Also check if diffusion_model itself is a nunchaku model
                                                for model_type in nunchaku_model_types:
                                                    if isinstance(diffusion_model, model_type):
                                                        try:
                                                            # Disable CPU offload first if enabled
                                                            if hasattr(diffusion_model, 'set_offload'):
                                                                try:
                                                                    if hasattr(diffusion_model, 'offload') and diffusion_model.offload:
                                                                        diffusion_model.set_offload(False)
                                                                except Exception:
                                                                    pass
                                                            
                                                            # Clear offload_manager
                                                            if hasattr(diffusion_model, 'offload_manager') and diffusion_model.offload_manager is not None:
                                                                try:
                                                                    diffusion_model.offload_manager = None
                                                                except Exception:
                                                                    pass
                                                            
                                                            # Delete diffusion_model data recursively
                                                            try:
                                                                params_deleted = 0
                                                                buffers_deleted = 0
                                                                
                                                                # Recursively delete all parameters and buffers (including submodules)
                                                                # This fully frees VRAM while preserving module structure for re-loading
                                                                # DO NOT recursively delete submodule parameters - it breaks model structure
                                                                # Submodules contain essential parameters like Linear.weight that must be preserved
                                                                # Only top-level parameters are deleted above (with recurse=False)
                                                                
                                                                if params_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {params_deleted} total parameters from diffusion_model in {module_name}.{attr_name}")
                                                                if buffers_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {buffers_deleted} total buffers from diffusion_model in {module_name}.{attr_name}")
                                                                # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                            except Exception:
                                                                pass
                                                            nunchaku_cleared += 1
                                                            print(f"Deleted Nunchaku model ({model_type.__name__}) from dict.model.diffusion_model in {module_name}.{attr_name}")
                                                            break
                                                        except Exception as e:
                                                            print(f"Error clearing Nunchaku model from diffusion_model in {module_name}.{attr_name}: {e}")
                                except Exception:
                                    pass
                        except Exception as e:
                            print(f"Nunchaku: Error checking module {module_name}: {e}")
                    print(f"Nunchaku: Method 1 complete - checked {modules_checked} modules, cleared {nunchaku_cleared} model(s)")
                    
                    # Method 2: Search in ComfyUI's current_loaded_models for Nunchaku models
                    print("Nunchaku: Method 2 - Searching ComfyUI current_loaded_models for models...")
                    try:
                        import comfy.model_management
                        if hasattr(comfy.model_management, "current_loaded_models"):
                            current_loaded_models = comfy.model_management.current_loaded_models
                            loaded_models_checked = 0
                            for loaded_model in current_loaded_models:
                                if loaded_model is None:
                                    continue
                                loaded_models_checked += 1
                                try:
                                    if hasattr(loaded_model, "model"):
                                        model = loaded_model.model
                                        
                                        # Check if model is a NunchakuSDXL instance (SDXL model wrapper)
                                        if nunchaku_sdxl_class is not None and isinstance(model, nunchaku_sdxl_class):
                                            if hasattr(model, "diffusion_model"):
                                                diffusion_model = model.diffusion_model
                                                for model_type in nunchaku_model_types:
                                                    if isinstance(diffusion_model, model_type):
                                                        try:
                                                            print(f"Nunchaku: Found NunchakuSDXL instance with {model_type.__name__} in ComfyUI model management (id: {id(model)})")
                                                            # Disable CPU offload first if enabled
                                                            if hasattr(diffusion_model, 'set_offload'):
                                                                try:
                                                                    if hasattr(diffusion_model, 'offload') and diffusion_model.offload:
                                                                        print(f"Nunchaku: Disabling CPU offload for SDXL diffusion_model in ComfyUI")
                                                                        diffusion_model.set_offload(False)
                                                                        print(f"Nunchaku: CPU offload disabled for SDXL diffusion_model in ComfyUI")
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                            
                                                            # Clear offload_manager
                                                            if hasattr(diffusion_model, 'offload_manager') and diffusion_model.offload_manager is not None:
                                                                try:
                                                                    print(f"Nunchaku: Clearing offload_manager for SDXL diffusion_model in ComfyUI")
                                                                    diffusion_model.offload_manager = None
                                                                    print(f"Nunchaku: offload_manager cleared for SDXL diffusion_model in ComfyUI")
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                            
                                                            # Delete SDXL diffusion_model data
                                                            print(f"Nunchaku: Attempting to delete SDXL diffusion_model data in ComfyUI...")
                                                            try:
                                                                params_deleted = 0
                                                                buffers_deleted = 0
                                                                
                                                                # Delete parameters (only top-level, not submodules)
                                                                if hasattr(diffusion_model, 'named_parameters'):
                                                                    for name, param in list(diffusion_model.named_parameters(recurse=False)):
                                                                        if param is not None:
                                                                            try:
                                                                                if hasattr(param, 'data') and param.data is not None:
                                                                                    del param.data
                                                                                    params_deleted += 1
                                                                            except Exception:
                                                                                pass
                                                                
                                                                # Delete buffers (only top-level, not submodules)
                                                                if hasattr(diffusion_model, 'named_buffers'):
                                                                    for name, buffer in list(diffusion_model.named_buffers(recurse=False)):
                                                                        if buffer is not None:
                                                                            try:
                                                                                if hasattr(buffer, 'data') and buffer.data is not None:
                                                                                    del buffer.data
                                                                                    buffers_deleted += 1
                                                                            except Exception:
                                                                                pass
                                                                
                                                                # Clear _parameters and _buffers dicts
                                                                if hasattr(diffusion_model, '_parameters'):
                                                                    try:
                                                                        for param_name in list(diffusion_model._parameters.keys()):
                                                                            param = diffusion_model._parameters[param_name]
                                                                            if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                                try:
                                                                                    del param.data
                                                                                except Exception:
                                                                                    pass
                                                                        diffusion_model._parameters.clear()
                                                                    except Exception:
                                                                        pass
                                                                
                                                                if hasattr(diffusion_model, '_buffers'):
                                                                    try:
                                                                        for buffer_name in list(diffusion_model._buffers.keys()):
                                                                            buffer = diffusion_model._buffers[buffer_name]
                                                                            if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                                try:
                                                                                    del buffer.data
                                                                                except Exception:
                                                                                    pass
                                                                        diffusion_model._buffers.clear()
                                                                    except Exception:
                                                                        pass
                                                                
                                                                # DO NOT recursively delete submodule parameters - it breaks model structure
                                                                # Submodules contain essential parameters like Linear.weight that must be preserved
                                                                # Only top-level parameters are deleted above (with recurse=False)
                                                                
                                                                # Try to clear any cached data or temporary attributes that might hold VRAM
                                                                try:
                                                                    # Clear any cache-related attributes
                                                                    cache_attrs = ['_cache', 'cache', '_state_dict_cache', 'state_dict_cache', '_non_persistent_buffers_set']
                                                                    for cache_attr in cache_attrs:
                                                                        if hasattr(diffusion_model, cache_attr):
                                                                            try:
                                                                                cache_val = getattr(diffusion_model, cache_attr)
                                                                                if cache_val is not None:
                                                                                    if isinstance(cache_val, (dict, set)):
                                                                                        cache_val.clear()
                                                                                    elif hasattr(cache_val, 'clear'):
                                                                                        cache_val.clear()
                                                                                    setattr(diffusion_model, cache_attr, None)
                                                                                    print(f"Nunchaku: Cleared {cache_attr} from SDXL diffusion_model in ComfyUI")
                                                                            except Exception:
                                                                                pass
                                                                except Exception:
                                                                    pass
                                                                
                                                                if params_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {params_deleted} total parameters from SDXL diffusion_model in ComfyUI")
                                                                if buffers_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {buffers_deleted} total buffers from SDXL diffusion_model in ComfyUI")
                                                                # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to delete SDXL diffusion_model internal state: {e}")
                                                            
                                                            # Mark as not currently used and unload
                                                            loaded_model.currently_used = False
                                                            print(f"Nunchaku: Unloading SDXL model from ComfyUI model management...")
                                                            if hasattr(loaded_model, "model_unload"):
                                                                loaded_model.model_unload()
                                                                print(f"Nunchaku: SDXL model unloaded from ComfyUI model management")
                                                            nunchaku_cleared += 1
                                                            print(f"Nunchaku: Successfully cleared SDXL model ({model_type.__name__}) from ComfyUI model management")
                                                            break
                                                        except Exception as e:
                                                            print(f"Nunchaku: Error clearing SDXL model from ComfyUI model management: {e}")
                                                            import traceback
                                                            print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                        
                                        # Check if model has diffusion_model attribute
                                        if hasattr(model, "diffusion_model"):
                                            diffusion_model = model.diffusion_model
                                            # Check ComfyFluxWrapper structure: diffusion_model.model
                                            if hasattr(diffusion_model, "model"):
                                                transformer = diffusion_model.model
                                                for model_type in nunchaku_model_types:
                                                    if isinstance(transformer, model_type):
                                                        try:
                                                            print(f"Nunchaku: Found model instance ({model_type.__name__}) in ComfyUI model management (transformer, id: {id(transformer)})")
                                                            # Disable CPU offload first if enabled
                                                            if hasattr(transformer, 'set_offload'):
                                                                try:
                                                                    if hasattr(transformer, 'offload') and transformer.offload:
                                                                        print(f"Nunchaku: Disabling CPU offload for ComfyUI model")
                                                                        transformer.set_offload(False)
                                                                        print(f"Nunchaku: CPU offload disabled for ComfyUI model")
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                            
                                                            # Clear offload_manager
                                                            if hasattr(transformer, 'offload_manager') and transformer.offload_manager is not None:
                                                                try:
                                                                    print(f"Nunchaku: Clearing offload_manager for ComfyUI model")
                                                                    transformer.offload_manager = None
                                                                    print(f"Nunchaku: offload_manager cleared for ComfyUI model")
                                                                except Exception as e:
                                                                    print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                            
                                                            # Delete model data
                                                            print(f"Nunchaku: Attempting to delete model data in ComfyUI...")
                                                            try:
                                                                params_deleted = 0
                                                                buffers_deleted = 0
                                                                
                                                                # Delete parameters (only top-level, not submodules)
                                                                if hasattr(transformer, 'named_parameters'):
                                                                    for name, param in list(transformer.named_parameters(recurse=False)):
                                                                        if param is not None:
                                                                            try:
                                                                                if hasattr(param, 'data') and param.data is not None:
                                                                                    del param.data
                                                                                    params_deleted += 1
                                                                            except Exception:
                                                                                pass
                                                                
                                                                # Delete buffers (only top-level, not submodules)
                                                                if hasattr(transformer, 'named_buffers'):
                                                                    for name, buffer in list(transformer.named_buffers(recurse=False)):
                                                                        if buffer is not None:
                                                                            try:
                                                                                if hasattr(buffer, 'data') and buffer.data is not None:
                                                                                    del buffer.data
                                                                                    buffers_deleted += 1
                                                                            except Exception:
                                                                                pass
                                                                
                                                                # Clear _parameters and _buffers dicts
                                                                if hasattr(transformer, '_parameters'):
                                                                    try:
                                                                        for param_name in list(transformer._parameters.keys()):
                                                                            param = transformer._parameters[param_name]
                                                                            if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                                try:
                                                                                    del param.data
                                                                                except Exception:
                                                                                    pass
                                                                        transformer._parameters.clear()
                                                                    except Exception:
                                                                        pass
                                                                
                                                                if hasattr(transformer, '_buffers'):
                                                                    try:
                                                                        for buffer_name in list(transformer._buffers.keys()):
                                                                            buffer = transformer._buffers[buffer_name]
                                                                            if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                                try:
                                                                                    del buffer.data
                                                                                except Exception:
                                                                                    pass
                                                                        transformer._buffers.clear()
                                                                    except Exception:
                                                                        pass
                                                                
                                                                # Recursively delete all parameters and buffers (including submodules)
                                                                # This fully frees VRAM while preserving module structure for re-loading
                                                                # DO NOT recursively delete submodule parameters - it breaks model structure
                                                                # Submodules contain essential parameters like Linear.weight that must be preserved
                                                                # Only top-level parameters are deleted above (with recurse=False)
                                                                
                                                                if params_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {params_deleted} total parameters from ComfyUI model")
                                                                if buffers_deleted > 0:
                                                                    print(f"Nunchaku: Deleted {buffers_deleted} total buffers from ComfyUI model")
                                                                # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to delete model internal state: {e}")
                                                            
                                                            # Mark as not currently used
                                                            loaded_model.currently_used = False
                                                            # Unload the model
                                                            print(f"Nunchaku: Unloading model from ComfyUI model management...")
                                                            if hasattr(loaded_model, "model_unload"):
                                                                loaded_model.model_unload()
                                                                print(f"Nunchaku: Model unloaded from ComfyUI model management")
                                                            nunchaku_cleared += 1
                                                            print(f"Nunchaku: Successfully cleared model ({model_type.__name__}) from ComfyUI model management")
                                                            break
                                                        except Exception as e:
                                                            print(f"Nunchaku: Error clearing Nunchaku model from ComfyUI model management: {e}")
                                                            import traceback
                                                            print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                            # Check if diffusion_model itself is nunchaku model
                                            for model_type in nunchaku_model_types:
                                                if isinstance(diffusion_model, model_type):
                                                    try:
                                                        print(f"Nunchaku: Found model instance ({model_type.__name__}) in ComfyUI model management (diffusion_model, id: {id(diffusion_model)})")
                                                        # Disable CPU offload first if enabled
                                                        if hasattr(diffusion_model, 'set_offload'):
                                                            try:
                                                                if hasattr(diffusion_model, 'offload') and diffusion_model.offload:
                                                                    print(f"Nunchaku: Disabling CPU offload for ComfyUI model (diffusion_model)")
                                                                    diffusion_model.set_offload(False)
                                                                    print(f"Nunchaku: CPU offload disabled for ComfyUI model (diffusion_model)")
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                        
                                                        # Clear offload_manager
                                                        if hasattr(diffusion_model, 'offload_manager') and diffusion_model.offload_manager is not None:
                                                            try:
                                                                print(f"Nunchaku: Clearing offload_manager for ComfyUI model (diffusion_model)")
                                                                diffusion_model.offload_manager = None
                                                                print(f"Nunchaku: offload_manager cleared for ComfyUI model (diffusion_model)")
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                        
                                                        # Delete model data
                                                        print(f"Nunchaku: Attempting to delete model data in ComfyUI (diffusion_model)...")
                                                        try:
                                                            params_deleted = 0
                                                            buffers_deleted = 0
                                                            
                                                            # Delete parameters (only top-level, not submodules)
                                                            if hasattr(diffusion_model, 'named_parameters'):
                                                                for name, param in list(diffusion_model.named_parameters(recurse=False)):
                                                                    if param is not None:
                                                                        try:
                                                                            if hasattr(param, 'data') and param.data is not None:
                                                                                del param.data
                                                                                params_deleted += 1
                                                                        except Exception:
                                                                            pass
                                                            
                                                            # Delete buffers (only top-level, not submodules)
                                                            if hasattr(diffusion_model, 'named_buffers'):
                                                                for name, buffer in list(diffusion_model.named_buffers(recurse=False)):
                                                                    if buffer is not None:
                                                                        try:
                                                                            if hasattr(buffer, 'data') and buffer.data is not None:
                                                                                del buffer.data
                                                                                buffers_deleted += 1
                                                                        except Exception:
                                                                            pass
                                                            
                                                            # Clear _parameters and _buffers dicts
                                                            if hasattr(diffusion_model, '_parameters'):
                                                                try:
                                                                    for param_name in list(diffusion_model._parameters.keys()):
                                                                        param = diffusion_model._parameters[param_name]
                                                                        if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                            try:
                                                                                del param.data
                                                                            except Exception:
                                                                                pass
                                                                    diffusion_model._parameters.clear()
                                                                except Exception:
                                                                    pass
                                                            
                                                            if hasattr(diffusion_model, '_buffers'):
                                                                try:
                                                                    for buffer_name in list(diffusion_model._buffers.keys()):
                                                                        buffer = diffusion_model._buffers[buffer_name]
                                                                        if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                            try:
                                                                                del buffer.data
                                                                            except Exception:
                                                                                pass
                                                                    diffusion_model._buffers.clear()
                                                                except Exception:
                                                                    pass
                                                            
                                                            # DO NOT recursively delete submodule parameters - it breaks model structure
                                                            # Submodules contain essential parameters like Linear.weight that must be preserved
                                                            # Only top-level parameters are deleted above (with recurse=False)
                                                                
                                                            if params_deleted > 0:
                                                                print(f"Nunchaku: Deleted {params_deleted} total parameters from ComfyUI model (diffusion_model)")
                                                            if buffers_deleted > 0:
                                                                print(f"Nunchaku: Deleted {buffers_deleted} total buffers from ComfyUI model (diffusion_model)")
                                                            # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                        except Exception as e:
                                                            print(f"Nunchaku: Warning: Failed to delete model internal state: {e}")
                                                        
                                                        loaded_model.currently_used = False
                                                        print(f"Nunchaku: Unloading model from ComfyUI model management (diffusion_model)...")
                                                        if hasattr(loaded_model, "model_unload"):
                                                            loaded_model.model_unload()
                                                            print(f"Nunchaku: Model unloaded from ComfyUI model management (diffusion_model)")
                                                        nunchaku_cleared += 1
                                                        print(f"Nunchaku: Successfully cleared model ({model_type.__name__}) from ComfyUI model management (diffusion_model)")
                                                        break
                                                    except Exception as e:
                                                        print(f"Nunchaku: Error clearing Nunchaku model from ComfyUI model management: {e}")
                                                        import traceback
                                                        print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                except Exception as e:
                                    print(f"Nunchaku: Warning: Error processing loaded model: {e}")
                            print(f"Nunchaku: Method 2 complete - checked {loaded_models_checked} loaded model(s)")
                    except Exception as e:
                        print(f"Nunchaku: Error checking ComfyUI model management for Nunchaku models: {e}")
                        import traceback
                        print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                    
                    # Method 3: Force clear GPU memory for any remaining nunchaku models
                    print("Nunchaku: Method 3 - Searching gc.get_objects() for models...")
                    if torch.cuda.is_available():
                        try:
                            objects_checked = 0
                            models_found_in_gc = 0
                            for obj in gc.get_objects():
                                objects_checked += 1
                                try:
                                    # Check if obj is a NunchakuSDXL instance (SDXL model wrapper)
                                    if nunchaku_sdxl_class is not None and isinstance(obj, nunchaku_sdxl_class):
                                        if hasattr(obj, 'diffusion_model'):
                                            diffusion_model = obj.diffusion_model
                                            for model_type in nunchaku_model_types:
                                                if isinstance(diffusion_model, model_type):
                                                    models_found_in_gc += 1
                                                    try:
                                                        print(f"Nunchaku: Found NunchakuSDXL instance with {model_type.__name__} in gc.get_objects() (id: {id(obj)})")
                                                        # Disable CPU offload first if enabled
                                                        if hasattr(diffusion_model, 'set_offload'):
                                                            try:
                                                                if hasattr(diffusion_model, 'offload') and diffusion_model.offload:
                                                                    print(f"Nunchaku: Disabling CPU offload for SDXL diffusion_model in gc.get_objects()")
                                                                    diffusion_model.set_offload(False)
                                                                    print(f"Nunchaku: CPU offload disabled for SDXL diffusion_model in gc.get_objects()")
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                        
                                                        # Clear offload_manager
                                                        if hasattr(diffusion_model, 'offload_manager') and diffusion_model.offload_manager is not None:
                                                            try:
                                                                print(f"Nunchaku: Clearing offload_manager for SDXL diffusion_model in gc.get_objects()")
                                                                diffusion_model.offload_manager = None
                                                                print(f"Nunchaku: offload_manager cleared for SDXL diffusion_model in gc.get_objects()")
                                                            except Exception as e:
                                                                print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                        
                                                        # Delete SDXL diffusion_model data directly
                                                        print(f"Nunchaku: Attempting to delete SDXL diffusion_model data...")
                                                        
                                                        # Delete SDXL diffusion_model data
                                                        try:
                                                            params_deleted = 0
                                                            buffers_deleted = 0
                                                            
                                                            # Delete parameters (only top-level, not submodules)
                                                            if hasattr(diffusion_model, 'named_parameters'):
                                                                for name, param in list(diffusion_model.named_parameters(recurse=False)):
                                                                    if param is not None:
                                                                        try:
                                                                            if hasattr(param, 'data') and param.data is not None:
                                                                                del param.data
                                                                                params_deleted += 1
                                                                        except Exception:
                                                                            pass
                                                            
                                                            # Delete buffers (only top-level, not submodules)
                                                            if hasattr(diffusion_model, 'named_buffers'):
                                                                for name, buffer in list(diffusion_model.named_buffers(recurse=False)):
                                                                    if buffer is not None:
                                                                        try:
                                                                            if hasattr(buffer, 'data') and buffer.data is not None:
                                                                                del buffer.data
                                                                                buffers_deleted += 1
                                                                        except Exception:
                                                                            pass
                                                            
                                                            # Clear _parameters and _buffers dicts
                                                            if hasattr(diffusion_model, '_parameters'):
                                                                try:
                                                                    for param_name in list(diffusion_model._parameters.keys()):
                                                                        param = diffusion_model._parameters[param_name]
                                                                        if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                            try:
                                                                                del param.data
                                                                            except Exception:
                                                                                pass
                                                                    diffusion_model._parameters.clear()
                                                                except Exception:
                                                                    pass
                                                            
                                                            if hasattr(diffusion_model, '_buffers'):
                                                                try:
                                                                    for buffer_name in list(diffusion_model._buffers.keys()):
                                                                        buffer = diffusion_model._buffers[buffer_name]
                                                                        if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                            try:
                                                                                del buffer.data
                                                                            except Exception:
                                                                                pass
                                                                    diffusion_model._buffers.clear()
                                                                except Exception:
                                                                    pass
                                                            
                                                            # DO NOT recursively delete submodule parameters - it breaks model structure
                                                            # Submodules contain essential parameters like Linear.weight that must be preserved
                                                            # Only top-level parameters are deleted above (with recurse=False)
                                                                
                                                            if params_deleted > 0:
                                                                print(f"Nunchaku: Deleted {params_deleted} total parameters from SDXL diffusion_model in gc.get_objects()")
                                                            if buffers_deleted > 0:
                                                                print(f"Nunchaku: Deleted {buffers_deleted} total buffers from SDXL diffusion_model in gc.get_objects()")
                                                            # Module structure (_modules) is preserved for re-loading via load_state_dict
                                                            print(f"Nunchaku: Deleted SDXL diffusion_model internal state from gc.get_objects()")
                                                        except Exception as e:
                                                            print(f"Nunchaku: Warning: Failed to delete SDXL diffusion_model internal state from gc.get_objects(): {e}")
                                                        
                                                        print(f"Nunchaku: Successfully cleared SDXL model ({model_type.__name__}) from gc.get_objects()")
                                                    except Exception as e:
                                                        print(f"Nunchaku: Error clearing SDXL model from gc.get_objects(): {e}")
                                                        import traceback
                                                        print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                    
                                    for model_type in nunchaku_model_types:
                                        if isinstance(obj, model_type):
                                            models_found_in_gc += 1
                                            try:
                                                print(f"Nunchaku: Found model instance ({model_type.__name__}) in gc.get_objects() (id: {id(obj)})")
                                                # Disable CPU offload first if enabled
                                                if hasattr(obj, 'set_offload'):
                                                    try:
                                                        if hasattr(obj, 'offload') and obj.offload:
                                                            print(f"Nunchaku: Disabling CPU offload for gc.get_objects() model")
                                                            obj.set_offload(False)
                                                            print(f"Nunchaku: CPU offload disabled for gc.get_objects() model")
                                                    except Exception as e:
                                                        print(f"Nunchaku: Warning: Failed to disable CPU offload: {e}")
                                                
                                                # Clear offload_manager
                                                if hasattr(obj, 'offload_manager') and obj.offload_manager is not None:
                                                    try:
                                                        print(f"Nunchaku: Clearing offload_manager for gc.get_objects() model")
                                                        obj.offload_manager = None
                                                        print(f"Nunchaku: offload_manager cleared for gc.get_objects() model")
                                                    except Exception as e:
                                                        print(f"Nunchaku: Warning: Failed to clear offload_manager: {e}")
                                                
                                                # Delete model data directly
                                                print(f"Nunchaku: Attempting to delete model data...")
                                                
                                                # Delete model's internal state
                                                try:
                                                    params_deleted = 0
                                                    buffers_deleted = 0
                                                    
                                                    # Delete parameters (only top-level, not submodules)
                                                    if hasattr(obj, 'named_parameters'):
                                                        for name, param in list(obj.named_parameters(recurse=False)):
                                                            if param is not None:
                                                                try:
                                                                    if hasattr(param, 'data') and param.data is not None:
                                                                        del param.data
                                                                        params_deleted += 1
                                                                except Exception:
                                                                    pass
                                                        
                                                    # Delete buffers (only top-level, not submodules)
                                                    if hasattr(obj, 'named_buffers'):
                                                        for name, buffer in list(obj.named_buffers(recurse=False)):
                                                            if buffer is not None:
                                                                try:
                                                                    if hasattr(buffer, 'data') and buffer.data is not None:
                                                                        del buffer.data
                                                                        buffers_deleted += 1
                                                                except Exception:
                                                                    pass
                                                    
                                                    # DO NOT recursively delete submodule parameters - it breaks model structure
                                                    # Submodules contain essential parameters like Linear.weight that must be preserved
                                                    # Only top-level parameters are deleted above (with recurse=False)
                                                    
                                                    # Clear _parameters and _buffers dicts directly
                                                    if hasattr(obj, '_parameters'):
                                                        try:
                                                            for param_name in list(obj._parameters.keys()):
                                                                param = obj._parameters[param_name]
                                                                if param is not None and hasattr(param, 'data') and param.data is not None:
                                                                    try:
                                                                        del param.data
                                                                    except Exception:
                                                                        pass
                                                            obj._parameters.clear()
                                                        except Exception:
                                                            pass
                                                    
                                                    if hasattr(obj, '_buffers'):
                                                        try:
                                                            for buffer_name in list(obj._buffers.keys()):
                                                                buffer = obj._buffers[buffer_name]
                                                                if buffer is not None and hasattr(buffer, 'data') and buffer.data is not None:
                                                                    try:
                                                                        del buffer.data
                                                                    except Exception:
                                                                        pass
                                                            obj._buffers.clear()
                                                        except Exception:
                                                            pass
                                                    
                                                    # Try to clear any cached data or temporary attributes that might hold VRAM
                                                    try:
                                                        # Clear any cache-related attributes
                                                        cache_attrs = ['_cache', 'cache', '_state_dict_cache', 'state_dict_cache', '_non_persistent_buffers_set']
                                                        for cache_attr in cache_attrs:
                                                            if hasattr(obj, cache_attr):
                                                                try:
                                                                    cache_val = getattr(obj, cache_attr)
                                                                    if cache_val is not None:
                                                                        if isinstance(cache_val, (dict, set)):
                                                                            cache_val.clear()
                                                                        elif hasattr(cache_val, 'clear'):
                                                                            cache_val.clear()
                                                                        setattr(obj, cache_attr, None)
                                                                        print(f"Nunchaku: Cleared {cache_attr} from gc.get_objects() model")
                                                                except Exception:
                                                                    pass
                                                    except Exception:
                                                        pass
                                                    
                                                    if params_deleted > 0:
                                                        print(f"Nunchaku: Deleted {params_deleted} parameters from gc.get_objects() model")
                                                    if buffers_deleted > 0:
                                                        print(f"Nunchaku: Deleted {buffers_deleted} buffers from gc.get_objects() model")
                                                    # DO NOT clear _modules - it contains module structure
                                                    # if hasattr(obj, '_modules'):  # Removed
                                                    #     print(f"Nunchaku: Cleared _modules dict from gc.get_objects() model")  # Removed
                                                    print(f"Nunchaku: Cleared model internal state from gc.get_objects()")
                                                except Exception as e:
                                                    print(f"Nunchaku: Warning: Failed to clear model internal state from gc.get_objects(): {e}")
                                                    import traceback
                                                    print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                                
                                                print(f"Nunchaku: Successfully cleared model ({model_type.__name__}) from gc.get_objects()")
                                            except Exception as e:
                                                print(f"Nunchaku: Error clearing model from gc.get_objects(): {e}")
                                                import traceback
                                                print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                                            break
                                except Exception:
                                    pass
                            print(f"Nunchaku: Method 3 complete - checked {objects_checked} objects, found {models_found_in_gc} models")
                        except Exception as e:
                            print(f"Nunchaku: Error in GPU memory cleanup: {e}")
                            import traceback
                            print(f"Nunchaku: Traceback: {traceback.format_exc()}")
                    
                    # Force garbage collection and clear GPU cache (more aggressively)
                    print("Nunchaku: Running garbage collection...")
                    gc.collect()
                    gc.collect()  # Run twice to ensure cleanup
                    gc.collect()  # Run third time for more aggressive cleanup
                    if _db.is_xpu():
                        _xpu_cleared = _db.xpu_clear_cache_all_devices()
                        print(f"Nunchaku: Clearing XPU cache... ({_xpu_cleared} device(s))")
                    if torch.cuda.is_available():
                        print("Nunchaku: Clearing CUDA cache...")
                        # Clear cache for all devices (more aggressively)
                        for device_idx in range(torch.cuda.device_count()):
                            with torch.cuda.device(device_idx):
                                torch.cuda.empty_cache()
                                torch.cuda.ipc_collect()
                                torch.cuda.empty_cache()  # Run twice
                        torch.cuda.synchronize()
                        # Additional cleanup: try to free memory fragments
                        try:
                            import torch._C
                            if hasattr(torch._C, '_cuda_emptyCache'):
                                torch._C._cuda_emptyCache()
                        except Exception:
                            pass
                        print("Nunchaku: CUDA cache cleared for all devices (aggressive cleanup)")
                    
                    if nunchaku_cleared > 0:
                        print(f"Nunchaku: Successfully cleared {nunchaku_cleared} model(s)")
                    else:
                        print("Nunchaku: No models found in memory (models may not be cached or already cleared)")
                else:
                    print("Nunchaku: nunchaku library not available or model types not found")
                    
            except Exception as e:
                print(f"Nunchaku: Error purging models: {e}")
                import traceback
                print(f"Nunchaku: Traceback: {traceback.format_exc()}")

        # Purge Ollama VRAM for comfyui-ollama + comfyui-ollama-describer.
        # Both packs talk to the external Ollama server (no in-process torch models).
        # describer defaults keep_model_alive=-1 (indefinite load) — must empty /api/ps.
        if purge_ollama:
            try:
                print("Ollama: Starting FULL purge (zero residual; includes comfyui-ollama-describer)...")
                import json
                import shutil
                import subprocess
                import time
                import urllib.error
                import urllib.request

                def _is_comfyui_ollama_module(mod_name: str) -> bool:
                    n = str(mod_name).replace("\\", "/").lower()
                    return (
                        "compfyuiollama" in n
                        or "comfyui-ollama" in n
                        or "comfyui_ollama" in n
                        or "ollama-describer" in n
                        or "ollama_describer" in n
                        or (n.endswith("deprecated_nodes") and "ollama" in n)
                    )

                def _normalize_ollama_url(host: str) -> str:
                    host = str(host).strip().rstrip("/")
                    if not host:
                        return ""
                    if not host.startswith("http"):
                        host = "http://" + host
                    return host.rstrip("/")

                def _ollama_urls() -> list:
                    urls = []
                    env_host = os.environ.get("OLLAMA_HOST") or os.environ.get("OLLAMA_BASE_URL")
                    if env_host:
                        u = _normalize_ollama_url(env_host)
                        if u:
                            urls.append(u)
                    # Harvest URLs from loaded ollama custom-node modules / node state
                    for mod_name, mod in list(sys.modules.items()):
                        if mod is None or not _is_comfyui_ollama_module(mod_name):
                            continue
                        print(f"Ollama: scanning module {mod_name}")
                        for attr in ("DEFAULT_URL", "OLLAMA_URL", "url", "base_url", "api_host"):
                            v = getattr(mod, attr, None)
                            if isinstance(v, str) and ("http://" in v or "https://" in v or "11434" in v):
                                u = _normalize_ollama_url(v)
                                if u:
                                    urls.append(u)
                        # comfyui-ollama-describer: class INPUT_TYPES defaults for api_host
                        for cls_name in (
                            "OllamaImageCaptioner",
                            "OllamaImageDescriber",
                            "OllamaTextDescriber",
                            "OllamaConnectivityV2",
                            "OllamaGenerateV2",
                        ):
                            cls = getattr(mod, cls_name, None)
                            if cls is None or not hasattr(cls, "INPUT_TYPES"):
                                continue
                            try:
                                spec = cls.INPUT_TYPES()
                                required = (spec or {}).get("required") or {}
                                for key in ("api_host", "url"):
                                    entry = required.get(key)
                                    if (
                                        isinstance(entry, tuple)
                                        and len(entry) >= 2
                                        and isinstance(entry[1], dict)
                                    ):
                                        default = entry[1].get("default")
                                        if isinstance(default, str) and default.strip():
                                            u = _normalize_ollama_url(default)
                                            if u:
                                                urls.append(u)
                            except Exception:
                                pass
                    try:
                        for obj in gc.get_objects():
                            try:
                                if not hasattr(obj, "__class__"):
                                    continue
                                cname = type(obj).__name__
                                # Client from ollama package (used by both packs)
                                if cname == "Client" and hasattr(obj, "host"):
                                    v = getattr(obj, "host", None)
                                    if isinstance(v, str) and v.strip():
                                        u = _normalize_ollama_url(v)
                                        if u:
                                            urls.append(u)
                                if "Ollama" not in cname and "ollama" not in cname.lower():
                                    if not (cname == "OllamaUtil"):
                                        continue
                                # describer uses api_host; comfyui-ollama uses url
                                for attr in ("url", "_url", "host", "base_url", "api_host"):
                                    v = getattr(obj, attr, None)
                                    if isinstance(v, str) and v.strip():
                                        u = _normalize_ollama_url(v)
                                        if u:
                                            urls.append(u)
                                # Nested client.host on OllamaUtil
                                client = getattr(obj, "client", None)
                                if client is not None:
                                    for attr in ("host", "base_url", "url"):
                                        v = getattr(client, attr, None)
                                        if isinstance(v, str) and v.strip():
                                            u = _normalize_ollama_url(v)
                                            if u:
                                                urls.append(u)
                                # OllamaConnectivityV2 returns dict via execute; instances may stash meta
                                for attr in ("saved_meta", "meta", "connectivity"):
                                    bag = getattr(obj, attr, None)
                                    if isinstance(bag, dict):
                                        u = bag.get("url") or bag.get("api_host")
                                        if not u and isinstance(bag.get("connectivity"), dict):
                                            u = bag["connectivity"].get("url") or bag["connectivity"].get(
                                                "api_host"
                                            )
                                        if isinstance(u, str) and u.strip():
                                            nu = _normalize_ollama_url(u)
                                            if nu:
                                                urls.append(nu)
                            except Exception:
                                pass
                    except Exception as e:
                        print(f"Ollama: URL harvest via gc skipped: {e}")
                    urls.append("http://127.0.0.1:11434")
                    urls.append("http://localhost:11434")
                    seen = set()
                    out = []
                    for u in urls:
                        u = str(u).rstrip("/")
                        if u and u not in seen:
                            seen.add(u)
                            out.append(u)
                    return out

                def _http_json(method: str, url: str, body: dict | None = None, timeout: float = 30.0):
                    data = None
                    headers = {"Accept": "application/json"}
                    if body is not None:
                        data = json.dumps(body).encode("utf-8")
                        headers["Content-Type"] = "application/json"
                    req = urllib.request.Request(url, data=data, headers=headers, method=method)
                    with urllib.request.urlopen(req, timeout=timeout) as resp:
                        raw = resp.read()
                        if not raw:
                            return None
                        return json.loads(raw.decode("utf-8", errors="ignore"))

                def _model_names_from_ps(payload) -> list:
                    names = []
                    if payload is None:
                        return names
                    if isinstance(payload, dict):
                        models = payload.get("models")
                    elif isinstance(payload, list):
                        models = payload
                    else:
                        models = getattr(payload, "models", None)
                    for m in models or []:
                        name = None
                        if isinstance(m, dict):
                            name = m.get("model") or m.get("name")
                        else:
                            name = getattr(m, "model", None) or getattr(m, "name", None)
                        if name:
                            names.append(str(name))
                    # unique, stable
                    seen = set()
                    out = []
                    for n in names:
                        if n not in seen:
                            seen.add(n)
                            out.append(n)
                    return out

                def _ps_names(base_url: str) -> list:
                    ps_url = base_url.rstrip("/") + "/api/ps"
                    try:
                        return _model_names_from_ps(_http_json("GET", ps_url, None, timeout=10.0))
                    except Exception as e:
                        print(f"Ollama: GET {ps_url} failed: {e}")
                        return []

                def _unload_one_http(base_url: str, name: str) -> None:
                    root = base_url.rstrip("/")
                    # Official unload: empty prompt/messages + keep_alive 0 (int and "0"), stream false
                    bodies_gen = (
                        {"model": name, "prompt": "", "keep_alive": 0, "stream": False},
                        {"model": name, "keep_alive": 0, "stream": False},
                        {"model": name, "prompt": "", "keep_alive": "0", "stream": False},
                    )
                    for body in bodies_gen:
                        try:
                            _http_json("POST", root + "/api/generate", body, timeout=120.0)
                            print(f"Ollama: /api/generate keep_alive=0 -> {name}")
                            break
                        except Exception as e:
                            print(f"Ollama: /api/generate unload try failed for {name}: {e}")
                    bodies_chat = (
                        {"model": name, "messages": [], "keep_alive": 0, "stream": False},
                        {"model": name, "messages": [], "keep_alive": "0", "stream": False},
                    )
                    for body in bodies_chat:
                        try:
                            _http_json("POST", root + "/api/chat", body, timeout=120.0)
                            print(f"Ollama: /api/chat keep_alive=0 -> {name}")
                            break
                        except Exception as e:
                            print(f"Ollama: /api/chat unload try failed for {name}: {e}")

                def _unload_one_client(client, name: str) -> None:
                    for kwargs in (
                        {"model": name, "prompt": "", "keep_alive": 0},
                        {"model": name, "prompt": "", "keep_alive": "0"},
                    ):
                        try:
                            client.generate(**kwargs)
                            print(f"Ollama: Client.generate keep_alive=0 -> {name}")
                            break
                        except Exception as e:
                            print(f"Ollama: Client.generate failed for {name}: {e}")
                    if hasattr(client, "chat") and callable(client.chat):
                        for kwargs in (
                            {"model": name, "messages": [], "keep_alive": 0},
                            {"model": name, "messages": [], "keep_alive": "0"},
                        ):
                            try:
                                client.chat(**kwargs)
                                print(f"Ollama: Client.chat keep_alive=0 -> {name}")
                                break
                            except Exception as e:
                                print(f"Ollama: Client.chat failed for {name}: {e}")

                def _ollama_stop_cli(name: str) -> None:
                    try:
                        r = subprocess.run(
                            ["ollama", "stop", name],
                            capture_output=True,
                            text=True,
                            timeout=60,
                            shell=False,
                        )
                        print(
                            f"Ollama: CLI stop {name} rc={r.returncode} "
                            f"stdout={(r.stdout or '').strip()[:200]} "
                            f"stderr={(r.stderr or '').strip()[:200]}"
                        )
                    except FileNotFoundError:
                        print("Ollama: CLI `ollama` not on PATH (skipped)")
                    except Exception as e:
                        print(f"Ollama: CLI stop failed for {name}: {e}")

                def _purge_server_until_empty(base_url: str, max_rounds: int = 8) -> tuple:
                    """Return (unload_attempts, residual_names). residual must be [] for success."""
                    attempts = 0
                    client = None
                    try:
                        from ollama import Client

                        client = Client(host=base_url)
                    except Exception as e:
                        print(f"Ollama: Client optional ({base_url}): {e}")

                    residual = _ps_names(base_url)
                    print(f"Ollama: {base_url} initial loaded={residual if residual else '(none)'}")
                    for round_i in range(1, max_rounds + 1):
                        residual = _ps_names(base_url)
                        if not residual and client is not None and hasattr(client, "ps"):
                            try:
                                residual = _model_names_from_ps(client.ps())
                            except Exception:
                                pass
                        if not residual:
                            print(f"Ollama: {base_url} EMPTY after round {round_i - 1} (verified /api/ps)")
                            return attempts, []
                        print(f"Ollama: {base_url} round {round_i}/{max_rounds} still loaded={residual}")
                        for name in list(residual):
                            attempts += 1
                            _unload_one_http(base_url, name)
                            if client is not None:
                                _unload_one_client(client, name)
                            _ollama_stop_cli(name)
                        time.sleep(0.35)
                    residual = _ps_names(base_url)
                    if residual:
                        print(f"Ollama: WARNING residual still loaded on {base_url}: {residual}")
                    return attempts, residual

                total_unloaded = 0
                residual_all = []
                for base in _ollama_urls():
                    print(f"Ollama: Purging server at {base}...")
                    n, residual = _purge_server_until_empty(base)
                    total_unloaded += n
                    for r in residual:
                        if r not in residual_all:
                            residual_all.append(r)

                # --- Comfy-side comfyui-ollama state: leave nothing ---
                sessions_cleared = 0
                context_cleared = 0
                files_wiped = 0
                instances_cleared = 0

                for mod_name, mod in list(sys.modules.items()):
                    if mod is None or not _is_comfyui_ollama_module(mod_name):
                        continue
                    try:
                        bag = getattr(mod, "CHAT_SESSIONS", None)
                        if isinstance(bag, dict):
                            for _sid, sess in list(bag.items()):
                                try:
                                    msgs = getattr(sess, "messages", None)
                                    if isinstance(msgs, list):
                                        msgs.clear()
                                    if hasattr(sess, "model"):
                                        setattr(sess, "model", "")
                                except Exception:
                                    pass
                            sessions_cleared += len(bag)
                            bag.clear()
                            print(f"Ollama: Cleared CHAT_SESSIONS via {mod_name} entries={sessions_cleared}")
                    except Exception as e:
                        print(f"Ollama: CHAT_SESSIONS clear failed ({mod_name}): {e}")

                    for attr in (
                        "OllamaGenerateAdvance",
                        "OllamaGenerate",
                        "OllamaVision",
                        "OllamaGenerateV2",
                        "OllamaChat",
                        "OllamaSaveContext",
                        "OllamaLoadContext",
                    ):
                        try:
                            cls = getattr(mod, attr, None)
                            if cls is None:
                                continue
                            if hasattr(cls, "saved_context"):
                                setattr(cls, "saved_context", None)
                                context_cleared += 1
                        except Exception as e:
                            print(f"Ollama: class {attr} clear failed ({mod_name}): {e}")

                    # Wipe on-disk saved_context artifacts under the custom node (keep .keep only)
                    try:
                        mod_file = getattr(mod, "__file__", None)
                        if mod_file:
                            base_dir = os.path.dirname(os.path.realpath(mod_file))
                            ctx_dir = os.path.join(base_dir, "saved_context")
                            if os.path.isdir(ctx_dir):
                                for fn in os.listdir(ctx_dir):
                                    if fn == ".keep":
                                        continue
                                    path = os.path.join(ctx_dir, fn)
                                    try:
                                        if os.path.isfile(path) or os.path.islink(path):
                                            os.remove(path)
                                            files_wiped += 1
                                        elif os.path.isdir(path):
                                            shutil.rmtree(path)
                                            files_wiped += 1
                                    except Exception as e:
                                        print(f"Ollama: wipe file failed {path}: {e}")
                                print(f"Ollama: wiped saved_context dir files via {mod_name} count={files_wiped}")
                    except Exception as e:
                        print(f"Ollama: saved_context dir wipe failed ({mod_name}): {e}")

                # Instance-level saved_context / message buffers on live Ollama node objects
                try:
                    for obj in gc.get_objects():
                        try:
                            if not hasattr(obj, "__class__"):
                                continue
                            cname = type(obj).__name__
                            if "Ollama" not in cname:
                                continue
                            changed = False
                            if hasattr(obj, "saved_context"):
                                setattr(obj, "saved_context", None)
                                changed = True
                            for attr in ("messages", "context", "history", "chat_history"):
                                if hasattr(obj, attr):
                                    val = getattr(obj, attr)
                                    if isinstance(val, list):
                                        val.clear()
                                        changed = True
                                    elif val is not None and attr != "messages":
                                        try:
                                            setattr(obj, attr, None)
                                            changed = True
                                        except Exception:
                                            pass
                            if changed:
                                instances_cleared += 1
                        except Exception:
                            pass
                    if instances_cleared:
                        print(f"Ollama: Cleared instance state on {instances_cleared} Ollama objects")
                except Exception as e:
                    print(f"Ollama: gc instance sweep failed: {e}")

                try:
                    gc.collect()
                except Exception:
                    pass

                # Final verify every known URL
                for base in _ollama_urls():
                    left = _ps_names(base)
                    if left:
                        print(f"Ollama: FINAL VERIFY FAIL {base} still loaded={left}")
                        for x in left:
                            if x not in residual_all:
                                residual_all.append(x)
                    else:
                        print(f"Ollama: FINAL VERIFY OK {base} loaded=(none)")

                print(
                    f"Ollama: Done — unload_attempts={total_unloaded}, "
                    f"sessions_cleared={sessions_cleared}, "
                    f"context_attrs_cleared={context_cleared}, "
                    f"files_wiped={files_wiped}, "
                    f"instances_cleared={instances_cleared}, "
                    f"residual={residual_all if residual_all else '(none)'}"
                )
            except Exception as e:
                print(f"Ollama: Error purging: {e}")
                import traceback
                print(f"Ollama: Traceback: {traceback.format_exc()}")

        return (anything,)

