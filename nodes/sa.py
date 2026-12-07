"""
SageAttention patch node for DistorchMemoryManager
"""
import torch
import logging
from comfy.ldm.modules import attention as comfy_attention
from comfy.ldm.modules.attention import wrap_attn
from comfy.patcher_extension import CallbacksMP
from comfy.cli_args import args

try:
    from . import device_backend as _db
except ImportError:
    import device_backend as _db

# Import model_management safely (may fail during module import)
try:
    import comfy.model_management as mm
except Exception:
    mm = None

# SageAttention modes
sageattn_modes = ["disabled", "sageattn2_auto", "Flash_Attention_2", "comfy kitchen attention", "sageattn_qk_int8_pv_fp16_cuda (for only sm80)", "sageattn_qk_int8_pv_fp16_triton", "sageattn_qk_int8_pv_fp8_cuda", "sageattn_qk_int8_pv_fp8_cuda++", "sageattn3", "sageattn3_per_block_mean"]
_logged_sage_fallback_messages = set()


def _gqa_expand_kv(k, v, query_heads, head_dim):
    """Expand k/v heads to match query heads for GQA (ComfyUI 0.38.x models pass
    enable_gqa=True; SageAttention kernels require equal head counts).
    Layout-agnostic: pass dim=-2 for NHD [b, s, h, d], dim=-3 for HND [b, h, s, d]."""
    n_rep = query_heads // k.shape[head_dim]
    if n_rep > 1:
        k = k.repeat_interleave(n_rep, dim=head_dim)
        v = v.repeat_interleave(n_rep, dim=head_dim)
    return k, v


def _current_cuda_arch():
    """Return the SM name of the active CUDA device (e.g. "sm120")."""
    if _db.is_amd():
        # ROCm has no SM numbering. torch itself reads gcnArchName under
        # "if torch.version.hip" (torch/cuda/__init__.py), so report that
        # instead of a fabricated smXY.
        try:
            return str(torch.cuda.get_device_properties().gcnArchName)
        except Exception:
            return "rocm"
    if not torch.cuda.is_available():
        return ""
    major, minor = torch.cuda.get_device_capability()
    return f"sm{major}{minor}"


def _cuda_version_at_least(major, minor):
    """Compare the CUDA runtime version reported by torch."""
    version = torch.version.cuda or "0.0"
    try:
        parts = tuple(int(x) for x in version.split(".")[:2])
    except Exception:
        return False
    return parts >= (major, minor)


# Flash-Attention version detection (independent from model_management)
def get_flash_attention_info():
    """
    Get Flash-Attention version and type information.
    Returns: (is_available, version, type)
    """
    flash_is_available = False
    flash_attn_version = None
    flash_attn_type = None
    
    # Check if Flash-Attention is available regardless of args.use_flash_attention
    try:
        import flash_attn
        flash_is_available = True
        try:
            flash_attn_version = flash_attn.__version__
            try:
                version_parts = flash_attn_version.split('.')
                major_version = int(version_parts[0])
                if major_version >= 3:
                    flash_attn_type = "FA-3"
                else:
                    flash_attn_type = "FA-2"
            except Exception:
                flash_attn_type = None
        except AttributeError:
            try:
                import importlib.metadata
                flash_attn_version = importlib.metadata.version("flash-attn")
                try:
                    version_parts = flash_attn_version.split('.')
                    major_version = int(version_parts[0])
                    if major_version >= 3:
                        flash_attn_type = "FA-3"
                    else:
                        flash_attn_type = "FA-2"
                except Exception:
                    flash_attn_type = None
            except Exception:
                flash_attn_version = "unknown"
                flash_attn_type = None
    except ImportError:
        flash_is_available = False
    except Exception:
        flash_is_available = False
    
    return flash_is_available, flash_attn_version, flash_attn_type


# SageAttention version detection (independent from model_management)
def get_sage_attention_info():
    """
    Get SageAttention version information.
    Returns: (version, cuda_version, torch_version)
    """
    sage_version = None
    cuda_version = "unknown"
    torch_version = "unknown"
    
    try:
        import sageattention
        try:
            sage_version = sageattention.__version__
        except AttributeError:
            try:
                import importlib.metadata
                sage_version = importlib.metadata.version("sageattention")
            except Exception:
                sage_version = None
        
        try:
            cuda_version = torch.version.cuda or "unknown"
            # torch.__version__ carries the local build suffix ("2.15.0+cu134");
            # only the release part belongs in the log line.
            torch_version = torch.__version__.split("+")[0] or "unknown"
        except:
            pass
    except:
        pass
    
    return sage_version, cuda_version, torch_version


# Comfy Kitchen version detection
def get_comfy_kitchen_info():
    """
    Get Comfy Kitchen version information.
    Returns: (version, cuda_version, torch_version)
    """
    kitchen_version = None
    cuda_version = "unknown"
    torch_version = "unknown"

    try:
        import comfy_kitchen
        try:
            kitchen_version = comfy_kitchen.__version__
        except AttributeError:
            try:
                import importlib.metadata
                kitchen_version = importlib.metadata.version("comfy_kitchen")
            except Exception:
                kitchen_version = None

        try:
            cuda_version = torch.version.cuda or "unknown"
            # torch.__version__ carries the local build suffix ("2.15.0+cu134");
            # only the release part belongs in the log line.
            torch_version = torch.__version__.split("+")[0] or "unknown"
        except Exception:
            pass
    except Exception:
        pass

    return kitchen_version, cuda_version, torch_version


# SageAttention3 version detection (independent from model_management)
def get_sage_attention3_info():
    """
    Get SageAttention3 version information.
    Returns: (version, is_available, supports_blackwell)
    """
    sage3_version = None
    is_available = False
    supports_blackwell = False
    
    try:
        from sageattn3.blackwell import __version__ as blackwell_version
        sage3_version = blackwell_version
        is_available = True
        supports_blackwell = True
    except ImportError:
        try:
            import sageattn3
            sage3_version = "unknown"
            is_available = True
        except ImportError:
            pass
    
    return sage3_version, is_available, supports_blackwell


# Check if Flash-Attention is enabled (independent from model_management)
def is_flash_attention_enabled():
    """
    Check if Flash-Attention is currently enabled.
    Returns: bool
    """
    # First check if Flash-Attention is actually being used
    try:
        current_attn = comfy_attention.optimized_attention
        attn_name = current_attn.__name__
        if attn_name == "attention_flash":
            return True
    except:
        pass
    
    # Check if Flash-Attention is available and args.use_flash_attention is set
    flash_is_available, _, _ = get_flash_attention_info()
    if flash_is_available and args.use_flash_attention:
        return True
    
    return False


def get_flash_func_dm():
    """
    Build the Flash-Attention override used by the 'Flash_Attention_2' mode.

    Returns: (override_function, None) on success, or (None, reason) when
    Flash-Attention cannot be used, with the actual reason for the failure.
    """
    flash_is_available, flash_attn_version, flash_attn_type = get_flash_attention_info()

    if not flash_is_available:
        return None, "the flash-attn package could not be imported"
    if not hasattr(comfy_attention, "attention_flash"):
        return None, "comfy.ldm.modules.attention does not provide attention_flash"

    logging.info("Restoring initial comfy attention")
    if flash_attn_version and flash_attn_version != "unknown":
        if flash_attn_type:
            logging.info(f"[ComfyUI] Using {flash_attn_type} (Flash-Attention {flash_attn_version}) direct")
        else:
            logging.info(f"[ComfyUI] Using Flash-Attention {flash_attn_version} direct")
    else:
        logging.info("[ComfyUI] Using Flash-Attention direct")

    def attention_override_flash(func, *args, **kwargs):
        return comfy_attention.attention_flash(*args, **kwargs)

    return attention_override_flash, None


def get_comfy_kitchen_func_dm():
    """
    Resolve the 'comfy kitchen attention' backend exactly like ComfyUI's own
    Model Attention Backend node: ask the attention registry for
    'comfy_kitchen_int8' with no default, and fall back to PyTorch attention
    with the same warning when the backend is not registered.
    """
    attention_function = comfy_attention.get_attention_function("comfy_kitchen_int8", None)
    if attention_function is None:
        logging.warning(
            "Attention backend '%s' is unavailable; using PyTorch attention.",
            "comfy kitchen attention",
        )
        return comfy_attention.get_attention_function("pytorch")

    # Same log shape the SageAttention modes print.
    kitchen_version, cuda_version, torch_version = get_comfy_kitchen_info()
    if kitchen_version and kitchen_version != "unknown":
        if "+" in kitchen_version or cuda_version == "unknown" or torch_version == "unknown":
            logging.info(f"Patching comfy attention to use Comfy Kitchen {kitchen_version}")
        else:
            logging.info(f"Patching comfy attention to use Comfy Kitchen {kitchen_version}+cu{cuda_version}torch{torch_version}")
    else:
        logging.info("Patching comfy attention to use Comfy Kitchen")
    return attention_function


def make_comfy_kitchen_override_dm(attention_function):
    """
    Wrap the resolved backend the same way ModelPatcher.set_model_optimized_attention
    does, including carrying over container_function so the prequantized
    attention path is kept.
    """
    def optimized_attention_override(_, *args, **kwargs):
        return attention_function(*args, **kwargs)

    container_function = getattr(attention_function, "container_function", None)
    if container_function is not None:
        optimized_attention_override.container_function = container_function
    return optimized_attention_override


def _sage_package_probe():
    """Return (available, reason) for the sageattention package.

    The selector menu is static, so the only way to know whether a mode can
    run on this machine is to try the import at run time. Reporting the real
    exception keeps the CUDA-without-the-package case on the same path the
    Flash_Attention_2 branch already uses ("reason + restore"), instead of an ImportError
    raised out of the ON_PRE_RUN callback.
    """
    try:
        import sageattention  # noqa: F401
    except Exception as e:
        return False, "%s: %s" % (type(e).__name__, e)
    return True, ""


def get_sage_func_dm(sage_attention, allow_compile=False):
    # SA3 uses separate logging, so only log SA2 info for non-SA3 modes
    if "sageattn3" not in sage_attention:
        # Detect SageAttention version using our own function
        sage_version, cuda_version, torch_version = get_sage_attention_info()
        
        if sage_version and sage_version != "unknown":
            # A local version tag such as "+cu134torch2.15.0" is already part of
            # sageattention.__version__, so appending it again would duplicate it.
            if "+" in sage_version or cuda_version == "unknown" or torch_version == "unknown":
                logging.info(f"Patching comfy attention to use SageAttention {sage_version}")
            else:
                logging.info(f"Patching comfy attention to use SageAttention {sage_version}+cu{cuda_version}torch{torch_version}")
        else:
            logging.info("Patching comfy attention to use sageattn")
    
    from sageattention import sageattn
    # ComfyUI 0.38.x native attention_sage contract: sm_scale forwarded from the
    # model kwargs (None = kernel-internal default) and smooth_k disabled
    # (k-smoothing is hostile to quantized / DistTorch weights).
    if sage_attention == "sageattn2_auto":
        def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
            return sageattn(q, k, v, is_causal=is_causal, attn_mask=attn_mask, tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
    elif sage_attention.startswith("sageattn_qk_int8_pv_fp16_cuda"):
        # The fp16-accumulate kernel is built for sm80 only, so Blackwell
        # (sm100/sm120/sm121) has to take the fp8 kernel with per-warp
        # quantization, exactly as sageattention's own dispatcher does.
        _arch = _current_cuda_arch()
        if _arch in {"sm100", "sm120", "sm121"}:
            from sageattention import sageattn_qk_int8_pv_fp8_cuda
            _pv = "fp32+fp16" if _cuda_version_at_least(12, 8) else "fp32"
            logging.info(f"SageAttention: {_arch} has no fp16-accumulate kernel; using the fp8 kernel (qk_quant_gran=per_warp, pv_accum_dtype={_pv})")
            def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
                return sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=is_causal, attn_mask=attn_mask, qk_quant_gran="per_warp", pv_accum_dtype=_pv, tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
        else:
            from sageattention import sageattn_qk_int8_pv_fp16_cuda
            def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
                return sageattn_qk_int8_pv_fp16_cuda(q, k, v, is_causal=is_causal, attn_mask=attn_mask, pv_accum_dtype="fp32", tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
    elif sage_attention == "sageattn_qk_int8_pv_fp16_triton":
        from sageattention import sageattn_qk_int8_pv_fp16_triton
        def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
            return sageattn_qk_int8_pv_fp16_triton(q, k, v, is_causal=is_causal, attn_mask=attn_mask, tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
    elif sage_attention == "sageattn_qk_int8_pv_fp8_cuda":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
        def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
            return sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=is_causal, attn_mask=attn_mask, pv_accum_dtype="fp32+fp32", tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
    elif sage_attention == "sageattn_qk_int8_pv_fp8_cuda++":
        from sageattention import sageattn_qk_int8_pv_fp8_cuda
        def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False):
            return sageattn_qk_int8_pv_fp8_cuda(q, k, v, is_causal=is_causal, attn_mask=attn_mask, pv_accum_dtype="fp32+fp16", tensor_layout=tensor_layout, sm_scale=sm_scale, smooth_k=smooth_k)
    elif "sageattn3" in sage_attention:
        # SA3-specific version detection and logging
        sage3_version, sa3_available, supports_blackwell = get_sage_attention3_info()
        if sage3_version and sage3_version != "unknown":
            logging.info(f"Patching comfy attention to use SageAttention3 {sage3_version} (Blackwell FP4)")
        else:
            logging.info("Patching comfy attention to use SageAttention3 (Blackwell FP4)")
        
        from sageattn3 import sageattn3_blackwell
        from torch.nn.functional import scaled_dot_product_attention as sdpa
        
        def sage_func(q, k, v, is_causal=False, attn_mask=None, tensor_layout="NHD", sm_scale=None, smooth_k=False, **kwargs):
            # Convert NHD -> HND layout (SA3 expects HND: [batch, heads, seq_len, dim]).
            # The kernel requires contiguous HND tensors (mirrors native attention3_sage).
            if tensor_layout == "NHD":
                q_s, k_s, v_s = [x.transpose(1, 2).contiguous() for x in (q, k, v)]
            else:
                q_s, k_s, v_s = [x.contiguous() for x in (q, k, v)]
            
            # SA3 constraints check - fallback to SDPA if needed (mirrors native
            # attention3_sage gates in ComfyUI 0.38.x)
            # 1. SA3 does not support attention mask
            # 2. SA3 does not support headdim >= 256
            # 3. SA3 native gate: seq_len <= 1024 falls back to SDPA
            use_fallback = False
            if attn_mask is not None:
                use_fallback = True
            if q_s.size(-1) >= 256:
                use_fallback = True
            if q_s.size(-2) <= 1024:
                use_fallback = True
            
            if use_fallback:
                out = sdpa(q_s, k_s, v_s, attn_mask=attn_mask, is_causal=is_causal)
            else:
                out = sageattn3_blackwell(
                    q_s, k_s, v_s,
                    is_causal=is_causal,
                    per_block_mean=(sage_attention == "sageattn3_per_block_mean")
                )
            
            return out.transpose(1, 2) if tensor_layout == "NHD" else out

    tail = _build_sage_attention_tail(sage_func, allow_compile)
    return tail


# --- SageAttention attention wrapper (unchanged, dedicated path) ---
def _build_sage_attention_tail(sage_func, allow_compile):
    if not allow_compile:
        sage_func = torch.compiler.disable()(sage_func)
    
    @wrap_attn
    def attention_sage(q, k, v, heads, mask=None, attn_precision=None, skip_reshape=False, skip_output_reshape=False, **kwargs):
        in_dtype = v.dtype
        if q.dtype == torch.float32 or k.dtype == torch.float32 or v.dtype == torch.float32:
            q, k, v = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
        enable_gqa = kwargs.get("enable_gqa", False)
        if skip_reshape:
            b, _, _, dim_head = q.shape
            tensor_layout="HND"
            if enable_gqa:
                # ComfyUI 0.38.x GQA: k/v have fewer heads than q; expand to match
                k, v = _gqa_expand_kv(k, v, q.shape[-3], -3)
        else:
            b, _, dim_head = q.shape
            dim_head //= heads
            if enable_gqa:
                key_heads = k.shape[-1] // dim_head
                value_heads = v.shape[-1] // dim_head
                q = q.view(b, -1, heads, dim_head)
                k = k.view(b, -1, key_heads, dim_head)
                v = v.view(b, -1, value_heads, dim_head)
                k, v = _gqa_expand_kv(k, v, heads, -2)
            else:
                q, k, v = map(
                    lambda t: t.view(b, -1, heads, dim_head),
                    (q, k, v),
                )
            tensor_layout="NHD"

        if mask is not None:
            # add a batch dimension if there isn't already one
            if mask.ndim == 2:
                mask = mask.unsqueeze(0)
            # add a heads dimension if there isn't already one
            if mask.ndim == 3:
                mask = mask.unsqueeze(1)
        use_pytorch_fallback = False
        try:
            # sm_scale / smooth_k mirror ComfyUI 0.38.x native attention_sage contract
            out = sage_func(q, k, v, attn_mask=mask, is_causal=False, tensor_layout=tensor_layout,
                            sm_scale=kwargs.get("scale", None), smooth_k=False).to(in_dtype)
        except Exception as e:
            # Keep this suppression narrowly scoped so only the known SD1.5-style
            # unsupported head_dim=160 error is silenced.
            if "Unsupported head_dim: 160" in str(e):
                msg_key = "unsupported_head_dim_160"
                if msg_key not in _logged_sage_fallback_messages:
                    logging.info("SageAttention head_dim=160 is unsupported; using pytorch attention fallback.")
                    _logged_sage_fallback_messages.add(msg_key)
            else:
                logging.error("Error running sage attention: {}, using pytorch attention instead.".format(e))
            use_pytorch_fallback = True

        if use_pytorch_fallback:
            if tensor_layout == "NHD":
                q, k, v = map(lambda t: t.transpose(1, 2), (q, k, v))
            return comfy_attention.attention_pytorch(
                q, k, v, heads,
                mask=mask,
                skip_reshape=True,
                skip_output_reshape=skip_output_reshape,
                **kwargs
            ).to(in_dtype)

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
    return attention_sage


def _restore_previous(model, prev_override, prev_global_attn, report_flash=False):
    """
    Restore the attention system to the exact state captured before this
    node patched it. Never forces Flash-Attention.
    """
    if "transformer_options" not in model.model_options:
        model.model_options["transformer_options"] = {}

    if prev_override is not None:
        model.model_options["transformer_options"]["optimized_attention_override"] = prev_override
    else:
        model.model_options["transformer_options"].pop("optimized_attention_override", None)

    # Same line the node has always printed when the override is removed.
    logging.info("Restoring initial comfy attention")

    # The Flash-Attention line is part of the log the node has always produced
    # after it restores, so it is kept for every mode except 'disabled'.
    if report_flash:
        flash_is_available, flash_attn_version, flash_attn_type = get_flash_attention_info()
        if flash_is_available:
            if flash_attn_version and flash_attn_version != "unknown":
                if flash_attn_type:
                    logging.info(f"[ComfyUI] Using {flash_attn_type} (Flash-Attention {flash_attn_version}) direct")
                else:
                    logging.info(f"[ComfyUI] Using Flash-Attention {flash_attn_version} direct")
            else:
                logging.info("[ComfyUI] Using Flash-Attention direct")


class PatchSageAttentionDM():
    @classmethod
    def INPUT_TYPES(s):
        return {"required": {
            "model": ("MODEL",),
            "accel_attention": (sageattn_modes, {"default": "disabled", "tooltip": "Global patch comfy attention to use SageAttention, Flash-Attention, or the Comfy Kitchen INT8 backend. 'disabled' restores the previously configured attention backend (the one ComfyUI selected from its startup arguments) instead of forcing Flash-Attention; 'Flash_Attention_2' selects Flash-Attention explicitly."}),
        },
        "optional": {
            "allow_compile": ("BOOLEAN", {"default": False, "tooltip": "Allow the use of torch.compile for the sage attention function, requires latest sageattn 2.2.0 or higher."}),
            }
        }

    RETURN_TYPES = ("MODEL", )
    FUNCTION = "patch"
    DESCRIPTION = "Experimental node for patching attention mode (SageAttention / Flash-Attention / Comfy Kitchen). This doesn't use the model patching system and thus can't be disabled without running the node again with 'disabled' option. On cleanup it restores the previous attention backend instead of forcing Flash-Attention."
    CATEGORY = "Memory"

    def patch(self, model, accel_attention, allow_compile=False, **kwargs):
        model_clone = model.clone()

        # Capture whatever was previously installed so we can restore it.
        prev_override = None
        if (
            "transformer_options" in model_clone.model_options
            and "optimized_attention_override" in model_clone.model_options["transformer_options"]
        ):
            prev_override = model_clone.model_options["transformer_options"][
                "optimized_attention_override"
            ]
        prev_global_attn = getattr(comfy_attention, "optimized_attention", None)
        # The override this node installs, used to tell our own override apart
        # from one another component installed after this node ran.
        installed_override = None

        @torch.compiler.disable()
        def patch_attention_enable(m):
            nonlocal installed_override, prev_override
            if accel_attention == "disabled":
                _restore_previous(m, prev_override, prev_global_attn, report_flash=False)
                return

            # The sage modes import from sageattention inside the resolver; check
            # the package here so a missing install degrades with a reason instead
            # of raising out of this callback.
            if accel_attention not in ("disabled", "comfy kitchen attention", "Flash_Attention_2"):
                _sage_ok, _sage_reason = _sage_package_probe()
                if not _sage_ok:
                    logging.error(
                        "Cannot use the '%s' mode because the sageattention package "
                        "could not be imported (%s); keeping the previously "
                        "configured attention backend."
                        % (accel_attention, _sage_reason)
                    )
                    _restore_previous(m, prev_override, prev_global_attn, report_flash=True)
                    return

            if accel_attention == "comfy kitchen attention":
                new_override = make_comfy_kitchen_override_dm(get_comfy_kitchen_func_dm())
            elif accel_attention == "Flash_Attention_2":
                new_override, unavailable_reason = get_flash_func_dm()
                if new_override is None:
                    logging.error(
                        "Cannot use the 'Flash_Attention_2' mode because %s; keeping the previously configured attention backend."
                        % unavailable_reason
                    )
                    _restore_previous(m, prev_override, prev_global_attn, report_flash=True)
                    return
            else:
                new_attention = get_sage_func_dm(accel_attention, allow_compile=allow_compile)

                def attention_override_sage(func, *args, **kwargs):
                    # Compatibility with ComfyUI v0.38.0+ preferred_attention
                    kwargs.pop("preferred_attention", None)
                    return new_attention.__wrapped__(*args, **kwargs)

                new_override = attention_override_sage

            # If another component installed an override after this node ran,
            # remember it so cleanup restores that one instead of the state
            # captured when the node was created.
            current = m.model_options.get("transformer_options", {}).get("optimized_attention_override")
            if current is not None and current is not installed_override:
                prev_override = current

            if "transformer_options" not in m.model_options:
                m.model_options["transformer_options"] = {}
            m.model_options["transformer_options"]["optimized_attention_override"] = new_override
            installed_override = new_override

        @torch.compiler.disable()
        def patch_attention_disable(m):
            # Another component may have taken over the override after this
            # node installed its own; leave that one alone instead of
            # replacing it with the captured previous state.
            current = m.model_options.get("transformer_options", {}).get("optimized_attention_override")
            if installed_override is not None and current is not installed_override:
                logging.info("[ComfyUI] Restoring initial comfy attention")
                return
            _restore_previous(m, prev_override, prev_global_attn, report_flash=(accel_attention != "disabled"))

        model_clone.add_callback(CallbacksMP.ON_PRE_RUN, patch_attention_enable)
        model_clone.add_callback(CallbacksMP.ON_CLEANUP, patch_attention_disable)

        return (model_clone,)
