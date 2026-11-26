"""Keep H3 weights resident while executing complete, independent FL2VA requests."""
import argparse
from contextlib import nullcontext
import gc
import hashlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]


def request_arguments(model_path, gpus, request):
    if not Path(model_path).is_dir():
        raise ValueError(f'Model directory does not exist: {model_path}')
    allowed = {'text', 'first_frame', 'last_frame', 'num_frames', 'steps', 'seed',
               'height', 'width', 'output'}
    extra = set(request) - allowed
    if extra:
        raise ValueError(f'Unknown request fields: {sorted(extra)}')
    if not isinstance(request.get('text'), str) or not request['text'].strip():
        raise ValueError('A nonempty text prompt is required')
    values = dict(task='fl2va', model_path=str(model_path), gpus=','.join(map(str, gpus)),
                  text=request['text'], first_frame=None, last_frame=None,
                  num_frames=124, steps=50, seed=42, height=None, width=None,
                  output='video.mp4', legacy=False, legacy_text_gpus=None,
                  legacy_transformer_gpus=None, legacy_memory_fraction=0.82)
    values.update(request)
    for name in ('num_frames', 'steps', 'seed'):
        if not isinstance(values[name], int) or isinstance(values[name], bool):
            raise ValueError(f'{name} must be an integer')
    if values['num_frames'] < 1 or values['steps'] < 2:
        raise ValueError('num_frames must be positive and steps must be at least two')
    # Match the released checkpoint's upstream duration check before loading
    # weights. Keep the original request; the pipeline performs its alignment.
    aligned_frames=values['num_frames']+(5-values['num_frames'])%17
    if not 120<=aligned_frames<=360:
        raise ValueError('MiniMax-H3 requires 5–15 seconds at 24 fps after 17*n+5 frame alignment; '
                         f'got {values["num_frames"]} frames (aligned to {aligned_frames})')
    if (values['height'] is None) != (values['width'] is None):
        raise ValueError('height and width must be specified together')
    for name in ('height', 'width'):
        value = values[name]
        if value is not None and (not isinstance(value, int) or value <= 0 or value % 32):
            raise ValueError(f'{name} must be a positive multiple of 32')
    for name in ('first_frame', 'last_frame'):
        if values[name] is not None:
            path = Path(values[name]).resolve(strict=True)
            if not path.is_file():
                raise ValueError(f'{name} must be an image file')
            values[name] = str(path)
    values['output'] = str(Path(values['output']).resolve())
    return argparse.Namespace(**values)


def _load_entry():
    path = ROOT / 'sources/InfiniLM-build/examples/minimax_h3.py'
    name = '_songshan_h3_session_entry'
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class H3Session:
    def __init__(self, model_path, gpus):
        import torch
        from .attention_bridge import install
        from .diffusers_attention import install_video_attention
        install()
        install_video_attention()
        self._torch = torch
        self._lock = threading.Lock()
        self._closed = False
        self._request_count = 0
        self.model_path = Path(model_path).resolve(strict=True)
        self.gpus = tuple(gpus)
        self.entry = _load_entry()
        self.startup_timings = self.entry.TimingReport(self.gpus)
        arguments = request_arguments(self.model_path, self.gpus, {'text': 'Initialize model weights'})
        devices, _, _ = self.entry.validate_args(arguments)
        paths = self.entry.resolve_model_paths(str(self.model_path), 'fl2va')
        started = time.perf_counter()
        self.pipe, self.text_encoder, self.transformer = self.entry.load_pipeline(
            paths, 'fl2va', devices, self.startup_timings, legacy=False,
            legacy_text_devices=[], legacy_transformer_devices=[], legacy_memory_fraction=0.82)
        self.startup_seconds = time.perf_counter() - started
        from infinicore.lib import _infinicore
        from infinilm.lib import _infinilm
        import ninetoothed
        libraries=[Path(_infinicore.__file__).resolve(),Path(_infinilm.__file__).resolve(),
                   Path(os.environ['INFINI_ROOT'])/'lib/libinfinicore_cpp_api.so']
        self.runtime_identity=dict(
            native_library_sha256={str(path):hashlib.sha256(path.read_bytes()).hexdigest() for path in libraries},
            fused_modulation_supported=bool(getattr(_infinilm,'h3_fused_modulation_supported',False)),
            ninetoothed_source=str(Path(ninetoothed.__file__).resolve()),
            triton_cache_manager=os.environ.get('TRITON_CACHE_MANAGER','vendor FileCacheManager'),
            torch_version=self._torch.__version__,cxx11_abi=int(self._torch._C._GLIBCXX_USE_CXX11_ABI))
        self.runtime_identity['project_python_sha256']={str(path.relative_to(ROOT)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT/'songshan_h3').glob('*.py'))}
        self.runtime_identity['host_extension_sha256']={str(path.relative_to(ROOT)):
            hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted((ROOT/'songshan_h3').glob('_*.so'))}
        nt_root=Path(ninetoothed.__file__).resolve().parent
        self.runtime_identity['ninetoothed_runtime_sha256']={name:
            hashlib.sha256((nt_root/name).read_bytes()).hexdigest() for name in (
                'compiler/runtime.py','backends/materializers/triton.py','backends/emitters/triton.py')}

    def generate(self, request, *, validate_media=True, attention_policy='restored',
                 trace_attention=False, auxiliary_math_policy='restored',modulation_policy='restored',
                 profile_transformer_path=None,vae_math_policy='restored',normalization_policy='restored'):
        # The native callback uses process-wide dispatch. Serialize across all
        # H3Session instances so a policy cannot change under another request.
        from .attention_policy import configure, policy_lock, start_trace, finish_trace
        received=time.perf_counter()
        with policy_lock:
            locked=time.perf_counter()
            configure(attention_policy)
            from .auxiliary_adapters import configure as configure_auxiliary
            configure_auxiliary(auxiliary_math_policy)
            from .modulation_bridge import configure as configure_modulation
            configure_modulation(modulation_policy)
            from . import narrow_rms
            narrow_rms.configure(normalization_policy)
            if vae_math_policy not in ('restored','ninetoothed-video-encoder','ninetoothed-fl2va-vae',
                                       'ninetoothed-fl2va-vae-optimized','ninetoothed-fl2va-vae-optimized-vision',
                                       'ninetoothed-fl2va-vae-streaming'):
                raise ValueError(f'Unknown VAE math policy: {vae_math_policy}')
            if vae_math_policy.startswith('ninetoothed-fl2va-vae') and auxiliary_math_policy!='ninetoothed-aux':
                raise ValueError('The complete VAE candidate requires auxiliary_math_policy=ninetoothed-aux')
            modules=None
            operations=None
            if trace_attention:
                start_trace()
                from .module_trace import ModuleTrace
                modules=ModuleTrace(dict(video_vae=self.pipe.vae,audio_vae=self.pipe.audio_vae))
                from .operator_trace import OperatorTrace
                operations=OperatorTrace(record_numeric_origins=vae_math_policy.startswith('ninetoothed-fl2va-vae'))
            vae_adapter=None
            try:
                if vae_math_policy=='ninetoothed-video-encoder':
                    from .video_encoder_convolutions import VideoEncoderConvolutions
                    vae_adapter=VideoEncoderConvolutions(self.pipe.vae.encoder,self.pipe.vae.quant_conv,
                                                        full_math=True,prune_causal_zeros=True)
                elif vae_math_policy.startswith('ninetoothed-fl2va-vae'):
                    from .full_vae_math import FullVaeMath
                    streaming=vae_math_policy.endswith('-streaming')
                    vae_adapter=FullVaeMath(self.pipe,optimized_decoder='-optimized' in vae_math_policy or streaming,
                                           resize_vision=vae_math_policy.endswith('-vision') or streaming,
                                           stream_video=streaming)
                prepared=time.perf_counter()
                normalization_before=narrow_rms.counts()
                with (operations if operations is not None else nullcontext()):
                    report = self._generate(request, validate_media=validate_media,
                                            attention_policy=attention_policy,
                                            profile_transformer_path=profile_transformer_path)
            finally:
                if vae_adapter is not None:
                    vae_adapter.close()
                trace = finish_trace() if trace_attention else []
                if modules is not None:
                    modules.close()
            if trace_attention:
                report['attention_shape_trace'] = trace
                report['vae_module_trace'] = modules.report()
                report['python_operator_trace'] = operations.report()
            report['auxiliary_math_policy'] = auxiliary_math_policy
            report['modulation_policy'] = modulation_policy
            normalization_after=narrow_rms.counts()
            report['normalization_policy']=normalization_policy
            report['normalization_calls']=dict(ninetoothed=normalization_after[0]-normalization_before[0],
                wrapper_fallback=normalization_after[1]-normalization_before[1])
            report['vae_math_policy']=vae_math_policy
            if vae_adapter is not None:
                report['vae_adapter_calls']=(vae_adapter.report() if hasattr(vae_adapter,'report')
                                             else dict(vae_adapter.calls))
            report['queue_seconds'] += locked-received
            report['policy_prepare_seconds'] = prepared-locked
            report['wall_seconds'] = time.perf_counter()-received
            return report

    def _generate(self, request, *, validate_media, attention_policy,profile_transformer_path):
        received = time.perf_counter()
        with self._lock:
            if self._closed:
                raise RuntimeError('The H3 session is closed')
            started = time.perf_counter()
            started_unix = time.time()
            args = request_arguments(self.model_path, self.gpus, request)
            self.entry.validate_args(args)
            from diffusers.modular_pipelines.minimax_h3.modular_pipeline import align_num_frames
            resolved_frames=align_num_frames(args.num_frames,self.pipe.vae_frames_per_chunk,
                                            self.pipe.vae_latents_per_chunk)
            input_hashes={name:hashlib.sha256(Path(getattr(args,name)).read_bytes()).hexdigest()
                          for name in ('first_frame','last_frame') if getattr(args,name) is not None}
            timings = self.entry.TimingReport(self.gpus)
            _, kwargs, prepared = self.entry.prepare_generation_inputs(args, timings)
            if args.height is None:
                from diffusers.modular_pipelines.minimax_h3.modular_pipeline import resolve_canvas_size
                image = prepared['first_image'] or prepared['last_image']
                aspect = image.size if image is not None else (16, 9)
                height, width = resolve_canvas_size(
                    *aspect, self.pipe.canvas_multiple, self.pipe.config.canvas_short_edge,
                    self.pipe.config.canvas_max_pixels)
            else:
                height, width = args.height, args.width
            self.entry.print_generation_summary(args, prepared)
            profiler = self.entry.install_component_profilers(
                timings, text_encoder=self.text_encoder, transformer=self.transformer,
                vae=self.pipe.vae, audio_vae=self.pipe.audio_vae)
            kernel_profiler=None
            step_profiler=None
            try:
                from .step_timings import StepTimings
                from diffusers.modular_pipelines.minimax_h3 import decoders
                step_profiler=StepTimings(timings,(
                    (decoders.MiniMaxH3VideoDecodeStep,'output.video_pipeline_decode'),
                    (decoders.MiniMaxH3AudioDecodeStep,'output.audio_pipeline_decode')))
                if profile_transformer_path is not None:
                    from .kernel_profile import FirstForwardProfile
                    kernel_profiler=FirstForwardProfile(self.transformer,self.gpus,profile_transformer_path,
                                                        warmup_forwards=1)
                with self._torch.inference_mode(), timings.measure('generation.pipeline_total', synchronize=True):
                    result = self.pipe(**kwargs)
            finally:
                if kernel_profiler is not None:
                    kernel_profiler.close()
                if step_profiler is not None:
                    step_profiler.close()
                profiler.close()
            destination = Path(args.output)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with timings.measure('output.media_encode'):
                self.entry.encode_video(
                    result['videos'][0], fps=self.entry.FPS, output_path=str(destination),
                    audio=result['audio'][0], audio_sample_rate=result['sampling_rate'])
            timings.synchronize()
            generation_seconds = time.perf_counter() - started
            report = dict(output=str(destination), model_path=str(self.model_path),
                          request_start_unix_seconds=started_unix,request_end_unix_seconds=time.time(),
                          attention_policy=attention_policy,
                          request_index=self._request_count, queue_seconds=started-received,
                          generation_and_encode_seconds=generation_seconds,
                          configuration={name:getattr(args,name) for name in
                                         ('text','first_frame','last_frame','num_frames','steps','seed','height','width')},
                          prompt_sha256=hashlib.sha256(args.text.encode()).hexdigest(),
                          timings_seconds={name:sum(samples) for name,samples in timings.values.items()},
                          model_weights_resident=True, weights_reused=self._request_count > 0,
                          generated_results_reused=False)
            if kernel_profiler is not None:
                report['transformer_kernel_profile']=dict(
                    directory=str(Path(profile_transformer_path).resolve()),
                    captured=kernel_profiler.captured,performance_claim=False)
            report['requested_dimensions'] = dict(height=args.height, width=args.width)
            report['requested_num_frames']=args.num_frames
            report['input_image_sha256'] = input_hashes
            report['configuration'].update(height=height, width=width, num_frames=resolved_frames,fps=self.entry.FPS,
                                           gpus=list(self.gpus))
            if validate_media:
                from .output_validation import validate_generated_media
                configuration = dict(num_frames=resolved_frames, fps=self.entry.FPS,
                                     width=width, height=height)
                report.update(validate_generated_media(destination, configuration))
                if not report['video_specs_passed']:
                    raise ValueError(f'Generated media specifications differ: {destination}')
            report['wall_seconds'] = time.perf_counter() - received
            self._request_count += 1
            return report

    def close(self):
        with self._lock:
            if not self._closed:
                for device in self.gpus:
                    self._torch.cuda.synchronize(device)
                self.transformer.close()
                self.text_encoder.close()
                self._closed = True
                self.pipe = self.transformer = self.text_encoder = None
                gc.collect()
                self._torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()
