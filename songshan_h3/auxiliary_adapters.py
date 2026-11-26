"""Opt-in NineToothed auxiliary math; unchanged upstream code remains available."""
from functools import cache


def _step(scheduler, velocity, timestep, sample):
    if scheduler.config.stochastic_sampling:
        raise ValueError('The NineToothed Euler adapter requires stochastic_sampling=False')
    if scheduler._step_index is None:
        scheduler._step_index = (scheduler.index_for_timestep(timestep)
                                 if scheduler._begin_index is None else scheduler._begin_index)
    index = scheduler._step_index
    from .scheduler_kernel import euler_step
    result = euler_step(velocity,timestep,sample,scheduler.sigmas[index],scheduler.sigmas[index+1])
    scheduler._step_index += 1
    return result


def loop_scheduler_step(self, components, block_state, i, t):
    video = block_state.num_condition_video_rows
    audio = block_state.num_condition_audio_rows
    block_state.latents[video:] = _step(
        components.scheduler,block_state.noise_pred[0,video:],t,block_state.latents[video:])
    block_state.audio_latents[audio:] = _step(
        components.audio_scheduler,block_state.audio_noise_pred[0,audio:],
        block_state.audio_timesteps[i],block_state.audio_latents[audio:])
    return components, block_state


@cache
def _originals():
    from infinilm.multimodal import minimax_h3
    from diffusers.modular_pipelines.minimax_h3.denoise import MiniMaxH3LoopSchedulerStep
    return (minimax_h3, MiniMaxH3LoopSchedulerStep,
            minimax_h3.minimax_h3_rotary_cache, MiniMaxH3LoopSchedulerStep.__call__)


def configure(policy):
    """Called under the inference policy lock before a complete request."""
    if policy not in ('restored','ninetoothed-aux'):
        raise ValueError(f'Unknown auxiliary math policy: {policy}')
    module,step_class,original_rotary,original_step = _originals()
    if policy == 'restored':
        module.minimax_h3_rotary_cache = original_rotary
        step_class.__call__ = original_step
    else:
        from .rotary_cache import rotary_cache
        module.minimax_h3_rotary_cache = rotary_cache
        step_class.__call__ = loop_scheduler_step
