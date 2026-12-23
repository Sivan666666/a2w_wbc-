"""Explicit task selection, independent of Isaac Lab and the learner architecture."""

def checkpoint_task(metadata):
    if metadata.get('position_disturbance', False):
        return 'position'
    # Legacy models were mixed unless their actual saved force configuration says otherwise.
    saved = metadata.get('training_control_task')
    if saved is not None:
        if saved not in ('position', 'mixed'):
            raise ValueError('Unknown checkpoint control task')
        return saved
    options = metadata.get('force_options', {})
    return 'position' if options.get('force_probability') == 0 else 'mixed'


def resolve_task(mode, requested=None, metadata=None, position_disturbance=False):
    if requested not in (None, 'position', 'mixed'):
        raise ValueError('Unknown control task')
    if position_disturbance:
        if requested == 'mixed':
            raise ValueError('Position disturbance cannot be mixed force control')
        selected = 'position'
    elif mode in ('stage', 'evaluate') and metadata is not None and requested is None:
        selected = checkpoint_task(metadata)
    else:
        selected = requested or 'position'
    if metadata is not None and checkpoint_task(metadata) != selected:
        raise ValueError('Checkpoint task differs: old mixed checkpoints require explicit '
                         '--control-task mixed for resume; start from zero for position training')
    return selected


def load_metadata(path):
    if not path:
        return None
    import torch
    return torch.load(path, map_location='cpu', weights_only=False)['metadata']


def apply_task(cfg, selected):
    force = cfg.commands.ee_force
    # LC-B samples disturbances with this probability, independently of control mode.
    # Do not zero it: its state implementation already forces position mode.
    if getattr(force, 'position_disturbance', False):
        if selected != 'position':
            raise ValueError('Position disturbance must retain position control')
    elif selected == 'position':
        force.force_options = dict(force.force_options, force_probability=0.)
    elif selected != 'mixed':
        raise ValueError('Unknown control task')
    return cfg
