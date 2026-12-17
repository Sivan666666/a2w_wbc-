"""Physical-unit fixed-policy metrics; pure NumPy, usable for independent replay."""
import numpy as np
EPS_N=1e-6

def vector_stats(error, mask):
    x=np.asarray(error,dtype=np.float64)[mask]
    if not len(x):return {'n':0,'mean_l2':None,'vector_rmse':None,'axis_rmse':None,'axis_bias':None}
    squared=np.sum(x*x,axis=-1)
    return {'n':len(x),'mean_l2':float(np.sqrt(squared).mean()),
            'vector_rmse':float(np.sqrt(squared.mean())),
            'axis_rmse':np.sqrt((x*x).mean(axis=0)).tolist(),'axis_bias':x.mean(axis=0).tolist()}

def summarize(data, warmup_steps=250):
    steps=np.asarray(data['step']).reshape(-1)
    nenv=data['done'].shape[1]
    main=np.broadcast_to((steps>=warmup_steps)[:,None],(len(steps),nenv))
    force_pre=np.linalg.norm(data['force_label_yaw_N'],axis=-1)>EPS_N
    force_post=np.linalg.norm(data['force_applied_world_N'],axis=-1)>EPS_N
    cmd_post=np.linalg.norm(data['force_cmd_yaw_N'],axis=-1)>EPS_N
    errors={
        'base_xy_m_s':(data['base_lin_vel_body_m_s'][...,:2]-data['command_used'][...,:2],force_post),
        'base_yaw_rad_s':(data['base_ang_vel_body_rad_s'][...,2:3]-data['command_used'][...,2:3],force_post),
        'ee_raw_m':(data['ee_position_world_m']-data['ee_raw_target_world_m'],force_post),
        'ee_offset_m':(data['ee_position_world_m']-data['ee_offset_target_world_m'],force_post),
        'gripper_force_est_N':(data['force_pred_yaw_N']-data['force_label_yaw_N'],force_pre),
        'base_force_est_N':(data['base_force_pred_yaw_N']-data['base_force_label_yaw_N'],
                             np.linalg.norm(data['base_force_label_yaw_N'],axis=-1)>EPS_N)}
    metrics={}
    for name,(err,nonzero) in errors.items():
        metrics[name]={bucket:vector_stats(err,main & select) for bucket,select in
            [('all',np.ones_like(main)),('zero_external',~nonzero),('nonzero_external',nonzero)]}
    names=['contact','roll','pitch','timeout']
    flags=data['termination_flags'].astype(bool)
    done=data['done'].astype(bool)
    combinations={}
    for row in flags[main & done]:
        label='+'.join(name for name,value in zip(names,row) if value) or 'unclassified'
        combinations[label]=combinations.get(label,0)+1
    counts={name:int((flags[...,i] & main).sum()) for i,name in enumerate(names)}
    counts['resets_main']=int((done & main).sum());counts['resets_warmup']=int((done & ~main).sum())
    counts['reason_combinations_main']=combinations
    counts['per_env_resets_main']=(done & main).sum(axis=0).tolist()
    f=data['force_applied_world_N'][main];cmd=data['force_cmd_yaw_N'][main]
    exposure={'samples_main':int(main.sum()),'external_zero':int((main & ~force_post).sum()),
              'external_nonzero':int((main & force_post).sum()),
              'command_nonzero':int((main & cmd_post).sum()),
              'both_zero':int((main & ~force_post & ~cmd_post).sum()),
              'external_vector_rms_N':float(np.sqrt((f*f).sum(axis=-1).mean())) if len(f) else None,
              'command_vector_rms_N':float(np.sqrt((cmd*cmd).sum(axis=-1).mean())) if len(cmd) else None}
    return {'metrics':metrics,'resets':counts,'exposure':exposure}

def load_chunks(folder):
    paths=sorted(folder.glob('chunk-*.npz'))
    blocks=[np.load(p,allow_pickle=False) for p in paths]
    if not blocks:return {}
    data={key:np.concatenate([b[key] for b in blocks],axis=0) for key in blocks[0].files}
    for b in blocks:b.close()
    return data

def offset_target(raw, external_world, command_yaw, yaw_quat, kp):
    """NumPy equivalent of source reward, xyzw quaternions and N/(N/m)=m."""
    q=np.asarray(yaw_quat);v=np.asarray(command_yaw)
    rotated=v+2*(q[...,3:4]*np.cross(q[...,:3],v)+np.cross(q[...,:3],np.cross(q[...,:3],v)))
    return raw+(external_world+rotated)/kp


def validate_raw(data):
    """Independent frame/scale and reward-target checks from saved physical quantities."""
    q=data['observation_base_quat_xyzw'].astype(np.float64)
    x,y,z,w=[q[...,i] for i in range(4)]
    yaw=np.arctan2(2*(w*z+x*y),1-2*(y*y+z*z))
    co=np.cos(yaw);si=np.sin(yaw)
    errors=[]
    for world,label in [('force_world_at_observation_N','force_label_yaw_N'),
                        ('base_force_world_at_observation_N','base_force_label_yaw_N')]:
        f=data[world].astype(np.float64)
        rotated=np.stack([co*f[...,0]+si*f[...,1],-si*f[...,0]+co*f[...,1],f[...,2]],axis=-1)
        delta=float(np.max(np.abs(rotated-data[label])))
        assert delta<1e-3,(world,delta)
        errors.append(delta)
    expected=offset_target(data['ee_raw_target_world_m'],data['force_applied_world_N'],
        data['force_cmd_yaw_N'],data['base_yaw_quat_xyzw'],data['gripper_stiffness_N_per_m'])
    delta=float(np.max(np.abs(expected-data['ee_offset_target_world_m'])))
    assert delta<1e-4,delta
    assert np.array_equal(data['done'].astype(bool),data['termination_flags'].any(axis=-1))
    assert np.array_equal(data['done'].astype(bool),data['actual_reset'])
    return {'force_frame_scale_max_abs_error_N':max(errors),'offset_target_max_abs_error_m':delta,
            'terminal_reset_masks_exact':True,'atol_force_N':1e-3,'atol_offset_m':1e-4}
