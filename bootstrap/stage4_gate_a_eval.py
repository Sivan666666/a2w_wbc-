#!/usr/bin/env python3
"""Pure-CPU Stage 2 Gate A 50 Hz Objective Comparator (S2.2_main vs Polish4K vs Stage 3B vs Arm A vs Arm B).

Computes exact 50 Hz turning jitter (wy_pk, vy_pk, FzR_std, pitch_std), anti-fake-smoothing yaw rate
(simdemo60 P5 act wz >= +0.055), rear-wheel airborne % (rAir%), FL_hip alignment, wheelbase (wb >= 0.45 m),
front thigh negative angle % (th<0%), ws60 P3 parked wheel spin, non-wheel contact %, EE tracking, and est_f
across all 4 headless trajectories (simdemo60, record48, force60n, ws60).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))
from bootstrap.isaaclab_bringup_common import write_json

PHASE_WINDOWS = {
    'author_simdemo60': [('full', 0.0, 60.0), ('P5_turn_L', 25.0, 30.0), ('P8_turn_R', 45.0, 55.0)],
    'force_compliance60n_60': [('full', 0.0, 60.0), ('P6_roll30N', 45.0, 53.0)],
    'workspace_and_condpose60': [('full', 0.0, 60.0), ('P0_highZ', 0.0, 7.0), ('P3_lowZ', 23.0, 30.0), ('P6_eq60N', 44.0, 53.0)],
    'author_record48': [('full', 0.0, 48.0), ('P3_turn1', 18.0, 24.0), ('P4_turn2', 24.0, 30.0), ('P5_turn3', 30.0, 36.0)],
}


def _yaw_from_wxyz(q_wxyz):
    w, x, y, z = q_wxyz[:, 0], q_wxyz[:, 1], q_wxyz[:, 2], q_wxyz[:, 3]
    return np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _band_rms_4_8hz(sig, dt=0.02):
    x = np.asarray(sig, dtype=np.float64)
    if len(x) < 32:
        return None
    x = x - x.mean()
    freqs = np.fft.rfftfreq(len(x), d=dt)
    spec = np.fft.rfft(x)
    band = (freqs >= 4.0) & (freqs <= 8.0)
    # Parseval band RMS
    p_band = np.sum(np.abs(spec[band]) ** 2) * (2.0 / (len(x) ** 2))
    return float(np.sqrt(max(p_band, 0.0)))


def analyze_trace(run_dir: Path, traj_name: str):
    z = np.load(run_dir / 'trace.npz')
    s_json = json.loads((run_dir / 'summary.json').read_text())
    t_arr = z['time'].reshape(-1)
    lv = z['base_lin_vel_b'][:, 0, :]
    av = z['base_ang_vel_b'][:, 0, :]
    hip_deg = np.degrees(z['hip_q'][:, 0, :])       # [FR, FL, RR, RL]
    th = z['thigh_q'][:, 0, :2]                     # [FR, FL]
    wc_z = z['wheel_contact_w'][:, 0, :, 2]         # [FR, FL, RR, RL]
    wp = z['wheel_pos_w'][:, 0, :, :]               # (T, 4, 3) [FR, FL, RR, RL]
    wdq = z['wheel_dq'][:, 0, :]                    # (T, 4)
    rq = z['root_quat'][:, 0, :]                    # wxyz
    yaw = _yaw_from_wxyz(rq)
    cy, sy = np.cos(yaw), np.sin(yaw)
    # Project wheel XY into robot horizontal yaw frame to compute exact wheelbase wb = mean(front_x) - mean(rear_x)
    rp_xy = z['root_pos'][:, 0, :2]
    dx = wp[:, :, 0] - rp_xy[:, None, 0]
    dy = wp[:, :, 1] - rp_xy[:, None, 1]
    wx_yaw = cy[:, None] * dx + sy[:, None] * dy
    wb = 0.5 * (wx_yaw[:, 0] + wx_yaw[:, 1]) - 0.5 * (wx_yaw[:, 2] + wx_yaw[:, 3])

    ee_tgt = z['ee_target_hybrid_cm'][:, 0]
    ee_hyb = z['ee_hybrid_cm'][:, 0]
    f_est = z['est_f_ee_local'][:, 0, :]
    f_gt = z['applied_f_ext_local'][:, 0, :]
    v_est = z['est_v_base'][:, 0, :]
    nwc = (z['non_wheel_contact_count'][:, 0] > 0.5)
    h_arr = z['base_rel_height'][:, 0]
    p_arr = z['roll_pitch_deg'][:, 0, 1]

    out = {'run_dir': str(run_dir), 'fails': int(s_json['full_run']['fails_full_ep']), 'phases': {}}
    for pname, t0, t1 in PHASE_WINDOWS[traj_name]:
        m = (t_arr > t0 + 1e-6) & (t_arr <= t1 + 1e-6)
        # Steady interior slice (skip 1st 1.0s transition for turning phases)
        m_st = (t_arr > t0 + 1.0) & (t_arr <= t1 - 0.2) if pname != 'full' else m
        if not np.any(m_st):
            m_st = m
        df = f_est[m] - f_gt[m]
        dv = v_est[m] - lv[m]
        r_air = float(((wc_z[m, 2] < 1.0) | (wc_z[m, 3] < 1.0)).mean())
        fz_rear_sum = wc_z[m_st, 2] + wc_z[m_st, 3]
        out['phases'][pname] = {
            'vy_pk': round(float(np.max(np.abs(lv[m_st, 1]))), 4),
            'wy_pk': round(float(np.max(np.abs(av[m_st, 1]))), 4),
            'wy_4_8hz_rms': round(_band_rms_4_8hz(av[m_st, 1]), 4) if _band_rms_4_8hz(av[m_st, 1]) is not None else None,
            'vy_4_8hz_rms': round(_band_rms_4_8hz(lv[m_st, 1]), 4) if _band_rms_4_8hz(lv[m_st, 1]) is not None else None,
            'FzR_std_N': round(float(np.std(fz_rear_sum)), 2),
            'pitch_std_deg': round(float(np.std(p_arr[m_st])), 3),
            'wz_avg': round(float(np.mean(av[m_st, 2])), 4),
            'wz_avg_phase': round(float(np.mean(av[m, 2])), 4),
            'FL_hip_deg': round(float(np.mean(hip_deg[m, 1])), 2),
            'wb_m': round(float(np.mean(wb[m])), 4),
            'wb_min_m': round(float(np.min(wb[m])), 4),
            'wdq_rms': round(float(np.sqrt(np.mean(wdq[m_st] ** 2))), 3),
            'th_lt_0_pct': round(float((th[m] < 0.0).mean() * 100.0), 2),
            'rAir_pct': round(r_air * 100.0, 2),
            'nwc_pct': round(float(nwc[m].mean() * 100.0), 3),
            'height_m': round(float(h_arr[m].mean()), 4),
            'pitch_deg': round(float(p_arr[m].mean()), 2),
            'ee_hyb_cm': round(float(ee_hyb[m].mean()), 3),
            'ee_tgt_cm': round(float(ee_tgt[m].mean()), 3),
            'est_f_rmse_N': round(float(np.sqrt(np.mean(np.sum(df * df, axis=-1)))), 3),
            'est_v_rmse_m_s': round(float(np.sqrt(np.mean(np.sum(dv * dv, axis=-1)))), 4),
        }
    z.close()
    return out


def main():
    manifest = json.loads(Path(os.environ['UNIFP_GATE_A_MANIFEST']).resolve(strict=True).read_text())
    out_path = Path(manifest['out_json']).resolve()
    out = {'models': {}}
    for mname, trajs in manifest['models'].items():
        out['models'][mname] = {}
        for tname, rdir in trajs.items():
            if rdir and Path(rdir).is_dir() and (Path(rdir) / 'trace.npz').is_file():
                out['models'][mname][tname] = analyze_trace(Path(rdir), tname)
    write_json(out_path, out)
    print('GATE_A_ANALYSIS_DONE out=%s' % out_path, flush=True)
    for tname in ('author_simdemo60', 'author_record48', 'force_compliance60n_60', 'workspace_and_condpose60'):
        print('=== %s ===' % tname)
        for mname in out['models']:
            if tname not in out['models'][mname]:
                continue
            d = out['models'][mname][tname]
            for ph, v in d['phases'].items():
                print(
                    '  %-10s %-10s | fails=%d wyPk=%.4f vyPk=%.4f FzRstd=%5.1f pStd=%.2f wz=%+.4f rAir=%4.2f%% FL=%+5.2f wb=%.3f th<0=%4.2f%% wdq=%.2f eeT=%.2f estF=%.2f'
                    % (
                        mname, ph, d['fails'], v['wy_pk'], v['vy_pk'], v['FzR_std_N'], v['pitch_std_deg'],
                        v['wz_avg'], v['rAir_pct'], v['FL_hip_deg'], v['wb_m'], v['th_lt_0_pct'],
                        v['wdq_rms'], v['ee_tgt_cm'], v['est_f_rmse_N'],
                    )
                )


if __name__ == '__main__':
    main()
