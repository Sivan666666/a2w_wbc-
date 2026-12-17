#!/usr/bin/env python3
"""Pure-CPU Stage 2 Gate B 50 Hz Wheel-Chatter & Roll-Jitter Comparator.

Focused on simdemo60 t=26..30 s (P5 steady) + full 4-trajectory zero-regression audit
comparing S2.2_main, Stage 3B, Stage 4 Final (Arm A M4K+E1K), and Stage 4.1.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CODE))

from bootstrap.isaaclab_bringup_common import write_json
from bootstrap.stage4_gate_a_eval import analyze_trace as analyze_base_trace


def _fft_4_8_peak_and_rms(sig, dt=0.02):
    x = np.asarray(sig, dtype=np.float64)
    if len(x) < 32:
        return None, None, None
    x = x - x.mean()
    f = np.fft.rfftfreq(len(x), d=dt)
    spec = np.fft.rfft(x)
    amp = np.abs(spec) * (2.0 / len(x))
    m = (f >= 4.0) & (f <= 8.0)
    idx = int(np.argmax(amp[m]))
    pk = float(amp[m][idx])
    pk_hz = float(f[m][idx])
    rms = float(np.sqrt(max(np.sum(np.abs(spec[m]) ** 2) * (2.0 / (len(x) ** 2)), 0.0)))
    return round(pk, 5), round(pk_hz, 2), round(rms, 5)


def analyze_simdemo60_p5_chatter(run_dir: Path):
    """Deep 50 Hz spectral & wheel-chatter audit on simdemo60 t=26..30 s (P5 steady) + P5 25..30 s."""
    z = np.load(run_dir / 'trace.npz')
    t = z['time'].reshape(-1)
    m26_30 = (t > 26.0 + 1e-6) & (t <= 30.0 + 1e-6)
    m25_30 = (t > 25.0 + 1e-6) & (t <= 30.0 + 1e-6)

    av = z['base_ang_vel_b'][:, 0, :]       # [wx, wy, wz]
    lv = z['base_lin_vel_b'][:, 0, :]       # [vx, vy, vz]
    wtgt = z['wheel_target'][:, 0, :]       # [FR, FL, RR, RL]
    wtq = z['wheel_torque'][:, 0, :]        # [FR, FL, RR, RL]
    wdq = z['wheel_dq'][:, 0, :]            # [FR, FL, RR, RL]
    fz = z['wheel_contact_w'][:, 0, :, 2]   # [FR, FL, RR, RL]

    wx_pk48, wx_hz, wx_rms48 = _fft_4_8_peak_and_rms(av[m26_30, 0])
    wy_pk48, wy_hz, wy_rms48 = _fft_4_8_peak_and_rms(av[m26_30, 1])
    vy_pk48, vy_hz, vy_rms48 = _fft_4_8_peak_and_rms(lv[m26_30, 1])
    wtgt_fl_pk48, _, wtgt_fl_rms48 = _fft_4_8_peak_and_rms(wtgt[m26_30, 1])
    wtgt_rl_pk48, _, wtgt_rl_rms48 = _fft_4_8_peak_and_rms(wtgt[m26_30, 3])
    fz_rl_pk48, _, fz_rl_rms48 = _fft_4_8_peak_and_rms(fz[m26_30, 3])
    fz_rr_pk48, _, fz_rr_rms48 = _fft_4_8_peak_and_rms(fz[m26_30, 2])

    out = {
        'run_dir': str(run_dir),
        'window_26_30s': {
            'wx_4_8hz_pk': wx_pk48,
            'wx_4_8hz_hz': wx_hz,
            'wx_4_8hz_rms': wx_rms48,
            'wx_abs_max': round(float(np.max(np.abs(av[m26_30, 0]))), 4),
            'wy_4_8hz_pk': wy_pk48,
            'wy_4_8hz_hz': wy_hz,
            'wy_4_8hz_rms': wy_rms48,
            'wy_abs_max': round(float(np.max(np.abs(av[m26_30, 1]))), 4),
            'vy_4_8hz_pk': vy_pk48,
            'vy_4_8hz_hz': vy_hz,
            'vy_4_8hz_rms': vy_rms48,
            'vy_abs_max': round(float(np.max(np.abs(lv[m26_30, 1]))), 4),
            'wz_mean_26_30s': round(float(np.mean(av[m26_30, 2])), 4),
            'wz_mean_25_30s': round(float(np.mean(av[m25_30, 2])), 4),
            'vx_mean_26_30s': round(float(np.mean(lv[m26_30, 0])), 4),
            'wtgt_FL_4_8hz_rms': wtgt_fl_rms48,
            'wtgt_FL_4_8hz_pk': wtgt_fl_pk48,
            'wtgt_FL_min': round(float(np.min(wtgt[m26_30, 1])), 3),
            'wtgt_FL_max': round(float(np.max(wtgt[m26_30, 1])), 3),
            'wtgt_FL_span': round(float(np.max(wtgt[m26_30, 1]) - np.min(wtgt[m26_30, 1])), 3),
            'wtgt_RL_4_8hz_rms': wtgt_rl_rms48,
            'wtq_FL_rms': round(float(np.sqrt(np.mean(wtq[m26_30, 1] ** 2))), 3),
            'wtq_RL_rms': round(float(np.sqrt(np.mean(wtq[m26_30, 3] ** 2))), 3),
            'wtq_all_rms': round(float(np.sqrt(np.mean(wtq[m26_30] ** 2))), 3),
            'Fz_RL_4_8hz_pk': fz_rl_pk48,
            'Fz_RL_4_8hz_rms': fz_rl_rms48,
            'Fz_RL_min': round(float(np.min(fz[m26_30, 3])), 1),
            'Fz_RL_max': round(float(np.max(fz[m26_30, 3])), 1),
            'Fz_RL_std': round(float(np.std(fz[m26_30, 3])), 2),
            'Fz_RR_4_8hz_pk': fz_rr_pk48,
            'FzR_sum_std': round(float(np.std(fz[m26_30, 2] + fz[m26_30, 3])), 2),
        },
    }
    z.close()
    return out


def main():
    assert not os.environ.get('UNIFP_GPU_UUID', '').strip()
    assert os.environ.get('CUDA_VISIBLE_DEVICES', None) == ''
    manifest = json.loads(Path(os.environ['UNIFP_GATE_B_MANIFEST']).resolve(strict=True).read_text())
    out_path = Path(manifest['out_json']).resolve()

    out = {'simdemo60_p5_chatter': {}, 'models': {}}
    for mname, trajs in manifest['models'].items():
        out['models'][mname] = {}
        for tname, rdir in trajs.items():
            if rdir and Path(rdir).is_dir() and (Path(rdir) / 'trace.npz').is_file():
                out['models'][mname][tname] = analyze_base_trace(Path(rdir), tname)
                if tname == 'author_simdemo60':
                    out['simdemo60_p5_chatter'][mname] = analyze_simdemo60_p5_chatter(Path(rdir))
    write_json(out_path, out)
    print('GATE_B_ANALYSIS_DONE out=%s' % out_path, flush=True)
    print('=== SIMDEMO60 P5 (26-30s) 6.25 Hz WHEEL CHATTER & ROLL JITTER ===')
    for mname, d in out['simdemo60_p5_chatter'].items():
        w = d['window_26_30s']
        print(
            '  %-16s | wx48=%.4f wy48=%.4f vy48=%.4f | wtgtFL_48rms=%.3f [%.2f..%.2f span=%.2f] wtqFL=%.3f | FzRL_48pk=%5.1f [%.0f..%.0f std=%4.1f] | wz25_30=%+.3f wz26_30=%+.3f'
            % (
                mname, w['wx_4_8hz_pk'], w['wy_4_8hz_pk'], w['vy_4_8hz_pk'],
                w['wtgt_FL_4_8hz_rms'], w['wtgt_FL_min'], w['wtgt_FL_max'], w['wtgt_FL_span'], w['wtq_FL_rms'],
                w['Fz_RL_4_8hz_pk'], w['Fz_RL_min'], w['Fz_RL_max'], w['Fz_RL_std'],
                w['wz_mean_25_30s'], w['wz_mean_26_30s'],
            )
        )


if __name__ == '__main__':
    main()
