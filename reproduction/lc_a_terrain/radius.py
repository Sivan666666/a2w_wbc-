"""NERO training EE only. Heading, height, terrain validation and anchor are independent."""
import torch

SPEC = dict(profile='nero_xy_radial_v1', frame='link0', x_m=[0.10, 0.70], y_m=[-0.35, 0.35],
            bands=[dict(r_m=[0.35,0.65],probability=0.70),dict(r_m=[0.10,0.35],probability=0.20),
                   dict(r_m=[0.65,0.70],probability=0.10)], distribution='uniform radius, uniform feasible azimuth',
            retry='retain band during terrain rejections', training_ee_only=True)

def select_band(u):
    return (u >= .70).long() + (u >= .90).long()

def xy(band, u, v):
    near=band==1
    radius=torch.where(near,.10+.25*u,torch.where(band==0,.35+.30*u,.65+.05*u))
    angle_max=torch.minimum(torch.acos((.10/radius).clamp(max=1.)),torch.asin((.35/radius).clamp(max=1.)))
    angle=(2*v-1)*angle_max
    return radius*torch.cos(angle),radius*torch.sin(angle)
