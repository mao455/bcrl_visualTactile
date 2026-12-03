"""Metric RGB-D segmentation + CAD surface registration, sensor inputs only."""
import itertools,time,xml.etree.ElementTree as ET
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from scipy import ndimage
from .sensor_expert_bridge import matrix_pose,pose_matrix


def cad_boxes(path):
    out=[]
    for v in ET.parse(path).getroot().findall('.//visual'):
        box=v.find('geometry/box');origin=v.find('origin')
        if box is None:raise ValueError('Only actual box CAD supported')
        p=np.fromstring(origin.get('xyz','0 0 0'),sep=' ') if origin is not None else np.zeros(3)
        out.append((p,np.fromstring(box.get('size'),sep=' ')/2))
    return out


def sdf(points,boxes):
    distances=[]
    for center,half in boxes:
        d=np.abs(points-center)-half
        distances.append(np.linalg.norm(np.maximum(d,0),axis=1)+np.minimum(d.max(axis=1),0))
    return np.min(distances,axis=0)


def subsample(p,n=900):
    if len(p)>n:return p[np.linspace(0,len(p)-1,n).astype(int)]
    return p


def fit_pose(points,boxes,initial,prior=False,iterations=60):
    p=subsample(points);r=initial[:3,:3];t=initial[:3,3]
    def residual(x):
        rr=Rotation.from_rotvec(x[3:]).as_matrix()@r
        delta=sdf((p-(t+x[:3]))@rr,boxes)
        if prior:delta=np.r_[delta,.03*x[:3],.0005*x[3:]]
        return delta
    fit=least_squares(residual,np.zeros(6),loss='soft_l1',f_scale=.002,max_nfev=iterations,
                      x_scale=np.array([.03,.03,.03,.3,.3,.3]),ftol=1e-6,xtol=1e-6,gtol=1e-6)
    out=np.eye(4);out[:3,:3]=Rotation.from_rotvec(fit.x[3:]).as_matrix()@r;out[:3,3]=t+fit.x[:3]
    d=np.abs(sdf((p-out[:3,3])@out[:3,:3],boxes))
    return out,float(np.mean(np.minimum(d,.02)**2)),float(np.quantile(d,.9))


class RGBDTracker:
    def __init__(self,calibration):
        self.c=calibration;self.object_boxes=cad_boxes(calibration['object_urdf']);self.hole_boxes=cad_boxes(calibration['hole_urdf'])
        self.object=None;self.hole=None;self.last_valid_tick=None

    def clouds(self,images,valid,poses):
        red=[];neutral=[];allpoints=[]
        for im,mask,k,t in zip(images,valid,self.c['intrinsics'],poses):
            rgb=im[:3].transpose(1,2,0);depth=im[3];h,w=depth.shape
            yy,xx=np.indices((h,w));k=np.asarray(k)
            xyz=np.stack(((xx-k[0,2])*depth/k[0,0],(yy-k[1,2])*depth/k[1,1],depth),-1)
            xyz=xyz@t[:3,:3].T+t[:3,3]
            good=mask[0]&np.isfinite(xyz).all(-1)&(depth>0)&(depth<3)
            good&=(np.abs(xyz[...,0])<.55)&(np.abs(xyz[...,1])<.45)&(xyz[...,2]>.45)&(xyz[...,2]<1.35)
            lo=rgb.min(-1);hi=rgb.max(-1);sat=(hi-lo)/(hi+1e-8)
            # Red material remains pink under bright renderer illumination.
            obj=(rgb[...,0]-rgb[...,1]>.08)&(rgb[...,0]-rgb[...,2]>.07)&(np.abs(rgb[...,1]-rgb[...,2])<.12)&(sat>.18)
            gray=(sat<.12)&(hi>.15)&(hi<.96)
            red.append(xyz[good&obj]);neutral.append(xyz[good&gray]);allpoints.append(xyz[good])
        return np.concatenate(red),np.concatenate(neutral),np.concatenate(allpoints)

    def initialize_object(self,points):
        if len(points)<40:raise RuntimeError('Insufficient sensor red CAD support at start')
        points=subsample(points,1800);center=np.median(points,axis=0)
        _,_,v=np.linalg.svd(points-points.mean(0),full_matrices=False)
        candidates=[]
        # No pose/reset seed prior: all 24 proper PCA axis orientations.
        for perm in itertools.permutations(range(3)):
            for signs in itertools.product((-1,1),repeat=3):
                r=v.T[:,perm]*np.array(signs)
                if np.linalg.det(r)<0:continue
                init=np.eye(4);init[:3,:3]=r;init[:3,3]=center
                candidates.append(fit_pose(points,self.object_boxes,init))
        return min(candidates,key=lambda x:x[1])

    def initialize_hole(self,neutral):
        # Support plane measured from depth; known fixture is upright, yaw=0.
        hist,edges=np.histogram(neutral[:,2],bins=np.arange(.45,.90,.001))
        z=(edges[hist.argmax()]+edges[hist.argmax()+1])/2
        surface=neutral[(neutral[:,2]>z+.012)&(neutral[:,2]<z+.067)]
        if len(surface)<20:raise RuntimeError('No raised neutral fixture geometry')
        grid=np.zeros((190,160),bool)
        ij=np.floor((surface[:,:2]+[.57,.48])/.006).astype(int)
        good=(ij[:,0]>=0)&(ij[:,0]<190)&(ij[:,1]>=0)&(ij[:,1]<160);surface=surface[good];ij=ij[good]
        grid[ij[:,0],ij[:,1]]=True
        labels,n=ndimage.label(ndimage.binary_dilation(grid,iterations=1),structure=np.ones((3,3)))
        candidates=[]
        for label in range(1,n+1):
            p=surface[labels[ij[:,0],ij[:,1]]==label]
            if len(p)<30:continue
            extent=np.ptp(p[:,:2],axis=0)
            if np.any(extent>.18) or np.any(extent<.025):continue
            p=subsample(p,1500)
            start=np.r_[(p[:,:2].min(0)+p[:,:2].max(0))/2,z]
            def residual(t):return sdf(p-t,self.hole_boxes)
            f=least_squares(residual,start,loss='soft_l1',f_scale=.002,max_nfev=70)
            d=np.abs(residual(f.x));score=float(np.mean(np.minimum(d,.02)**2))
            t=np.eye(4);t[:3,3]=f.x
            candidates.append((t,score,len(p)))
        if not candidates:raise RuntimeError('Fixture segmentation has no CAD-sized component')
        result=min(candidates,key=lambda x:x[1]);return result[0],dict(support_z=float(z),fixture_score=result[1],fixture_points=result[2])

    def update(self,images,valid,poses,geometry,tick):
        start=time.perf_counter();red,gray,allpoints=self.clouds(images,valid,poses)
        quality=dict(red_points=len(red),neutral_points=len(gray),lost=False)
        if self.hole is None:
            self.hole,quality_h=self.initialize_hole(gray);quality.update(quality_h)
        if self.object is None:
            self.object,score,p90=self.initialize_object(red);self.last_valid_tick=tick
        elif len(red)>=25:
            candidate,score,p90=fit_pose(red,self.object_boxes,self.object,prior=True,iterations=35)
            move=np.linalg.norm(candidate[:3,3]-self.object[:3,3])
            angle=Rotation.from_matrix(candidate[:3,:3]@self.object[:3,:3].T).magnitude()
            if p90<.012 and move<.04 and angle<.55:
                self.object=candidate;self.last_valid_tick=tick
            else:quality['lost']=True
        else:
            score=p90=float('nan');quality['lost']=True
        quality.update(surface_rmse_m=float(np.sqrt(score)),surface_p90_m=p90,stale_ticks=tick-self.last_valid_tick,
                       fit_s=time.perf_counter()-start)
        return matrix_pose(self.object),matrix_pose(self.hole),quality
