"""Reduced-resolution PRISMA reference metrics. No PyTorch or full-resolution QNR."""
import numpy as np
from scipy.ndimage import gaussian_filter, minimum_filter


def degrade(array, factor=6, sigma=1.5):
    """Assumed Gaussian low-pass then block mean, with strict valid support."""
    a=np.asarray(array,dtype=np.float64)
    c,h,w=a.shape
    if h%factor or w%factor: raise ValueError('Degradation dimensions must be divisible by factor')
    valid=np.isfinite(a).all(0); radius=int(np.ceil(3*sigma))
    filtered=gaussian_filter(np.where(valid[None],a,0),sigma=(0,sigma,sigma),radius=(0,radius,radius),mode='reflect')
    out=filtered.reshape(c,h//factor,factor,w//factor,factor).mean((2,4))
    support=minimum_filter(valid.astype(np.uint8),size=radius*2+1,mode='reflect')
    support=support.reshape(h//factor,factor,w//factor,factor).all((1,3))
    return np.where(support[None],out,np.nan)


def score_files(reference,prediction,border=0,divisor=1,bands=None):
    """Pool whole-footprint errors and angles; Q2n averages valid 32px blocks."""
    import rasterio
    from rasterio.windows import Window
    from sewar.full_ref import q2n
    from tqdm import tqdm
    with rasterio.open(reference) as ref,rasterio.open(prediction) as pred:
        if ref.shape!=pred.shape or ref.count!=pred.count or ref.crs!=pred.crs or not np.allclose(ref.transform,pred.transform):
            raise ValueError('Reconstruction/reference must share retained bands and grid')
        bands=list(range(1,ref.count+1)) if bands is None else bands
        c=len(bands); squared=np.zeros(c); sums=np.zeros(c)
        n=0; sam_sum=0.; sam_count=0; qsum=0.; qcount=0; qinvalid=0
        width,height=ref.width-2*border,ref.height-2*border
        if min(width,height)<1: raise ValueError('No pixels after border exclusion')
        for y in tqdm(range(border,ref.height-border,32),desc='Reduced-resolution metrics',unit='strip',dynamic_ncols=True):
            h=min(32,ref.height-border-y); window=Window(border,y,width,h)
            a=ref.read(bands,window=window,masked=True).astype('float64').filled(np.nan)/divisor
            p=pred.read(bands,window=window,masked=True).astype('float64').filled(np.nan)/divisor
            valid=np.isfinite(a).all(0)&np.isfinite(p).all(0)
            aa,pp=a[:,valid],p[:,valid]
            n+=int(valid.sum()); squared+=((pp-aa)**2).sum(1); sums+=aa.sum(1)
            norms=np.linalg.norm(aa,axis=0)*np.linalg.norm(pp,axis=0); good=norms>0
            angles=np.degrees(np.arccos(np.clip((aa[:,good]*pp[:,good]).sum(0)/norms[good],-1,1)))
            sam_sum+=float(angles.sum()); sam_count+=len(angles)
            if h==32:
                for x in range(0,width-31,32):
                    if not valid[:,x:x+32].all(): qinvalid+=1; continue
                    value=float(q2n(a[:,:,x:x+32].transpose(1,2,0).copy(),p[:,:,x:x+32].transpose(1,2,0).copy(),ws=32))
                    if np.isfinite(value): qsum+=value; qcount+=1
                    else: qinvalid+=1
        if not n: raise ValueError('No valid reference/prediction pixels')
        mse=squared/n; means=sums/n
        qtotal=(width//32)*(height//32)
        return {'valid_pixels':n,'candidate_pixels':width*height,'valid_spectra_for_sam':sam_count,
            'bands':{str(b):{'name':ref.descriptions[b-1],'rmse':float(np.sqrt(mse[i]))} for i,b in enumerate(bands)},
            'mean_band_rmse':float(np.sqrt(mse).mean()),'sam':sam_sum/sam_count if sam_count else None,
            'ergas':float(100/6*np.sqrt(np.mean(mse/means**2))) if np.all(np.abs(means)>1e-12 * max(np.max(np.abs(means)), np.finfo(float).tiny)) else None,
            'q2n':qsum/qcount if qcount else None,'q2n_valid_blocks':qcount,'q2n_invalid_or_undefined_blocks':qinvalid,
            'q2n_partial_edge_pixels':width*height-qtotal*32**2,
            'aggregation':'Errors/SAM/ERGAS pooled over the whole valid footprint; Q2n mean over complete valid 32x32 blocks',
            'units':{'rmse':'source units / metric_divisor','sam':'degrees','ergas':'dimensionless, ratio=6','q2n':'dimensionless'},
            'q2n_unavailable_reason':None if qcount else 'No complete valid, finite 32x32 Q2n blocks'}

