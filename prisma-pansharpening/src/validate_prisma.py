"""Reduced-resolution PRISMA assessment only. No PyTorch or full-resolution QNR."""
import argparse
import csv
import json
import math
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window,from_bounds,bounds as window_bounds
from rasterio.vrt import WarpedVRT
from rasterio.enums import Resampling
from tqdm import tqdm
from prisma_validation_metrics import degrade,score_files


def read(ds,window,bands):
    return ds.read(bands,window=window,masked=True).astype('float32').filled(np.nan)


def common_window(hs,pan):
    if hs.crs is None or hs.crs!=pan.crs: raise ValueError('HS/PAN must already share a CRS')
    if any(abs(ds.transform.b)>1e-9 or abs(ds.transform.d)>1e-9 or ds.transform.a<=0 or ds.transform.e>=0 for ds in (hs,pan)):
        raise ValueError('Expected north-up coregistered rasters')
    if not np.allclose([hs.transform.a,hs.transform.e],[pan.transform.a*6,pan.transform.e*6],rtol=0,atol=1e-6):
        raise ValueError('Expected 6x grid ratio: PRISMA 30m and PAN 5m')
    offset=[(hs.transform.c-pan.transform.c)/pan.transform.a,(hs.transform.f-pan.transform.f)/pan.transform.e]
    if not np.allclose(offset,np.rint(offset),atol=1e-5,rtol=0): raise ValueError('Fractional-pixel shift; coregister before validation')
    left=max(hs.bounds.left,pan.bounds.left); right=min(hs.bounds.right,pan.bounds.right)
    bottom=max(hs.bounds.bottom,pan.bounds.bottom); top=min(hs.bounds.top,pan.bounds.top)
    if left>=right or bottom>=top: raise ValueError('No common extent')
    w=from_bounds(left,bottom,right,top,hs.transform)
    x,y=math.ceil(w.col_off-1e-6),math.ceil(w.row_off-1e-6)
    r,b=math.floor(w.col_off+w.width+1e-6),math.floor(w.row_off+w.height+1e-6)
    width,height=(r-x)//6*6,(b-y)//6*6
    if min(width,height)<12: raise ValueError('Common extent is too small for 6x assessment')
    return Window(x,y,width,height),{'right':r-x-width,'bottom':b-y-height}


def high_window(hs,window,pan):
    w=from_bounds(*window_bounds(window,hs.transform),transform=pan.transform)
    values=np.array([w.col_off,w.row_off,w.width,w.height])
    if not np.allclose(values,np.rint(values),atol=1e-5,rtol=0): raise ValueError('Misaligned HS/PAN windows')
    return Window(*np.rint(values).astype(int))



def largest_valid_rectangle(valid, minimum_side=2):
    """Largest all-True rectangle with both sides >= minimum_side.

    Coordinates are (x, y, width, height); histogram scan is O(rows*columns).
    Ties keep the first rectangle encountered, making selection deterministic.
    """
    heights = np.zeros(valid.shape[1], dtype=int)
    best = None
    area = 0
    for y, row in enumerate(valid):
        heights = np.where(row, heights + 1, 0)
        stack = []
        for x in range(len(heights) + 1):
            height = int(heights[x]) if x < len(heights) else 0
            start = x
            while stack and stack[-1][1] > height:
                left, h = stack.pop()
                width = x - left
                if h >= minimum_side and width >= minimum_side and h * width > area:
                    best = (left, y - h + 1, width, h)
                    area = width * h
                start = left
            if height and (not stack or stack[-1][1] < height):
                stack.append((start, height))
    return best


def valid_common_crop(hs, pan, window, border=0):
    """Find the largest jointly valid rectangle on aligned 6x6 HS cells.

    Every retained HS band and all 36x36 PAN pixels per cell must be valid.
    Masked nodata, dataset masks, NaN and infinity all exclude a cell.
    Only validation copies are cropped. No input is modified or gap-filled.
    """
    width, height = int(window.width), int(window.height)
    block_valid = np.zeros((height // 6, width // 6), dtype=bool)
    all_bands = list(range(1, hs.count + 1))
    for y in tqdm(range(0, height, 6), desc='Finding valid common crop',
                  unit='strip', dynamic_ncols=True):
        strip = Window(window.col_off, window.row_off + y, width, 6)
        a = read(hs, strip, all_bands)
        hs_valid = np.isfinite(a).all(axis=0).reshape(6, width//6, 6).all((0, 2))
        b = read(pan, high_window(hs, strip, pan), [1])[0]
        pan_valid = np.isfinite(b).reshape(36, width//6, 36).all((0, 2))
        block_valid[y//6] = hs_valid & pan_valid
    # The existing GSA needs at least two coarse pixels on each side.
    minimum_side = max(2, (2*border)//6 + 1)
    rect = largest_valid_rectangle(block_valid, minimum_side)
    info = {
        'method': 'largest all-valid rectangle on aligned 6x6 native HS cells',
        'original_window_native': [int(window.col_off), int(window.row_off), width, height],
        'candidate_blocks': int(block_valid.size),
        'valid_blocks': int(block_valid.sum()),
        'invalid_blocks': int((~block_valid).sum()),
        'validity': 'all retained HS bands and every corresponding PAN pixel; masks and finite values',
        'input_files_modified': False,
    }
    if rect is None:
        info.update(applied=False, selected_window_native=None, retained_area_fraction=0.)
        return None, info
    x, y, w, h = rect
    selected = Window(window.col_off + x*6, window.row_off + y*6, w*6, h*6)
    info.update(applied=selected != window,
        selected_window_native=[int(selected.col_off), int(selected.row_off), int(selected.width), int(selected.height)],
        retained_area_fraction=float(w*h/block_valid.size))
    return selected, info


def save_report(out, report):
    (out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    rows=[]
    for method,summary in report['reduced_resolution'].get('summary',{}).items():
        for metric in ('mean_band_rmse','sam','ergas','q2n'):
            rows.append((method,'all_target_bands',metric,summary[metric],summary['valid_pixels']))
        for band,values in summary['bands'].items():
            rows.append((method,band,'rmse',values['rmse'],summary['valid_pixels']))
    with (out/'metrics.csv').open('w',newline='') as stream:
        writer=csv.writer(stream)
        writer.writerow(('method','band','metric','value','valid_pixels'))
        writer.writerows(rows)
    print(f'Reduced-resolution PRISMA validation saved to {out}')
    return report


def allocate(path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    for i in range(1000000):
        candidate=path if i==0 else path.with_name(f'{path.name}_run_{i:03d}')
        try: candidate.mkdir(); return candidate
        except FileExistsError:
            if not candidate.is_dir(): raise ValueError(f'Output path exists as a file: {candidate}')
    raise ValueError('Cannot allocate output directory')


def profile_for(src,window,count,scale=1):
    profile=src.profile.copy()
    profile.update(driver='GTiff',dtype='float32',count=count,width=int(window.width)//scale,height=int(window.height)//scale,
        transform=src.window_transform(window)*rasterio.Affine.scale(scale),nodata=np.nan,compress='deflate',BIGTIFF='IF_SAFER')
    for key in ('blockxsize','blockysize','tiled'): profile.pop(key,None)
    return profile


def copy_selected(src,window,bands,path):
    with rasterio.open(path,'w',**profile_for(src,window,len(bands))) as dst:
        for y in range(0,int(window.height),64):
            h=min(64,int(window.height)-y)
            dst.write(read(src,Window(window.col_off,window.row_off+y,window.width,h),bands),window=Window(0,y,window.width,h))
        tags=src.tags()
        for key in ('wavelength','fwhm','snr_db','band_origin'):
            values=tags.get(key,'').strip('{}').split(',')
            if len(values)==src.count:
                tags[key]='{'+','.join(values[b-1].strip() for b in bands)+'}'
            else:
                tags.pop(key,None)
        dst.update_tags(**tags)
        for i,b in enumerate(bands,1):
            if src.descriptions[b-1]: dst.set_band_description(i,src.descriptions[b-1])
    return path


def degraded_file(src,window,bands,path,sigma):
    width,height=int(window.width)//6,int(window.height)//6
    halo=math.ceil(math.ceil(3*sigma)/6); valid=True
    with rasterio.open(path,'w',**profile_for(src,window,len(bands),6)) as dst:
        for y in tqdm(range(0,height,32),desc='Gaussian degradation',unit='strip',dynamic_ncols=True):
            h=min(32,height-y); top=max(0,y-halo); bottom=min(height,y+h+halo)
            a=read(src,Window(window.col_off,window.row_off+top*6,window.width,(bottom-top)*6),bands)
            out=degrade(a,6,sigma)[:,y-top:y-top+h].astype('float32')
            valid &= bool(np.isfinite(out).all())
            dst.write(out,window=Window(0,y,width,h))
    return valid


def run_files(hs_path,pan_path,output_dir='outputs/validation/prisma',modes=None,
              border=0,metric_divisor=1,degradation_sigma=1.5,bands=None):
    if modes is not None and modes!=['reduced']:
        raise ValueError("Only modes: [reduced] is supported; full-resolution assessment has been removed")
    if isinstance(border,bool) or not isinstance(border,int) or border<0: raise ValueError('border must be a nonnegative integer')
    if not np.isfinite([metric_divisor,degradation_sigma]).all() or metric_divisor<=0 or degradation_sigma<=0: raise ValueError('Divisor and sigma must be finite and positive')
    with rasterio.open(hs_path) as hs,rasterio.open(pan_path) as pan:
        if pan.count!=1: raise ValueError('Use the raw single-band PRISMA PAN, not the adjusted PAN')
        bands=list(range(1,hs.count+1)) if bands is None else bands
        if not isinstance(bands,list) or not bands or len(set(bands))!=len(bands) or any(isinstance(b,bool) or not isinstance(b,int) or b<1 or b>hs.count for b in bands):
            raise ValueError('bands must be unique retained source-band indices, starting at 1')
        window,trim=common_window(hs,pan)
        if min(window.width,window.height)<=2*border: raise ValueError('Border excludes the entire reference')
        window,crop_info=valid_common_crop(hs,pan,window,border)
        out=allocate(output_dir); directory=out/'reduced'; directory.mkdir()
        if window is None:
            return save_report(out, {
                'input_hs':str(hs_path), 'input_pan':str(pan_path),
                'output_directory':str(out), 'modes':['reduced'],
                'bands_1_based':bands, 'border_reference_pixels':border,
                'metric_divisor':metric_divisor, 'nodata_crop':crop_info,
                'degradation':{'factor':6,'sigma_source_pixels':degradation_sigma},
                'reduced_resolution':{'status':'unavailable',
                    'reason':'No jointly valid rectangle large enough for sixfold validation and the requested border.'}})
        all_bands=list(range(1,hs.count+1))
        reference=copy_selected(hs,window,all_bands,directory/'reference_30m.tif')
        lowhs=directory/'input_180m.tif'; lowpan=directory/'guidance_30m.tif'
        hs_good=degraded_file(hs,window,all_bands,lowhs,degradation_sigma)
        pan_good=degraded_file(pan,high_window(hs,window,pan),[1],lowpan,degradation_sigma)
        report={'input_hs':str(hs_path),'input_pan':str(pan_path),'output_directory':str(out),'modes':['reduced'],
            'bands_1_based':bands,'border_reference_pixels':border,'metric_divisor':metric_divisor,
            'common_window_native':[int(window.col_off),int(window.row_off),int(window.width),int(window.height)],
            'trimmed_native_pixels':trim,'nodata_crop':crop_info,
            'degradation':{'factor':6,'sigma_source_pixels':degradation_sigma,'radius':math.ceil(3*degradation_sigma),
                'operator':'Gaussian with reflective boundaries followed by 6x6 block mean; assumed Wald operator, not calibrated sensor MTF'},
            'interpretation':'180m HS + 30m PAN reconstruct 30m HS, compared with original 30m observations; not ground-truth 5m accuracy'}
        if not (hs_good and pan_good):
            report['reduced_resolution']={'status':'unavailable','reason':'Degraded inputs unexpectedly contain invalid values after common valid cropping; check source masks and radiometric range.'}
        else:
            import pansharpening as gsa
            hs_data=gsa.read_hs_file(lowhs)
            pan_data=gsa.read_pan_file(lowpan)
            intensity,centered=gsa.calculate_synthetic_intensity(
                hs_data['data'],pan_data['data'],gsa.alpha_estimation)
            orthogonal,means,coeffs=gsa.orthogonalize_hyperspectral(hs_data['data'],centered)
            adjusted,_,_=gsa.adjust_pan(pan_data['data'],intensity)
            if not (np.isfinite(orthogonal).all() and np.isfinite(adjusted).all()
                    and np.isfinite(means).all()
                    and all(np.isfinite([v['coeff_I'],*v['coeffs_prev']]).all() for v in coeffs)):
                raise ValueError('GSA is undefined for these inputs (e.g. degenerate spectral bands)')
            ortho_path=directory/'input_180m_ortho.tif'
            adjusted_path=directory/'guidance_30m_adjusted.tif'
            gsa.save_multiband(orthogonal,ortho_path,hs_data['profile'],hs_data['descriptions'],nodata=np.nan)
            gsa.save_single_band(adjusted,adjusted_path,pan_data['profile'],nodata=np.nan)
            def metadata(key):
                values=hs.tags().get(key,'').strip('{}').split(',')
                return [v.strip() for v in values] if len(values)==hs.count else []
            prediction=gsa.pansharpening_2nd_stage(
                ortho_path,adjusted_path,metadata('wavelength'),metadata('fwhm'),means,coeffs,ratio=6,output_nodata=np.nan)
            baseline=directory/'bilinear_30m.tif'
            with rasterio.open(lowhs) as low,rasterio.open(reference) as ref:
                with WarpedVRT(low,crs=ref.crs,transform=ref.transform,width=ref.width,height=ref.height,
                    resampling=Resampling.bilinear,nodata=np.nan,dtype='float32') as vrt:
                    copy_selected(vrt,Window(0,0,vrt.width,vrt.height),all_bands,baseline)
            report['reduced_resolution']={'status':'completed','summary':{
                'model':score_files(reference,prediction,border,metric_divisor,bands),
                'bilinear':score_files(reference,baseline,border,metric_divisor,bands)},
                'method':'Existing repository GSA and reconstruction, including float32 output; all retained bands used during reconstruction'}
        return save_report(out,report)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hs',required=True,help='Retained/coregistered original PRISMA 30m cube, not orthogonalized HS')
    parser.add_argument('--pan',required=True,help='Raw PRISMA PAN at 5m, not gain/bias-adjusted PAN')
    parser.add_argument('--output-dir',required=True)
    parser.add_argument('--modes',nargs='+',choices=['reduced'],default=['reduced'],help='Optional compatibility flag; reduced is the only assessment')
    parser.add_argument('--border',type=int,default=0)
    parser.add_argument('--metric-divisor',type=float,default=1)
    parser.add_argument('--degradation-sigma',type=float,default=1.5)
    parser.add_argument('--bands',nargs='+',type=int,help='Metric-only subset; reconstruction always uses all retained bands')
    args=parser.parse_args()
    run_files(args.hs,args.pan,args.output_dir,args.modes,args.border,args.metric_divisor,args.degradation_sigma,args.bands)


if __name__=='__main__': main()

