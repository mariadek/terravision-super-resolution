"""Synthetic numerical and GeoTIFF integration tests; no remote credentials."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin
from rasterio.windows import Window

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from prisma_validation_metrics import degrade, score_files
from validate_prisma import common_window, degraded_file, run_files


class ValidationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.rng = np.random.default_rng(12)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, data, pixel=30, x=500000):
        path = self.root/name
        with rasterio.open(path, 'w', driver='GTiff', width=data.shape[2],
                           height=data.shape[1], count=data.shape[0],
                           dtype='float32', nodata=np.nan, crs='EPSG:32630',
                           transform=from_origin(x, 4100000, pixel, pixel)) as dst:
            dst.write(data.astype('float32'))
            dst.update_tags(wavelength='{500,600,700,800}', fwhm='{10,10,10,10}')
        return path

    def pair(self):
        # Independent bands avoid degeneracy in production Gram-Schmidt.
        a = self.rng.uniform(.1, .8, (4, 36, 36)).astype('float32')
        p = np.repeat(np.repeat(a.mean(0), 6, axis=0), 6, axis=1)[None]
        return self.write('hs.tif', a), self.write('pan.tif', p, 5)

    def test_sixfold_constant_and_invalid_support(self):
        a = np.ones((2, 24, 36))
        np.testing.assert_allclose(degrade(a), np.ones((2, 4, 6)))
        a[:, 10, 10] = np.nan
        result = degrade(a)
        self.assertTrue(np.isnan(result).any())
        self.assertTrue(np.isfinite(result).any())

    def test_strip_halos_match_whole_array(self):
        a = self.rng.normal(size=(2, 240, 36)).astype('float32')
        src = self.write('strip.tif', a)
        dest = self.root/'degraded.tif'
        with rasterio.open(src) as ds:
            self.assertTrue(degraded_file(ds, Window(0,0,36,240), [1,2], dest, 1.5))
        with rasterio.open(dest) as ds:
            np.testing.assert_allclose(ds.read(), degrade(a), rtol=1e-6, atol=1e-7)

    def test_known_metrics_use_ratio_six(self):
        a = self.rng.uniform(.2, .8, (4, 36, 36)).astype('float32')
        ref = self.write('ref.tif', a)
        pred = self.write('pred.tif', a+.01)
        result = score_files(ref, pred)
        self.assertAlmostEqual(result['mean_band_rmse'], .01, places=6)
        expected = 100/6*np.sqrt(np.mean(.01**2/a.mean((1,2))**2))
        self.assertAlmostEqual(result['ergas'], expected, places=5)
        identity = score_files(ref, ref)
        self.assertAlmostEqual(identity['q2n'], 1, places=5)
        self.assertEqual(identity['mean_band_rmse'], 0)
        self.assertEqual(identity['q2n_valid_blocks'], 1)

    def test_geometry_rejects_fractional_shift(self):
        hs, pan = self.pair()
        with rasterio.open(pan) as ds:
            shifted = self.write('shifted.tif', ds.read(), 5, x=500000.5)
        with rasterio.open(hs) as a, rasterio.open(shifted) as p:
            with self.assertRaisesRegex(ValueError, 'Fractional'):
                common_window(a, p)

    def test_end_to_end_and_output_preservation(self):
        hs, pan = self.pair()
        out = self.root/'evaluation'
        r = run_files(hs, pan, out, bands=[1,3])
        self.assertEqual(r['reduced_resolution']['status'], 'completed')
        self.assertEqual(r['degradation']['factor'], 6)
        scores = r['reduced_resolution']['summary']['model']
        self.assertEqual(set(scores['bands']), {'1','3'})
        self.assertTrue(np.isfinite(scores['mean_band_rmse']))
        with rasterio.open(out/'reduced/input_180m.tif') as low:
            self.assertEqual(low.shape, (6,6))
            self.assertEqual(low.res, (180,180))
        files = list((out/'reduced').glob('*Pansharpened.tif'))
        self.assertEqual(len(files), 1)
        with rasterio.open(files[0]) as pred:
            self.assertEqual(pred.shape, (36,36))
            self.assertEqual(pred.count, 4)
            self.assertEqual(pred.res, (30,30))
            self.assertEqual(pred.tags()['wavelength'], '{500,600,700,800}')
        json.loads((out/'metrics.json').read_text())
        again = run_files(hs, pan, out)
        self.assertNotEqual(again['output_directory'], str(out))
        self.assertTrue((out/'metrics.csv').exists())

    def test_nodata_records_unavailable(self):
        hs, pan = self.pair()
        with rasterio.open(hs, 'r+') as ds:
            a = ds.read(); a[:,10,10] = np.nan; ds.write(a)
        r = run_files(hs, pan, self.root/'invalid')
        self.assertEqual(r['reduced_resolution']['status'], 'unavailable')
        self.assertIn('reason', r['reduced_resolution'])

    def test_pipeline_uses_raw_validation_and_orthogonalized_production(self):
        # Execute the real run method with service calls stubbed; no credentials.
        import ast
        import logging
        import types
        from unittest.mock import Mock, patch
        source = Path(__file__).resolve().parents[1]/'src/PipelineConfig.py'
        tree = ast.parse(source.read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
        run = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'run')
        module = ast.Module(body=[run], type_ignores=[])
        production = Mock(return_value='final.tif')
        globals_ = dict(Path=Path, logger=logging.getLogger(__name__),
            unzip_prisma_file=lambda p, root: p,
            generate_PAN=lambda *a: 'raw_pan.tif',
            generate_HS=lambda *a: ('raw_hs.tif', [500], [10], []),
            get_raster_footprint_wgs84=lambda *a: None,
            mapping=lambda a: {}, pansharpening=types.SimpleNamespace(
                pansharpening_2nd_stage=production))
        exec(compile(module, str(source), 'exec'), globals_)
        scene = self.root/'scene.zip'; scene.touch()
        fake = types.SimpleNamespace(prisma_data_root=self.root, crop_to_aoi=False,
            get_prisma_date=lambda p: None, search_sentinel2=lambda *a: 's2.tif',
            coregistration=lambda p, *a, **kw: p, find_band=lambda *a, **kw: 1,
            crop=lambda *a: ('raw_pan_crop.tif','raw_hs_crop.tif',[]),
            pansharpen_1st_stage=lambda *a: ('ortho.tif','adjusted.tif',[],[]))
        validation = Mock()
        import validate_prisma
        with patch.object(validate_prisma, 'run_files', validation):
            globals_['run'](fake, {}, [scene.name], {'validation': {'enabled': True}})
        self.assertEqual(validation.call_args.args[:2],
                         (Path('raw_hs_crop.tif'),Path('raw_pan_crop.tif')))
        self.assertEqual(production.call_args.args[:2], ('ortho.tif','adjusted.tif'))

    def test_invalid_modes_and_bands(self):
        hs, pan = self.pair()
        with self.assertRaisesRegex(ValueError, 'Only modes'):
            run_files(hs, pan, modes=['full'])
        with self.assertRaisesRegex(ValueError, 'bands must'):
            run_files(hs, pan, bands=[1,1])
        with self.assertRaisesRegex(ValueError, 'Border'):
            run_files(hs, pan, border=100)


if __name__ == '__main__':
    unittest.main()
