"""Sentinel-2 super-resolution pipeline (10 m output)."""
from pathlib import Path
import hashlib
import logging
import os
import shutil

import boto3
import numpy as np
from dotenv import load_dotenv
from osgeo import gdal
from scipy.ndimage import zoom
from tqdm import tqdm
import torch

import iccs as iccs_stac
import sentinel2
import DSen2_SR_Predict_pytorch as SR_predictor

logger = logging.getLogger(__name__)
logging.getLogger("botocore.credentials").setLevel(logging.WARNING)

BANDS_10M = ("B2", "B3", "B4", "B8")
BANDS_20M = ("B5", "B6", "B7", "B8A", "B11", "B12")
BANDS_60M = ("B1", "B9")
OUTPUT_BANDS = BANDS_10M + BANDS_20M + BANDS_60M
UNCERTAINTY_BANDS = BANDS_20M + BANDS_60M


def bbox_hash(bbox, length=10):
    value = ",".join(f"{coordinate:.6f}" for coordinate in bbox)
    return hashlib.sha256(value.encode()).hexdigest()[:length]


def filter_out_existing_scenes(sen2_scenes, sen2_processed):
    """Skip scenes whose derived SR item is already indexed.

    Assumes STAC IDs are `SR_<source scene ID>_<suffix>` or
    `SR_<source scene ID>`; adjust if the publisher uses another scheme.
    """
    processed_ids = {item.id for item in (sen2_processed or [])}
    return [
        scene for scene in sen2_scenes
        if not any(
            item_id == f"SR_{scene.id}" or item_id.startswith(f"SR_{scene.id}_")
            for item_id in processed_ids
        )
    ]


class PipelineConfig:
    """Configuration and execution for Sentinel-2 super-resolution."""

    def __init__(self, config):
        self.project_root = Path(__file__).resolve().parents[1]
        load_dotenv(self.project_root / ".env")
        self.ICCS_STAC_URL = "https://platform-eo.iccs.gr/stac"
        self.s3_client = boto3.Session(
            aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
        ).client("s3", endpoint_url="https://platform-eo-storage.iccs.gr")

        self.data_directory = Path("data")
        self.sen2_data_root = self.data_directory / "sentinel2" / "sentinel-2-l2a"
        self.temp_directory = self.data_directory / "tmp"
        self.max_cloud_cover = config["search"]["max_cloud_cover"]
        self.output_directory = Path(config["output"]["directory"])
        self.output_cog = config["output_COG"]
        self.cleanup_data_tmp = config["cleanup_data_tmp"]
        self.thumbnail_size = tuple(config["thumbnail_size"])
        self.s3_upload = config["storage"]["s3"]["enabled"]
        self.s3_bucket = config["storage"]["s3"]["bucket"]
        self.s2sr_collection_dir = config["storage"]["s3"]["prefix"]
        self.stac_indexing_enabled = config["stac"]["enabled"]
        self.product_collection_id = config["stac"]["collection_id"]
        self.prediction_uncertainty = config["prediction"]["uncertainty"]
        self.prediction_iterations = config["prediction"]["iterations"]


    def housekeeping(self):
        """Remove downloaded data; do not remove the configured output folder."""
        if self.data_directory.exists():
            try:
                shutil.rmtree(self.data_directory)
            except OSError as exc:
                logger.warning("Could not remove %s: %s", self.data_directory, exc)

    @staticmethod
    def _band_indices(dataset, required_bands):
        if dataset is None:
            raise ValueError("Unable to open a Sentinel-2 resolution subdataset")
        found = {}
        descriptions = {}
        for index in range(dataset.RasterCount):
            raw = dataset.GetRasterBand(index + 1).GetDescription()
            short = SR_predictor.get_band_short_name(raw)
            if short in required_bands:
                found[short] = index
                descriptions[short] = SR_predictor.validate_description(raw)
        missing = set(required_bands) - set(found)
        if missing:
            raise ValueError(f"Missing required Sentinel-2 bands: {sorted(missing)}")
        return [found[band] for band in required_bands], descriptions

    def readSentinel2zip(self, input_path):
        raster = gdal.Open(str(input_path))
        if raster is None:
            raise ValueError(f"Could not open Sentinel-2 input: {input_path}")
        subdatasets = {}
        for name, description in raster.GetSubDatasets():
            for resolution in (10, 20, 60):
                if f"{resolution}m resolution" in description:
                    subdatasets[resolution] = name
        missing = {10, 20, 60} - set(subdatasets)
        if missing:
            raise ValueError(f"Missing resolution subdatasets: {sorted(missing)}")

        ds10 = gdal.Open(subdatasets[10])
        ds20 = gdal.Open(subdatasets[20])
        ds60 = gdal.Open(subdatasets[60])
        idx10, desc10 = self._band_indices(ds10, BANDS_10M)
        idx20, desc20 = self._band_indices(ds20, BANDS_20M)
        idx60, desc60 = self._band_indices(ds60, BANDS_60M)
        descriptions = {**desc10, **desc20, **desc60}
        return ds10, ds20, ds60, idx10, idx20, idx60, descriptions

    def _load_models(self, device):
        models = []
        specs = (
            (SR_predictor.DSen2Net_2x,
             "Model_2x_lr0.0001_bs64_epochs150_2025-05-08_23:07:52",
             "DSEN2_2x_model.pth"),
            (SR_predictor.DSen2Net_6x,
             "Model_6x_lr0.0001_bs64_epochs150_2025-05-08_10:54:34",
             "DSEN2_x6_model.pth"),
        )
        for factory, directory, filename in specs:
            model = factory()
            checkpoint_path = self.project_root / "Training" / directory / filename
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)
            model.load_state_dict(checkpoint["model_state_dict"])
            model.to(device)
            # Deliberately do not force eval(): MC dropout must remain active
            # inside mc_dropout_prediction, as implemented by the predictor.
            models.append(model)
        return models

    @staticmethod
    def _as_numpy(value):
        if isinstance(value, (tuple, list)):
            if len(value) != 1:
                raise ValueError(
                    f"Expected a single prediction, got {len(value)} values"
                )
            value = value[0]

        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()

        return np.asarray(value)

    def _process_scene(self, input_path, scene_id, models, device):
        ds10, ds20, ds60, idx10, idx20, idx60, descriptions = self.readSentinel2zip(input_path)
        if (ds10.RasterXSize != ds20.RasterXSize * 2 or
            ds10.RasterYSize != ds20.RasterYSize * 2 or
            ds10.RasterXSize != ds60.RasterXSize * 6 or
            ds10.RasterYSize != ds60.RasterYSize * 6):
            raise ValueError("10 m, 20 m, and 60 m raster grids are not aligned at 2x/6x")

        self.output_directory.mkdir(parents=True, exist_ok=True)
        output_file = self.output_directory / f"SR_{scene_id}.tiff"
        uncertainty_file = (self.output_directory / f"SR_unc_{scene_id}.tiff"
                            if self.prediction_uncertainty else None)
        driver = gdal.GetDriverByName("GTiff")
        outdata = driver.Create(str(output_file), ds10.RasterXSize, ds10.RasterYSize,
                                len(OUTPUT_BANDS), gdal.GDT_UInt16)
        out_unc = None
        if self.prediction_uncertainty:
            out_unc = driver.Create(str(uncertainty_file), ds10.RasterXSize, ds10.RasterYSize,
                                    len(UNCERTAINTY_BANDS), gdal.GDT_Float32)
        if outdata is None or (self.prediction_uncertainty and out_unc is None):
            raise RuntimeError("Could not create output GeoTIFF files")
        try:
            for output in (outdata, out_unc):
                if output is None:
                    continue
                output.SetGeoTransform(ds10.GetGeoTransform())
                output.SetProjection(ds10.GetProjection())
            for index, band in enumerate(OUTPUT_BANDS, 1):
                outdata.GetRasterBand(index).SetDescription(descriptions[band])
            if out_unc is not None:
                for index, band in enumerate(UNCERTAINTY_BANDS, 1):
                    out_unc.GetRasterBand(index).SetDescription(descriptions[band])

            chunk_size = 20  # 60 m pixels
            for start in tqdm(range(0, ds60.RasterYSize, chunk_size), desc=str(scene_id)):
                height = min(chunk_size, ds60.RasterYSize - start)
                data10 = ds10.ReadAsArray(0, start * 6, ds10.RasterXSize, height * 6)[idx10]
                data20 = ds20.ReadAsArray(0, start * 3, ds20.RasterXSize, height * 3)[idx20]
                data60 = ds60.ReadAsArray(0, start, ds60.RasterXSize, height)[idx60]
                data20_up = zoom(data20, (1, 2, 2), order=1)
                data60_up = zoom(data60, (1, 6, 6), order=1)
                x10 = torch.from_numpy((data10 / 2000.0).astype(np.float32)).unsqueeze(0).to(device)
                x20 = torch.from_numpy((data20_up / 2000.0).astype(np.float32)).unsqueeze(0).to(device)
                x60 = torch.from_numpy((data60_up / 2000.0).astype(np.float32)).unsqueeze(0).to(device)

                with torch.no_grad():
                    result20 = SR_predictor.mc_dropout_prediction(models[0], [x10, x20], "2x", self.prediction_uncertainty, self.prediction_iterations)
                    result60 = SR_predictor.mc_dropout_prediction(models[1], [x10, x20, x60], "6x", self.prediction_uncertainty, self.prediction_iterations)

                if self.prediction_uncertainty:
                    pred20, unc20 = result20
                    pred60, unc60 = result60
                else:
                    pred20 = result20
                    pred60 = result60
                    unc20 = None
                    unc60 = None

                pred20 = self._as_numpy(pred20).squeeze(axis=0) * 2000.0
                pred60 = self._as_numpy(pred60).squeeze(axis=0) * 2000.0
                total = np.concatenate((data10, pred20, pred60), axis=0)
                expected_shape = (len(OUTPUT_BANDS), height * 6, ds10.RasterXSize)
                if total.shape != expected_shape:
                    raise ValueError(f"Unexpected prediction shape: {total.shape}; expected {expected_shape}")

                outdata.WriteArray(np.clip(np.rint(total), 0, 65535).astype(np.uint16),
                                   xoff=0, yoff=start * 6)
                if out_unc is not None:
                    if unc20 is None or unc60 is None:
                        raise ValueError("Uncertainty was enabled but the predictor returned None")
                    unc20 = self._as_numpy(unc20).squeeze(axis=0)
                    unc60 = self._as_numpy(unc60).squeeze(axis=0)
                    uncertainty = np.concatenate((unc20, unc60), axis=0)
                    expected_unc_shape = (len(UNCERTAINTY_BANDS), height * 6, ds10.RasterXSize)
                    if uncertainty.shape != expected_unc_shape:
                        raise ValueError(f"Unexpected uncertainty shape: {uncertainty.shape}")
                    out_unc.WriteArray(uncertainty.astype(np.float32), xoff=0, yoff=start * 6)
            outdata.FlushCache()
            if out_unc is not None:
                out_unc.FlushCache()
        finally:
            outdata = None
            out_unc = None
            ds10 = ds20 = ds60 = None
        return str(output_file), str(uncertainty_file) if uncertainty_file is not None else None

    def run(self, aoi: dict, datetime: str):
        """Process Sentinel-2 scenes for the AOI and datetime interval.

        Returns a dictionary with output file pairs and failed scene IDs.
        """
        logger.info("Starting TERRAVISION Sentinel-2 super-resolution pipeline")
        auth = iccs_stac.KeycloakAuth(os.environ["ICCS_USERNAME"], os.environ["ICCS_PASSWORD"])
        if not iccs_stac.collection_exists(self.ICCS_STAC_URL, self.product_collection_id, auth):
            raise RuntimeError(f"STAC collection does not exist: {self.product_collection_id}")
        processed = iccs_stac.search_ICCS_collection(aoi, datetime, self.product_collection_id, auth) or []
        downloader = sentinel2.Sentinel2Downloader()
        scenes = downloader.search(
            aoi, datetime=datetime,
            query={"eo:cloud_cover": {"lt": self.max_cloud_cover}},
        ) or []
        scenes = filter_out_existing_scenes(scenes, processed)
        logger.info("%d Sentinel-2 scenes to process", len(scenes))
        results = {"outputs": [], "failures": []}
        if not scenes:
            return results
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        models = self._load_models(device)
        for scene in scenes:
            try:
                logger.info("Processing scene %s", scene.id)
                input_path = downloader.download_item(scene, download_root=self.sen2_data_root)
                output, uncertainty = self._process_scene(input_path, scene.id, models, device)
                results["outputs"].append({"scene_id": scene.id,
                                           "image": output, "uncertainty": uncertainty})
            except Exception:
                logger.exception("Failed to process Sentinel-2 scene %s", scene.id)
                results["failures"].append(scene.id)
        logger.info("Pipeline finished: %d products, %d failures",
                    len(results["outputs"]), len(results["failures"]))
        return results
