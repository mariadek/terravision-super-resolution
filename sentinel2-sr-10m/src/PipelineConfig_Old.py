from pathlib import Path
from datetime import datetime, timedelta

import os
import re
import sys
import time
import httpx
import logging
import hashlib
import shutil

import json
import boto3

import numpy as np
from tqdm import tqdm
from osgeo import gdal
from collections import defaultdict

import torch


from dotenv import load_dotenv

import iccs as iccs_stac
import sentinel2
import DSen2_SR_Predict_pytorch as SR_predictor


logger = logging.getLogger()
logging.getLogger("botocore.credentials").setLevel(logging.WARNING)


def bbox_hash(bbox, length=10):
    bbox = f"{bbox[0]:.6f},{bbox[1]:.6f},{bbox[2]:.6f},{bbox[3]:.6f}"
    return hashlib.sha256(bbox.encode()).hexdigest()[:length]

def filter_out_existing_scenes(sen2_scenes, sen2_processed):
    processed_ids = {item.id for item in sen2_processed}

    return [
        record
        for record in sen2_scenes
        if not any(
            processed_id.startswith(f"SR_{record.id}_")
            for processed_id in processed_ids
        )
    ]


class PipelineConfig:
    """
    Configuration and execution class for the Terravision
    Sentinel-3 Thermal Sharpening pipeline.
    """

    def __init__(self, config):

        PROJECT_ROOT = Path(__file__).resolve().parents[1]
        load_dotenv(PROJECT_ROOT / ".env")

        self.ICCS_STAC_URL = "https://platform-eo.iccs.gr/stac"

        session = boto3.Session(
            aws_access_key_id=os.environ["AWS_ACCESS_KEY_ID"],
            aws_secret_access_key=os.environ["AWS_SECRET_ACCESS_KEY"],
                )


        self.s3_client = session.client(
            "s3",
            endpoint_url="https://platform-eo-storage.iccs.gr",
        )
        

        # ---------------------------------------------------------
        # Data repository configuration
        # ---------------------------------------------------------

        self.data_directory = Path("data")
        self.sen2_data_root = self.data_directory / "sentinel2" / "sentinel-2-l2a"
        self.temp_directory = self.data_directory / "tmp"

        # ---------------------------------------------------------
        # Image search configuration
        # ---------------------------------------------------------

        self.max_cloud_cover = config['search']['max_cloud_cover']

        # ---------------------------------------------------------
        # Output configuration
        # ---------------------------------------------------------
        self.output_directory = config['output']['directory']
        self.output_cog = config['output_COG']
        self.cleanup_data_tmp = config['cleanup_data_tmp']

        # Thumbnail settings
        self.thumbnail_size = tuple(config["thumbnail_size"])

        #----------------------------------------------------------
        # S3 storage configuration
        self.s3_upload = config['storage']['s3']['enabled']
        self.s3_bucket = config['storage']['s3']['bucket']
        self.s2sr_collection_dir = config['storage']['s3']['prefix']
        self.product_collection_id = self.s2sr_collection_dir

        # STAC configuration
        self.stac_indexing_enabled = config['stac']['enabled']
        self.product_collection_id = config['stac']['collection_id']

    # =============================================================
    # PIPELINE FUNCTIONS
    # =============================================================
    
    def housekeeping(self) -> None:
        """Remove the entire data and tmp directory."""
        if not self.data_directory.exists():
            logger.info("No data directory to clean up.")
            return

        logger.info(
            "Cleaning data directory: %s",
            self.data_directory,
        )

        try:
            shutil.rmtree(self.data_directory)
        except OSError as exc:
            logger.warning(
                "Could not completely remove data directory %s: %s",
                self.data_directory,
                exc,
            )
        else:
            logger.info("Data directory removed successfully.")

    def readSentinel2zip(self, input_path) -> None:

        select_bands = 'B1,B2,B3,B4,B5,B6,B7,B8,B8A,B9,B11,B12'
        
        select_bands = [x for x in re.split(',', select_bands)]
        
        raster = gdal.Open(input_path)
        
        datasets = raster.GetSubDatasets()
        tenMsets = []
        twentyMsets = []
        sixtyMsets = []
        unknownMsets = []
        for (dsname, dsdesc) in datasets:
            if '10m resolution' in dsdesc:
                tenMsets += [dsname, dsdesc]
            elif '20m resolution' in dsdesc:
                twentyMsets += [dsname, dsdesc]
            elif '60m resolution' in dsdesc:
                sixtyMsets += [dsname, dsdesc]
            else:
                unknownMsets += [dsname, dsdesc]
        
        validated_10m_bands = []
        validated_10m_indices = []
        validated_20m_bands = []
        validated_20m_indices = []
        validated_60m_bands = []
        validated_60m_indices = []
        validated_descriptions = defaultdict(str)
        validated_descriptions_unc = defaultdict(str)
        
        logger.info("Selected 10m bands:")
        ds10 = gdal.Open(tenMsets[0])
        for b in range(0, ds10.RasterCount):
            desc = SR_predictor.validate_description(ds10.GetRasterBand(b+1).GetDescription())
            shortname = SR_predictor.get_band_short_name(ds10.GetRasterBand(b+1).GetDescription())
            if shortname in select_bands:
                logger.info(" " + shortname)
                select_bands.remove(shortname)
                validated_10m_bands += [shortname]
                validated_10m_indices += [b]
                validated_descriptions[shortname] = desc
        
        logger.info("\nSelected 20m bands:")
        ds20 = gdal.Open(twentyMsets[0])
        for b in range(0, ds20.RasterCount):
            desc = SR_predictor.validate_description(ds20.GetRasterBand(b+1).GetDescription())
            shortname = SR_predictor.get_band_short_name(ds20.GetRasterBand(b+1).GetDescription())
            if shortname in select_bands:
                logger.info(" " + shortname)
                select_bands.remove(shortname)
                validated_20m_bands += [shortname]
                validated_20m_indices += [b]
                validated_descriptions[shortname] = desc
                validated_descriptions_unc[shortname] = desc
        
        logger.info("\nSelected 60m bands:")
        ds60 = gdal.Open(sixtyMsets[0])
        for b in range(0, ds60.RasterCount):
            desc = SR_predictor.validate_description(ds60.GetRasterBand(b + 1).GetDescription())
            shortname = SR_predictor.get_band_short_name(ds60.GetRasterBand(b + 1).GetDescription())
            if shortname in select_bands:
                logger.info(" " + shortname)
                select_bands.remove(shortname)
                validated_60m_bands += [shortname]
                validated_60m_indices += [b]
                validated_descriptions[shortname] = desc
                validated_descriptions_unc[shortname] = desc
        
        return ds10, ds20, ds60, validated_descriptions, validated_descriptions_unc



    # =============================================================
    # MAIN PIPELINE
    # =============================================================

    def run(self, aoi: dict, datetime: str):
        """
        Execute the complete pipeline.

        The AOI is supplied at runtime and is therefore not part
        of the fixed YAML configuration.

        Args:
            aoi: User-provided AOI from JSON.

            datetime: User-provided datetime range from JSON.

        Returns:
            Pipeline results.
        """

        logger.info("Starting pipeline - TERRAVISION Sentinel2 SR")
        outputs = []
        failures = []

        # 1. Search ICCS STAC - Check if there is the relevant collection and if not stop the workflow
        iccs_username = os.environ["ICCS_USERNAME"]
        iccs_password = os.environ["ICCS_PASSWORD"]
        
        logger.info("ICCS Username: %s", iccs_username)
        logger.info("ICCS Password loaded: %s", bool(iccs_password))

        iccs_auth = iccs_stac.KeycloakAuth(iccs_username, iccs_password)
        logger.info("Checking ICCS STAC for collection '%s' at %s", self.product_collection_id, self.ICCS_STAC_URL,)
        collection_exists = iccs_stac.collection_exists(self.ICCS_STAC_URL, self.product_collection_id, iccs_auth,)
        logger.info("ICCS STAC collection '%s' exists: %s", self.product_collection_id, collection_exists,)

        if not collection_exists:
            logger.info("Need to create the STAC collection '%s' at %s", self.product_collection_id,  self.ICCS_STAC_URL,)
            return
        
        # 2. Search in ICCS STAC to find the sentinel2 scenes that have been already processed
        sen2_processed = iccs_stac.search_ICCS_collection(aoi, datetime, self.product_collection_id, iccs_auth)
        if sen2_processed is not None:
            logger.info(f"{len(sen2_processed)} Sentinel-2 SR products have already been processed.")
    
        # 3. Search Sentinel-2 images from CDSE using the user defined aoi and datetime 
        sentinel2_downloader = sentinel2.Sentinel2Downloader()
        logger.info("CDSE Username: %s", sentinel2_downloader.username)
        logger.info("CDSE Password loaded: %s", bool(sentinel2_downloader.password),)
        
        sen2_scenes = sentinel2_downloader.search(
            aoi,
            datetime=datetime,
            query={
                "eo:cloud_cover": {
                    "lt": self.max_cloud_cover
                }
            },
        )
        if not sen2_scenes:
            logger.warning("No Sentinel-2 images found")
            return None


        logger.info(f"{len(sen2_scenes)} Sentinel-2 scenes were found in the given AOI and datetime range.")


        # 4. Remove from sen2_scenes the scenes already processed
        sen2_scenes_to_process = (
            filter_out_existing_scenes(sen2_scenes, sen2_processed)
            if sen2_processed
            else sen2_scenes
        )

        logger.info(f"{len(sen2_scenes_to_process)} Sentinel-2 SR scenes will be processed")

        # 5. Loop over each Sentinel-2 scene to download and process the data.

        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        for sen2_scene in sen2_scenes_to_process:

            logger.info("Processing Sentinel-2 scene: %s", sen2_scene.id)

            input_path = sentinel2_downloader.download_item(sen2_scene, download_root=self.sen2_data_root)

            output_file = 'SR_' + os.path.split(input_path)[-1].split('.')[0] + '.tiff'            
            output_uncertainty_file = 'SR_unc_' + os.path.split(input_path)[-1].split('.')[0] + '.tiff'

            print(output_file)
            ds10, ds20, ds60, validated_descriptions, validated_descriptions_unc = self.readSentinel2zip(input_path)

            driver = gdal.GetDriverByName('GTiff')
            outdata = driver.Create(output_file, ds10.RasterXSize, ds10.RasterXSize, 12, gdal.GDT_UInt16)
            outdata.SetGeoTransform(ds10.GetGeoTransform())
            outdata.SetProjection(ds10.GetProjection())
            
            outdata_unc = driver.Create(output_uncertainty_file, ds10.RasterXSize, ds10.RasterXSize, 8, gdal.GDT_Float32)
            outdata_unc.SetGeoTransform(ds10.GetGeoTransform())
            outdata_unc.SetProjection(ds10.GetProjection())
            
            
            for i, (k, v) in enumerate(validated_descriptions.items()):
                RasterBand = outdata.GetRasterBand(i+1)
                RasterBand.SetDescription(v)
            
            for i, (k, v) in enumerate(validated_descriptions_unc.items()):
                RasterBand = outdata_unc.GetRasterBand(i+1)
                RasterBand.SetDescription(v)

            model_2x = SR_predictor.DSen2Net_2x()
            x2_path = os.path.join('Training', 'Model_2x_lr0.0001_bs64_epochs150_2025-05-08_23:07:52', 'DSEN2_2x_model.pth')
            checkpoint = torch.load(x2_path, map_location=device, weights_only=True)
            model_2x.load_state_dict(checkpoint['model_state_dict'])
            model_2x.to(device)
            
            model_6x = SR_predictor.DSen2Net_6x()
            x6_path = os.path.join('Training', 'Model_6x_lr0.0001_bs64_epochs150_2025-05-08_10:54:34', 'DSEN2_x6_model.pth')
            checkpoint = torch.load(x6_path, map_location=device, weights_only=True)
            model_6x.load_state_dict(checkpoint['model_state_dict'])
            model_6x.to(device)
            
            chunk_size = 20 # Based on 60 m

            range_i = np.arange(0, ds60.RasterYSize // chunk_size) * chunk_size
            if not(np.mod(ds60.RasterYSize, chunk_size) == 0):
                range_i = np.append(range_i, ds60.RasterYSize - chunk_size)
            
            
            for i in tqdm(range_i):
                data10 = ds10.ReadAsArray(xoff = 0, yoff = int(i * 6), xsize = ds10.RasterXSize, ysize = 6 * chunk_size)[validated_10m_indices, :, :]
            
                data20 = ds20.ReadAsArray(xoff = 0, yoff = int(i * 3), xsize = ds20.RasterXSize, ysize = 3 * chunk_size)[validated_20m_indices, :, :]
            
                data60 = ds60.ReadAsArray(xoff = 0, yoff = int(i), xsize = ds60.RasterXSize, ysize = chunk_size)[validated_60m_indices, :, :]
            
                data20_ = np.zeros([data20.shape[0], data20.shape[1]*2, data20.shape[2]*2])
                for k in range(data20.shape[0]):
                    data20_[k] = scipy.ndimage.zoom(data20[k], 2, order=1)
            
            
                data60_ = np.zeros([data60.shape[0], data60.shape[1]*6, data60.shape[2]*6])
                for l in range(data60.shape[0]):
                    data60_[l] = scipy.ndimage.zoom(data60[l], 6, order=1)
            
                data10 = (data10 / 2000.).astype(np.float32)
                data20_ = (data20_ / 2000.).astype(np.float32)
                data60_ = (data60_ / 2000.).astype(np.float32)
            
                X10 = torch.from_numpy(data10).unsqueeze(0).to(device)
                X20 = torch.from_numpy(data20_).unsqueeze(0).to(device)
                X60 = torch.from_numpy(data60_).unsqueeze(0).to(device)
            
                with torch.no_grad():
                    test_2X, uncertainty_2X = SR_predictor.mc_dropout_prediction(model_2x, [X10, X20], 30, '2x')
                    test_6X, uncertainty_6X = SR_predictor.mc_dropout_prediction(model_6x, [X10, X20, X60], 30, '6x')
                    data10  *= 2000
                    test_2X *= 2000
                    test_6X *= 2000
            
                    test_2X = np.squeeze(test_2X, axis = 0)
                    uncertainty_2X = np.squeeze(uncertainty_2X, axis = 0)
                    test_6X = np.squeeze(test_6X, axis = 0)
                    uncertainty_6X = np.squeeze(uncertainty_6X, axis = 0)
            
                    total = np.concatenate([data10, test_2X.cpu().numpy(), test_6X.cpu().numpy()], axis = 0)
            
                    outdata.WriteArray(total, xoff = 0, yoff = int(i * 6))
                    outdata.FlushCache()
            
                    uncertainty_total = np.concatenate([uncertainty_2X.cpu().numpy(), uncertainty_6X.cpu().numpy()], axis = 0)
            
                    outdata_unc.WriteArray(uncertainty_total, xoff = 0, yoff = int(i * 6))
                    outdata_unc.FlushCache()
            
            
            
            data10 = None
            data20 = None
            data60 = None
            outdata = None
            ds10 = None
            ds20 = None
            ds60 = None

            outputs.append(output_file)    

        logger.info("Pipeline finished: %d products, %d failed scenes", len(outputs), len(failures))
        if failures:
            logger.warning("Failed Sentinel-3 scene IDs: %s", ", ".join(failures))

        #return outputs
       

        