from pathlib import Path
from datetime import datetime, timedelta

import os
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

from dotenv import load_dotenv

import iccs as iccs_stac
import sentinel2


logger = logging.getLogger()
logging.getLogger("botocore.credentials").setLevel(logging.WARNING)


def bbox_hash(bbox, length=10):
    bbox = f"{bbox[0]:.6f},{bbox[1]:.6f},{bbox[2]:.6f},{bbox[3]:.6f}"
    return hashlib.sha256(bbox.encode()).hexdigest()[:length]

def filter_out_existing_scenes(sen2_scenes, sen2_processed):
    processed_ids = {item.id for item in sen2_processed}

    print(processed_ids)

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
    
    def download_images(self, scene_pair: dict, iccs_downloader, sentinel2_downloader, sentinel3_downloader):
        """
        Download the selected Sentinel-2 SR, Sentinel-3,
        and Sentinel-2 cloud-mask scenes.

        Args:
            scene_pair: Dictionary containing:
                - sen2_scene: Sentinel-2 SR Scene
                - sen3_scene: matched Sentinel-3 Scene
                - s2_cloud: Sentinel-2 cloud-mask Scene

        Returns:
            List containing paths to the downloaded image triplets:
            
                [sen2_sr_path, sen3_path, sen2_cloud_path],
                ...
            ]
        """

        logger.info(
            "Start Downloading Sentinel-3 and Matching Sentinel-2 scenes..."
        )

        image_pair_paths = []

        sen2_scene = scene_pair.get("sen2_scene")
        sen3_scene = scene_pair.get("sen3_scene")
        sen2_cloud = scene_pair.get("s2_cloud")

        # Check Sentinel-2 SR
        if sen2_scene is None:
            logger.warning(
                "No Sentinel-2 SR scene for %s",
                scene_pair.get("key"),
            )
            return image_pair_paths

        # Check Sentinel-3
        if sen3_scene is None:
            logger.warning(
                "No Sentinel-3 scene for %s",
                sen2_scene.id,
            )
            return image_pair_paths

        # Check Sentinel-2 cloud mask
        if sen2_cloud is None:
            logger.warning(
                "No Sentinel-2 cloud mask for %s",
                sen2_scene.id,
            )
            return image_pair_paths

        logger.info(
            "Sentinel-2 SR scene %s -> "
            "Sentinel-3 scene %s "
            "(time difference: %.2f minutes)",
            sen2_scene.id,
            sen3_scene.id,
            sen3_scene.time_difference_minutes,
        )

        # -----------------------------------------
        # Sentinel-2 SR Download - ICCS
        # -----------------------------------------
        sen2sr_download_path = iccs_downloader.download_item(
            sen2_scene,
            download_root=self.sen2sr_data_root,
        )

        # -----------------------------------------
        # Sentinel-3 Download - CDSE
        # -----------------------------------------
        sen3_download_path = sentinel3_downloader.download_item(
            sen3_scene.item,
            download_root=self.sen3_data_root,
        )

        # -----------------------------------------
        # Sentinel-2 Cloud Mask - CDSE
        # -----------------------------------------
        sen2cloud_download_path = (
            sentinel2_downloader.download_s3_asset(
                sen2_cloud.item,
                "SCL_20m",
                download_root=self.sen2_data_root,
            )
        )

        image_pair_paths = [
            sen2sr_download_path,
            sen3_download_path,
            sen2cloud_download_path,
            ]
        
        return image_pair_paths
    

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

        logger.info("Starting pipeline - TERRAVISION EnMAP Pansharpening")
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


        print(f"{len(sen2_scenes)} Sentinel-2 scenes were found in the given AOI and datetime range.")


        # 4. Remove from sen2_scenes the scenes already processed
        sen2_scenes_to_process = (
            filter_out_existing_scenes(sen2_scenes, sen2_processed)
            if sen2_processed
            else sen2_scenes
        )

        logger.info(f"{len(sen2_scenes_to_process)} Sentinel-2 SR scenes will be processed")

        # 5. Loop over each Sentinel-2 scene to download and process the data.

        for sen2_scene in sen2_scenes_to_process:

            logger.info("Processing Sentinel-2 scene: %s", sen2_scene.id)

            sentinel2_downloader.download_item(sen2_scene, download_root=self.sen2_data_root)

                

        logger.info("Pipeline finished: %d products, %d failed scenes", len(outputs), len(failures))
        if failures:
            logger.warning("Failed Sentinel-3 scene IDs: %s", ", ".join(failures))

        #return outputs
       

        