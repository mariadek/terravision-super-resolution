
FROM condaforge/miniforge3:latest

# Prevent interactive installation prompts
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

# Create Conda environment with compatible geospatial libraries
RUN conda create -y -n sentinel2sr10m \
        --override-channels \
        -c conda-forge \
        python=3.11 \
        pip \
        "numpy=1.26.4" \
        scipy \
        pandas \
        matplotlib \
        cartopy \
        gdal \
        geopandas \
        shapely \
        pyproj \
        rasterio \
        scikit-image \
        scikit-learn \
        netcdf4 \
        libgdal-jp2openjpeg \
        pillow \
        pyyaml \
        boto3 \
        python-dotenv \
        tqdm \
    && conda clean -afy

# Activate environment for subsequent commands
ENV PATH="/opt/conda/envs/sentinel2sr10m/bin:$PATH"

WORKDIR /app

# Install CUDA-enabled PyTorch for NVIDIA RTX 3090
# CUDA 12.1 is compatible with an appropriately functioning driver
RUN python -m pip install --no-cache-dir \
        torch==2.5.1+cu121 \
        torchvision==0.20.1+cu121 \
        torchaudio==2.5.1+cu121 \
        --index-url https://download.pytorch.org/whl/cu121

# Install project dependencies
COPY requirements.txt .

RUN python -m pip install --no-cache-dir \
        -r requirements.txt

# Copy application source
COPY src/ ./src/

# Verify imports during image build
RUN python -c "import numpy, torch; from osgeo import gdal; print('NumPy:', numpy.__version__); print('PyTorch:', torch.__version__); print('GDAL:', gdal.VersionInfo())"

CMD ["python", "src/main.py"]



