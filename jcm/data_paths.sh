# Download/cache locations shared by prefetch_02_t255.sbatch and run_ar_peak.sbatch.
# Sourced, not executed. Everything lives on Alpine scratch, which CURC purges
# periodically (see curc.readthedocs.io), so re-run the prefetch job if files go missing.
DATA_ROOT=/scratch/alpine/$USER/jcm_jem_veros_data

# jcm's boundary-condition mirror is read through the Hugging Face cache, cache first
# (upstream/jax-gcm/jcm/data/remote.py: fetch).
export HF_HOME=$DATA_ROOT/huggingface
# jcm's own cache of WeatherBench2 ERA5 on the model grid (upstream/jax-gcm/jcm/data/era5.py: cache_dir): the
# forecast-comparison fields (era5_verification) and the deferred ECHAM path's initial state.
export JCM_ERA5_CACHE=$DATA_ROOT/era5-cache
# Veros' global_1deg climatology asset (upstream/veros-jittable/veros/tools/assets.py).
export VEROS_ASSET_DIR=$DATA_ROOT/veros-assets
# The run's start and length from t255_common (T255_CASE selects a suite case; unset, the 2022-12-21 case),
# so the dated file names below follow the case. Needs the jcm-jem-veros env's python (sourced after conda activate).
read -r T255_START T255_DAYS < <(python -c "import t255_common as c; print(c.START, c.DAYS)")
# The atmosphere's initial state at the start (with its hour) on the T255 grid and sigma levels, from ERA5's 37
# pressure levels (era5_initial.py; prefetch_02_t255_data.py: era5_initial).
export T255_ERA5_INITIAL_FILE=$DATA_ROOT/era5_initial_t255_sigma_${T255_START}.nc
# The dated files are daily (00 UTC): a T255_EXPERIMENT=lead120 START carries an hour, its files use its date.
T255_START=${T255_START:0:10}
T255_LAST_DAY=$(date -u -d "$T255_START + $((T255_DAYS - 1)) days" +%F)
T255_END=$(date -u -d "$T255_START + $T255_DAYS days" +%F)
# ERA5 SST on the start date (notebook cell 6), saved by prefetch_02_t255_data.py.
export T255_ERA5_SST_FILE=$DATA_ROOT/era5_sst_${T255_START}T00.nc
# ERA5 q, u, v, p_s on the T255 grid and sigma levels, and 6-h precipitation, days 1-DAYS from the start,
# for the forecast's ERA5 comparison (prefetch_02_t255_data.py: era5_verification).
export T255_ERA5_ATMOS_FILE=$DATA_ROOT/era5_t255_sigma_${T255_START}_${T255_LAST_DAY}_6h_u-v-q.nc
export T255_ERA5_PRECIP_FILE=$DATA_ROOT/era5_tp6h_${T255_START}T06_${T255_END}T00.nc
# GLORYS12V1 T, S, u, v at the start, 00 UTC (mean of the daily means of the day before and of the start),
# regridded to the Veros grid and layers by prefetch_02_t255_data.py: glorys_initial_state.
export T255_GLORYS_FILE=$DATA_ROOT/glorys12_veros1deg_${T255_START}T00.nc
# jax-rrtmgp copies its lookup tables to a fixed /tmp/netcdf/data and creates it without exist_ok
# (rrtmgp/optics/data_loader_base.py: _create_local_file), so jobs starting together on one node race:
# job 35612210_1, FileExistsError. One directory per job, on node-local scratch when the node provides it.
export RRTMGP_NETCDF_CACHE_DIR=${SLURM_SCRATCH:-/tmp}/rrtmgp-netcdf-${SLURM_JOB_ID:-$$}
