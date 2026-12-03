# Running on the NYU HPC

How to run the paper's cluster jobs on NYU's Torch cluster: a Singularity container with
a writable overlay holding a conda environment, and the Slurm job files in `scripts/`. The
first section is the one-time setup; the second is day-to-day use. A general introduction to
the cluster is at https://github.com/curlsloth/NYU-HPC-4-newbies.

## Directory structure on the cluster

Everything lives in one project directory on the HPC scratch partition. For the rest of the tutorial, the following directory structure is assumed:

```
/scratch/${USER}/psychdrive-files/
├── overlay-25GB-500K.ext3     the writable overlay: miniforge and the conda environment
├── slurm_output/              job logs (create it in step 1: Slurm opens the log file before a job starts and does not create a missing directory)
└── <the clone>/               this repository; the jobs are submitted from its root
```

No job file contains a user- or clone-specific path: the `sbatch` jobs find the clone through
the directory they were submitted from (the model-comparison driver through its own
location) and expect the overlay and `slurm_output/` in its parent. The absolute paths that
remain are the cluster's own: the shared Singularity image under `/share/apps/images/`, and
system paths such as `/bin/bash`, `/ext3` and `/tmp` inside the container.

## First-time setup

### 1. Project directory and overlay

```console
mkdir /scratch/${USER}/psychdrive-files
cd /scratch/${USER}/psychdrive-files
mkdir slurm_output
cp -rp /share/apps/overlay-fs-ext3/overlay-25GB-500K.ext3.gz .
gunzip overlay-25GB-500K.ext3.gz
```

`ls /share/apps/overlay-fs-ext3` lists the available overlay sizes and
`ls /share/apps/images/` the Singularity images. The job files use
`/share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif`.

### 2. Miniforge inside the overlay

Start the container with the overlay writable (`:rw`) and install miniforge into `/ext3`:

```console
singularity exec --fakeroot --overlay overlay-25GB-500K.ext3:rw /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash
wget --no-check-certificate https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
bash Miniforge3-Linux-x86_64.sh -b -p /ext3/miniforge3
rm Miniforge3-Linux-x86_64.sh
```

Create `/ext3/env.sh` (for instance with `nano /ext3/env.sh`) with this content; every later
session sources it to activate conda:

```bash
#!/bin/bash

unset -f which

source /ext3/miniforge3/etc/profile.d/conda.sh
export PATH=/ext3/miniforge3/bin:$PATH
export PYTHONPATH=/ext3/miniforge3/bin:$PATH
```

Then, still inside the container:

```console
source /ext3/env.sh
conda config --remove channels defaults      # only if the "defaults" channel is enabled
conda update -n base conda -y
conda clean --all --yes
conda install pip ipykernel -y
which conda      # /ext3/miniforge3/bin/conda
which python     # /ext3/miniforge3/bin/python
exit
```

### 3. The project environment

Package installation needs a compute node. Request one with a GPU, enter the container with
the overlay writable, and activate conda:

```console
srun --cpus-per-task=2 --mem=10GB --gres=gpu:1 --time=01:00:00 --pty /bin/bash
singularity exec --nv --fakeroot --overlay overlay-25GB-500K.ext3:rw /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash
source /ext3/env.sh
nvidia-smi       # confirms the GPU is visible
```

Clone the repository into the project directory and create the environment. The order
matters: pufferlib first (installing it later downgrades packages it depends on), then the
project's dependencies, then torch for the image's CUDA version:

```console
git clone https://github.com/sounakban/CCDIP_Experiments.git
cd CCDIP_Experiments
conda create -n puffer_env python=3.13 -y
conda activate puffer_env
pip install pufferlib==3.0.0
pip install -e .
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

Check https://pytorch.org/get-started/locally/ for the index URL matching another image's
CUDA version. Finally unzip the human data once, inside the clone:

```console
python -c "import zipfile; zipfile.ZipFile('human_modeling/data/exp1_filtered.zip').extractall('human_modeling/data')"
```

## Day-to-day use

### Submitting the paper's jobs

From the login node, go to the root of the clone, update it, and submit. Every job file
documents its own inputs and outputs in its header.

```console
cd /scratch/${USER}/psychdrive-files/CCDIP_Experiments
git pull
sbatch extras/server_instructions/scripts/train_hlr_llp.sbatch              # train the SP
sbatch extras/server_instructions/scripts/train_hlr_hlp.sbatch              # train the SSP (SP_DIR in the file)
bash   extras/server_instructions/scripts/inference_model_comparison.sbatch # three jobs: fit, validate after fit, recovery independently
sbatch extras/server_instructions/scripts/inference_full_visibility_sanity.sbatch
```

For an email when a job ends, give the address on the command line; it is never written into
a job file:

```console
sbatch --mail-type=END --mail-user=<address> extras/server_instructions/scripts/train_hlr_llp.sbatch
MAIL_USER=<address> bash extras/server_instructions/scripts/inference_model_comparison.sbatch
```

The model-comparison driver is run with `bash`, not `sbatch`, so it takes the address from
the `MAIL_USER` environment variable and passes it to the three jobs it submits.

Outputs land in the clone's git-ignored `temp/` and the logs in `../slurm_output/`.

### Watching and stopping jobs

```console
squeue --me                               # the queue
tail -f ../slurm_output/train_SP_<JOBID>.out
scancel <JOBID>                           # stop a job
srun --jobid=<JOBID> --pty bash           # a shell on a running job's node
htop -u ${USER}                           # CPU use on that node
watch -n 1 nvidia-smi                     # GPU use on that node
```

### Interactive sessions

For trying things by hand, allocate a node, enter the container and activate the
environment. Mount the overlay read-only (`:ro`) whenever a job may be using it at the same
time; the jobs themselves mount it read-only.

CPU only:

```console
cd /scratch/${USER}/psychdrive-files
srun --cpus-per-task=4 --mem=10GB --time=01:00:00 --pty /bin/bash
singularity exec --fakeroot --overlay overlay-25GB-500K.ext3:ro /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash
source /ext3/env.sh
conda activate puffer_env
cd CCDIP_Experiments
```

With a GPU (`--nv` passes it through):

```console
cd /scratch/${USER}/psychdrive-files
srun --cpus-per-task=50 --mem=60GB --gres=gpu:1 --time=01:30:00 --pty /bin/bash
singularity exec --nv --fakeroot --overlay overlay-25GB-500K.ext3:ro /share/apps/images/cuda13.0.1-cudnn9.13.0-ubuntu-24.04.3.sif /bin/bash
source /ext3/env.sh
conda activate puffer_env
cd CCDIP_Experiments
```

Run every command from the root of the clone, as the job files do.
