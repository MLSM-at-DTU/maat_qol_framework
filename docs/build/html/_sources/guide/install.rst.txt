============
Installation
============

The following sections will guide you through the installation of MA'AT and its dependencies. The easiest way to install all the necessary dependencies is to use created `Makefile`. 
If this does not work for you, please follow the manual installation instructions below.

.. attention::

    MA'AT has a set of dependencies that cannot be installed with ``pip`` alone.
    Please follow the installation instructions carefully!


All following instructions should work on any operating system that is supported by *micromamba*, which we recommend using to solve dependencies.

Prerequisites
=============

We highly recommend you use micromamba. 
Download the installer suitable for your system and follow the respective installation instructions. 
We do not recommend using the conda command as solving all package dependencies may take a long time, block a lot of system resources, and find no suitable match.

To install `micromamba` you can use the following command:

.. code-block:: shell

   "${SHELL}" <(curl -L micro.mamba.pm/install.sh)

.. note::

   If you are using a ITS/MLSM server, you will need an account which can be requested from the ITS/MLSM server team.
   Once you have an account, you can access the server via SSH or VSCode.
   Here is an example of how to log in using user ``USER`` to ``AILion`` (the MA'AT dedicated server), which uses IP address ``100.115.224.117``:
   
   .. code-block:: shell

      ssh USER@100.115.224.117
   
   When prompted use your password and confirm to proceed.

Easy Instructions
=================

#. Start by cloning MA'AT from its `GitHub repository <https://github.com/MLSM-at-DTU/maat_rl_intro>`_.
   Enter a directory where you want to copy it to and check out the branch of your choice. 
   We assume the repository will be located in your home directory for the rest of this guide, but it may be saved anywhere you like.
   The latest working version will be available under the branch ``main``.

   .. code-block:: shell

      git clone --recurse-submodules git@github.com:MLSM-at-DTU/maat_rl_intro.git
      cd maat_rl_intro
      git checkout main


#. We will now run a few steps using `make`. 
   These commands will create a new environment, install the required dependencies, apply a fix to one of the needed packages, and build the external packages.

   .. code-block:: shell

      make setup
      make climada_fix
      make external


#. Run a quick test to ensure the project environment is functional using :doc:`Starting a MAAT environment <../tutorial/1_start_maat>`. If everything is working, you are ready to go!


More Detailed Instructions
==========================

These instructions outlines the steps required to initialize a fresh environment and get started with MA'AT if the above setup did not work out-of-the-box. 
It includes file transfers, environment setup, and dependency installation.


#. Start by cloning MA'AT from its `GitHub repository <https://github.com/MLSM-at-DTU/maat_rl_intro>`_.
   Enter a directory where you want to copy it to and check out the branch of your choice. 
   We assume the repository will be located in your home directory for the rest of this guide, but it may be saved anywhere you like.
   The latest working version will be available under the branch ``main``.

   .. code-block:: shell

      git clone --recurse-submodules git@github.com:MLSM-at-DTU/maat_rl_intro.git
      cd maat_rl_intro
      git checkout main


#. You will need to transfer the necessary data files from the O-Drive to your local PC or to the server. 
   You can use FileZilla, ``scp`` or any other file transfer tool of your choice.
   The files and directories you will need to transfer are:

   - 01.TU
   - 02.GMM
   - 03.kommunes
   - 04.rain
   - Network

   .. note::

      If you are using ``AILion`` or ``AIBeauty``, these files are already available on the server in ``/mnt/raid1/MAAT`` or ``/mnt/raid1/mncosta/data/maat`` respectively.


   .. warning::

      The files listed above are the ones used in the latest version of MA'AT.
      If you are using an older version, you may need to transfer additional files.
      

#. We will now create a new Python environment for MA'AT.

   #. First, install climada via micromamba.

      .. code-block:: shell

         micromamba create -n maat python=3.11.12 -c conda-forge climada=6.0.1

      .. attention::

         Due to a problem in a recent update of Climada, you need to customize the `climada` package to work with MA'AT.
         To do this, you need to edit the file ``coordinates.py`` with the file `here <https://github.com/CLIMADA-project/climada_python/blob/e1c9633bf20bf102789ac9e8450a8a79b3adea19/climada/util/coordinates.py>`_.

         The file can be found in the ``climada`` package directory, which is typically located in your Python environment's site-packages directory, i.e., 
         ``~/micromamba/envs/maat/lib/python3.11/site-packages/climada/util/coordinates.py`` (or similar, depending on your environment setup).

         Once the file is located, you will need to change the contents of the file or replace it.

         The Climada team is aware of this issue and will ship its fix in a later release.


   #. We will use the environment file ``environment.yml`` to download and install the packages needed to run MA'AT.
      
      .. code-block:: shell
         
         micromamba env update --name maat --file requirements/environment.yml

      
   #. Activate the environment:

      .. code-block:: shell
         
         micromamba activate maat

      You should now see (maat) appear in the beginning of your command prompt. This means the environment is activated.


   #. Install the following packages using pip:

      #. Stable-Baselines3 (SB3) Contrib:

         .. code-block:: shell

            pip install stable-baselines3[extra]
            pip install sb3-contrib

      #. igraph:

         .. code-block:: shell

            pip install igraph

      #. PyTorch:

         Follow the official PyTorch installation instructions (`PyTorch installation link <https://pytorch.org/get-started/locally/>`_) for your system configuration. Example for Linux + CUDA:

         .. code-block:: shell

            pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

         .. warning::

            Ensure you install the correct versions that are compatible with your PyTorch and CUDA setup.

      #. PyTorch Geometric:

         Refer to PyTorch Geometric installation guide (`PyTorch Geometric installation link <https://pytorch-geometric.readthedocs.io/en/latest/notes/installation.html>`_). Example:

         .. code-block:: shell

            pip install torch-geometric

         .. warning::

            Ensure you install the correct versions that are compatible with your PyTorch and CUDA setup.


#. You will need to change some file paths:

   - In `config.py` (located in `maat_rl_intro/maat/`), if you are working in `AILion` you'll need to set:

     .. code-block:: python

         DATA_LOCATION_LOCAL = "/mnt/raid1/MAAT/"
     
     If you are working in `aiBeauty`, you have to set it to:
     
     .. code-block:: python

         DATA_LOCATION_LOCAL = "/mnt/raid1/mncosta/data/maat/"


#. Set environment variable for Boost library path:

     .. code-block:: bash
       
        export LD_LIBRARY_PATH=/home/mwipe/micromamba/envs/maat/lib:$LD_LIBRARY_PATH
        echo 'export LD_LIBRARY_PATH=/home/mwipe/micromamba/envs/maat/lib:$LD_LIBRARY_PATH' >> ~/.bashrc
        source ~/.bashrc
     
   These changes are necessary to ensure Boost works correctly.

   .. note::

      Remember to reactivate the environment after making changes to the `LD_LIBRARY_PATH`.
   

#. Additionally, MA'AT requires the installation of the following dependencies, which are not included in the standard Python distribution and need to be installed/built locally:
    
   #. **stable_tree_labelling**

      .. mdinclude:: ../../../stable_tree_labelling/README.md
         :start-line: 1

   #. **generate_fast_lines**.

      .. mdinclude:: ../../../generate_fast_lines_cython/README.md
         :start-line: 1
         
        
#. Run a quick test to ensure the project environment is functional using :doc:`Starting a MAAT environment <../tutorial/1_start_maat>`.


