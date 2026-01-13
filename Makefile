# ==============================================
# MA'AT Makefile
# Automates setup, build, and environment tasks
# ==============================================

PYTHON := python3
ENV_NAME := maat
VENV_PATH := $(HOME)/micromamba/envs/$(ENV_NAME)

.DEFAULT_GOAL := setup

# ---- Setup full environment ----
setup:
	@echo "Setting up MA'AT environment..."
	git submodule update --init --recursive
	micromamba create -y -n $(ENV_NAME) python=3.11.12 || true
	micromamba env update --name $(ENV_NAME) --file requirements/maat.yml || true
	micromamba run -n $(ENV_NAME) pip install igraph numerize==0.12 h3==4.2.2
	micromamba run -n $(ENV_NAME) pip install stable-baselines3[extra] sb3-contrib
	micromamba run -n $(ENV_NAME) pip install torch==2.8.0 torchvision==0.23.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
	micromamba run -n $(ENV_NAME) pip install torch-geometric==2.6.1
	micromamba run -n $(ENV_NAME) pip install gpytorch==1.14
	
	@printf "✅ Setup complete! Activate with:\n\nmicromamba activate $(ENV_NAME)\n"

climada_fix:

	@echo "Applying Climada coordinates.py fix..."
	@CLIMADA_PATH=$$(micromamba run -n $(ENV_NAME) python -c "import climada, os; print(os.path.dirname(climada.__file__))"); \
	curl -L https://raw.githubusercontent.com/CLIMADA-project/climada_python/e1c9633bf20bf102789ac9e8450a8a79b3adea19/climada/util/coordinates.py \
	-o $$CLIMADA_PATH/util/coordinates.py; 

	@echo "✅ Base environment ready!"

external:
	@echo "Building external package dependencies..."
	micromamba run -n $(ENV_NAME) bash -c "cd external_packages/generate_fast_lines_cython && python setup.py build_ext --inplace"
	micromamba run -n $(ENV_NAME) bash -c "cd external_packages/stable_tree_labelling && make"
	
	

