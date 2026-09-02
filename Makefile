ENV_NAME := latgen
ENV_PATH := $(HOME)/envs/$(ENV_NAME)
ENV_FILE := environment.yaml

HAS_CRUN := $(shell command -v crun 2>/dev/null)

ifdef HAS_CRUN
CONDA_CREATE := mkdir -p $(HOME)/envs && yes | crun -c -s -p $(ENV_PATH)
CONDA_UPDATE := crun -p $(ENV_PATH) conda env update -f $(ENV_FILE)
else
CONDA_CREATE := conda create -y -p $(ENV_PATH) python=3.10
CONDA_UPDATE := conda env update -p $(ENV_PATH) -f $(ENV_FILE)
endif

.PHONY: setup update

setup:
	if [ -d "$(ENV_PATH)" ]; then \
		echo "Environment already exists at $(ENV_PATH), skipping create."; \
	else \
		$(CONDA_CREATE); \
	fi
	$(MAKE) update

update:
	$(CONDA_UPDATE)
