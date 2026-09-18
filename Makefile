ENV_NAME := latgen
ENV_PATH := $(HOME)/envs/$(ENV_NAME)
ENV_FILE := environment.yaml

HAS_CRUN := $(shell command -v crun 2>/dev/null)

ifdef HAS_CRUN
CONDA_CREATE := mkdir -p $(HOME)/envs && yes | crun -c -s -p $(ENV_PATH)
CONDA_UPDATE := crun -p $(ENV_PATH) conda env update -f $(ENV_FILE)
else
CONDA_CREATE := conda create -y -n $(ENV_NAME) python=3.10
CONDA_UPDATE := conda env update -n $(ENV_NAME) -f $(ENV_FILE)
endif

.PHONY: setup update

setup:
ifdef HAS_CRUN
	if [ -d "$(ENV_PATH)" ]; then \
		echo "Environment already exists at $(ENV_PATH), skipping create."; \
	else \
		$(CONDA_CREATE); \
	fi
else
	if conda env list | grep -qE "^$(ENV_NAME)\s"; then \
		echo "Environment '$(ENV_NAME)' already exists, skipping create."; \
	else \
		$(CONDA_CREATE); \
	fi
endif
	$(MAKE) update

update:
	$(CONDA_UPDATE)
