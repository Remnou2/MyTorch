##
## EPITECH PROJECT, 2023
## make file
## File description:
## makes stuff
##

ANALYZER	=	my_torch_analyzer
GENERATOR	=	my_torch_generator

ANALYZER_SRC := $(shell find analyzer -name '*.py')
GENERATOR_SRC := $(shell find generator -name '*.py')
LIB_SRC := $(shell find my_torch -name '*.py')

all: $(ANALYZER) $(GENERATOR)

$(ANALYZER):
	@echo '#!/bin/bash' > $(ANALYZER)
	@echo 'cd "$$(dirname "$$0")"' >> $(ANALYZER)
	@echo 'PYTHONPATH="$$(pwd)" python3 analyzer/main.py "$$@"' >> $(ANALYZER)
	@chmod +x $(ANALYZER)

$(GENERATOR):
	@echo '#!/bin/bash' > $(GENERATOR)
	@echo 'cd "$$(dirname "$$0")"' >> $(GENERATOR)
	@echo 'PYTHONPATH="$$(pwd)" python3 generator/main.py "$$@"' >> $(GENERATOR)
	@chmod +x $(GENERATOR)

standalone: $(ANALYZER)_s $(GENERATOR)_s

$(ANALYZER)_s: $(LIB_SRC) $(ANALYZER_SRC)_s
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller analyzer/main.py -F -n $(ANALYZER)_s
	mv ./dist/$(ANALYZER)_s ./


$(GENERATOR)_s: $(LIB_SRC) $(GENERATOR_SRC)_s
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller generator/main.py -F -n $(GENERATOR)_s
	mv ./dist/$(GENERATOR)_s ./

clean:
	find . -type f -name '*.pyc' -delete

fclean:	clean
	$(RM) $(ANALYZER) $(GENERATOR)
	$(RM) -rf build dist .venv
	$(RM) -f *.spec

re:	fclean all

.venv: requirements.txt
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt

dev: .venv dev-analyzer dev-generator

dev-analyzer: .venv
	@echo '#!/bin/bash' > analyzer-dev.sh
	@echo 'cd "$$(dirname "$$0")"' >> analyzer-dev.sh
	@echo 'PYTHONPATH="$$(pwd)" ./.venv/bin/python3 analyzer/main.py "$$@"' >> analyzer-dev.sh
	@chmod +x analyzer-dev.sh

dev-generator: .venv
	@echo '#!/bin/bash' > generator-dev.sh
	@echo 'cd "$$(dirname "$$0")"' >> generator-dev.sh
	@echo 'PYTHONPATH="$$(pwd)" ./.venv/bin/python3 generator/main.py "$$@"' >> generator-dev.sh
	@chmod +x generator-dev.sh

dev-clean:
	$(RM) analyzer-dev.sh generator-dev.sh

.PHONY: all clean fclean re dev dev-analyzer dev-generator dev-clean
