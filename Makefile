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

$(ANALYZER): $(LIB_SRC) $(ANALYZER_SRC)
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller analyzer/main.py -F -n $(ANALYZER)
	mv ./dist/$(ANALYZER) ./


$(GENERATOR): $(LIB_SRC) $(GENERATOR_SRC)
	python3 -m venv .venv
	./.venv/bin/pip install -r requirements.txt
	./.venv/bin/pyinstaller generator/main.py -F -n $(GENERATOR)
	mv ./dist/$(GENERATOR) ./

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
